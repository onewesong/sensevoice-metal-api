#include "sense-voice.h"
#include "silero-vad.h"
#include "ggml-alloc.h"

#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <memory>
#include <stdexcept>

namespace {
constexpr int rate = 16000;
constexpr int frame_size = 640;
constexpr int threads = 4;
constexpr int max_segment = 20 * rate;

void release(sense_voice_context *ctx) {
    if (!ctx) return;
    if (ctx->state) {
        ggml_backend_sched_free(ctx->state->sched_vad.sched);
        ggml_backend_sched_free(ctx->state->sched_vad_sate.sched);
        sense_voice_free_state(ctx->state);
    }
    ggml_backend_buffer_free(ctx->model.buffer);
    ggml_free(ctx->model.ctx);
    delete ctx->vad_model.model;
    delete ctx->model.model->encoder;
    delete ctx->model.model;
    delete ctx;
}

using File = std::unique_ptr<FILE, decltype(&std::fclose)>;

bool verified_model(const char *path) {
    File file(std::fopen(path, "rb"), std::fclose);
    if (!file) return false;
    CC_SHA256_CTX hash;
    CC_SHA256_Init(&hash);
    std::array<unsigned char, 65536> bytes;
    while (const auto count = std::fread(bytes.data(), 1, bytes.size(), file.get())) {
        CC_SHA256_Update(&hash, bytes.data(), static_cast<CC_LONG>(count));
    }
    if (std::ferror(file.get())) return false;
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &hash);
    char hex[65];
    for (size_t i = 0; i < sizeof(digest); ++i) std::snprintf(hex + 2*i, 3, "%02x", digest[i]);
    return std::string(hex) == "c49cf06c38af3d679d4d0ce6fece0c74cabfc911c521a5b9c25469595f9d0be5";
}

bool init_vad(sense_voice_state &state) {
    state.vad_ctx = ggml_init({2048, nullptr, true});
    if (!state.vad_ctx) return false;
    state.vad_lstm_context = ggml_new_tensor_1d(state.vad_ctx, GGML_TYPE_F32, 128);
    state.vad_lstm_hidden_state = ggml_new_tensor_1d(state.vad_ctx, GGML_TYPE_F32, 128);
    auto backend = state.backends.front();
    auto allocate = [backend](ggml_tensor *tensor, ggml_backend_buffer_t &buffer) {
        buffer = ggml_backend_alloc_buffer(backend, ggml_nbytes(tensor) + ggml_backend_get_alignment(backend));
        if (!buffer) return false;
        auto allocation = ggml_tallocr_new(buffer);
        ggml_tallocr_alloc(&allocation, tensor);
        return true;
    };
    return allocate(state.vad_lstm_context, state.vad_lstm_context_buffer)
        && allocate(state.vad_lstm_hidden_state, state.vad_lstm_hidden_state_buffer);
}

using SegmentCallback = void (*)(void *, size_t, size_t, const char *, const char *const *, size_t);

void decode(sense_voice_context &ctx, std::vector<float> &audio, size_t start, size_t end,
            SegmentCallback callback, void *output) {
    auto params = sense_voice_full_default_params(SENSE_VOICE_SAMPLING_GREEDY);
    params.n_threads = threads;
    // The feature extractor needs at least one full frame.
    auto &state = *ctx.state;
    state.result_all.resize(1);
    state.segmentIDs.assign(1, 0);
    auto &result = state.result_all.front();
    result.samples = audio;
    result.samples.resize(std::max<size_t>(audio.size(), frame_size), 0);
    if (sense_voice_batch_full(&ctx, params) != 0)
        throw std::runtime_error("SenseVoice decoding failed");

    std::string transcript;
    std::vector<const char *> markers;
    const auto &ids = result.tokens;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (!ids[i] || (i > 0 && ids[i] == ids[i - 1])) continue;
        const auto &token = ctx.vocab.id_to_token.at(ids[i]);
        if (token.compare(0, 2, "<|") == 0 && token.size() >= 4 &&
            token.compare(token.size() - 2, 2, "|>") == 0) {
            markers.push_back(token.c_str());
        } else if (i >= 4) {
            transcript += token;
        }
    }
    callback(output, start, end, transcript.c_str(), markers.data(), markers.size());
    state.result_all.clear();
}
}

extern "C" sense_voice_context *sv_load(const char *path, const char **error) noexcept {
    try {
        if (!verified_model(path)) {
            *error = "Model is missing or does not match the supported FP16 GGUF checksum. Run make model.";
            return nullptr;
        }
        auto registry = ggml_backend_reg_by_name("Metal");
        size_t available = 0, total = 0;
        if (registry && ggml_backend_reg_dev_count(registry) > 0)
            ggml_backend_dev_memory(ggml_backend_reg_dev_get(registry, 0), &available, &total);
        if (!total) {
            *error = "Metal backend is unavailable. Build with GGML_METAL=ON and run on Apple Silicon with GPU access.";
            return nullptr;
        }
        auto params = sense_voice_context_default_params();
        params.use_gpu = true;
        params.flash_attn = false;
        std::unique_ptr<sense_voice_context, decltype(&release)> ctx(
            sense_voice_small_init_from_file_with_params(path, params), release);
        if (ctx && ctx->state && !ctx->state->backends.empty() &&
            std::string(ggml_backend_reg_name(ggml_backend_dev_backend_reg(
                ggml_backend_get_device(ctx->state->backends.front())))) == "Metal" &&
            init_vad(*ctx->state)) {
            return ctx.release();
        }
    } catch (...) {
        // Exceptions must never cross the C ABI.
    }
    *error = "SenseVoice failed to initialize Metal and its inference resources. Check GPU access and server logs.";
    return nullptr;
}

extern "C" void sv_free(sense_voice_context *ctx) noexcept { release(ctx); }

extern "C" int sv_infer(sense_voice_context *ctx, const char *pcm, const char *language, bool itn,
                        SegmentCallback callback, void *output) noexcept {
    try {
        File file(std::fopen(pcm, "rb"), std::fclose);
        if (!file) return 1;
        ctx->language_id = sense_voice_lang_id(language);
        ctx->params.use_itn = itn;
        auto &state = *ctx->state;
        ggml_set_zero(state.vad_lstm_context);
        ggml_set_zero(state.vad_lstm_hidden_state);

        size_t offset = 0, start = 0, quiet = 0;
        std::array<int16_t, frame_size> input;
        std::vector<float> frame(frame_size);
        std::vector<float> speech;
        while (const auto count = std::fread(input.data(), sizeof(int16_t), input.size(), file.get())) {
            std::fill(frame.begin(), frame.end(), 0);
            for (size_t i = 0; i < count; ++i) frame[i] = input[i] / 32768.0f;
            float probability = 0;
            if (!silero_vad_encode_internal(*ctx, state, frame, threads, probability)) return 1;
            if (probability >= 0.5f || !speech.empty()) {
                if (speech.empty()) start = offset;
                speech.insert(speech.end(), input.begin(), input.begin() + count);
                quiet = probability >= 0.35f ? 0 : quiet + count;
                if (quiet >= rate / 5 || speech.size() >= max_segment) {
                    const size_t trailing = quiet >= rate / 5 ? quiet - rate / 20 : 0;
                    speech.resize(speech.size() - trailing);
                    if (speech.size() >= rate / 10)
                        decode(*ctx, speech, start, offset + count - trailing, callback, output);
                    speech.clear();
                    quiet = 0;
                }
            }
            offset += count;
        }
        if (std::ferror(file.get())) return 1;
        if (speech.size() >= rate / 10) decode(*ctx, speech, start, offset, callback, output);
        return 0;
    } catch (...) {
        return 1;
    }
}
