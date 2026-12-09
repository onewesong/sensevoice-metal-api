# SenseVoice Metal API

A loopback HTTP service for SenseVoice Small on Apple Silicon. Rust handles multipart uploads, FFmpeg decoding and request scheduling. A C ABI bridge calls SenseVoice.cpp in-process and reads its CTC output directly.

## Build and run

Install Xcode Command Line Tools, Rust with Cargo and Clippy, CMake, FFmpeg, Git, curl and Python 3. Then run:

```sh
make bootstrap
make model
make run
```

`make bootstrap` checks out SenseVoice.cpp at `6503f51c2357034e1443c86dabeb24ad026c4b45` with its pinned ggml submodule and compiles Metal into the native dependencies under `.deps/`. `make model` downloads the compatible FP16 GGUF with embedded Silero VAD from ModelScope and checks its SHA-256. Both the download and model loader check the same digest. The model is about 470 MB.

To use an existing source checkout, set `SENSEVOICE_SOURCE` to its path and keep the default build directory under this project. An existing compatible native build can also be selected with `SENSEVOICE_BUILD`. Keep that directory available at runtime because the executable links its ggml libraries.

## Requests

```sh
curl -sS http://127.0.0.1:8080/healthz
curl -sS http://127.0.0.1:8080/v1/models
curl -sS http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@sample.wav -F language=auto -F itn=true -F include_tags=true
curl -sS http://127.0.0.1:8080/v1/audio/analysis \
  -F file=@sample.wav -F language=auto
```

The [OpenAPI contract](openapi.yaml) specifies all responses. The audio routes accept WAV, MP3, M4A and FLAC. `language` accepts `auto`, `zh`, `yue`, `en`, `ja` and `ko`. Inverse text normalization defaults to on. Transcription includes tags only with `include_tags=true`. Analysis always returns tags, including null for a missing language or emotion and an empty array for missing events. Labels retain the model vocabulary's spelling. Both routes report VAD offsets in seconds from the start of the original audio. Continuous speech is split at most every 20 seconds. The first release supports file uploads.

Uploads are streamed to temporary files and capped at 100 MiB. FFmpeg decodes the first audio track to 16 kHz mono PCM, with a 60-minute limit enforced by counting samples. Upload and decoding have a shared 180-second deadline. Each error response contains `error.code` and `error.message`. A dedicated inference thread shares a single model between the two routes. Up to eight ready jobs can wait behind the active job. A full inference queue or saturated upload processing returns HTTP 503. The first valid audio request loads the model. Requests to `/healthz` and `/v1/models` leave it unloaded. A failed model initialization returns `model_load_failed`, and the next valid request retries.

| Environment variable | Default |
| --- | --- |
| `SENSEVOICE_BIND` | `127.0.0.1:8080`. Only loopback addresses are accepted. |
| `SENSEVOICE_MODEL` | `models/sense-voice-small-fp16.gguf`. |
| `SENSEVOICE_IDLE_SECONDS` | `900`. Positive seconds since the last inference finished before the worker frees the model and Metal resources. |

## Checks

```sh
python3 -m pip install openapi-spec-validator
make check
make test
make smoke SAMPLE=/path/to/real-speech.wav
```

The smoke test launches an isolated loopback server using the real Metal model. It checks both endpoints, model-emitted tags, VAD offsets after adding silence, all four input formats, invalid input and size limits, shared queue saturation, and idle unload and reload. It reports cold and warm HTTP timings.

### Apple Silicon mini acceptance

The pinned FP16 model and the upstream Mandarin sample passed the Metal smoke test. Cold transcription took 0.595 s, warm analysis took 0.168 s, and the first transcription after idle unload took 0.589 s. These times include upload and decoding on loopback. The idle timeout was shortened to 3 s for the test. Adding 2 s of silence shifted the first speech segment by 1.960 s in MP3, M4A and FLAC. With one request active, eight queued jobs completed and five additional requests received JSON HTTP 503.

SenseVoice.cpp and its ggml submodule are MIT-licensed. Their notices are in [LICENSE](LICENSE) and [LICENSE.ggml](LICENSE.ggml). The project downloads model weights separately from [SenseVoiceGGUF](https://www.modelscope.cn/models/lovemefan/SenseVoiceGGUF).
