UPSTREAM_REV := 6503f51c2357034e1443c86dabeb24ad026c4b45
GGML_REV := b2a092a7000391461fb48764485e7105e78fed42
GGML_PATH := sense-voice/csrc/third-party/ggml
UPSTREAM_URL := https://github.com/lovemefan/SenseVoice.cpp.git
MODEL_REV := 627e3fc2a78ddce3fab58bd65d690e15e5ef40b6
MODEL_SHA := c49cf06c38af3d679d4d0ce6fece0c74cabfc911c521a5b9c25469595f9d0be5
MODEL_FILE := sense-voice-small-fp16.gguf
MODEL_URL := https://www.modelscope.cn/models/lovemefan/SenseVoiceGGUF/resolve/$(MODEL_REV)/$(MODEL_FILE)

export SENSEVOICE_SOURCE ?= .deps/SenseVoice.cpp
export SENSEVOICE_BUILD ?= .deps/build
export SENSEVOICE_MODEL ?= models/$(MODEL_FILE)
JOBS ?= 4

.PHONY: bootstrap model build run check test smoke
bootstrap:
	@command -v cmake >/dev/null
	@command -v ffmpeg >/dev/null
	@if [ ! -d "$(SENSEVOICE_SOURCE)/.git" ]; then \
		git clone --no-checkout "$(UPSTREAM_URL)" "$(SENSEVOICE_SOURCE)" && \
		git -C "$(SENSEVOICE_SOURCE)" checkout --detach "$(UPSTREAM_REV)" && \
		git -C "$(SENSEVOICE_SOURCE)" submodule update --init --recursive; \
	fi
	@test "$$(git -C "$(SENSEVOICE_SOURCE)" rev-parse HEAD)" = "$(UPSTREAM_REV)"
	@test -f "$(SENSEVOICE_SOURCE)/$(GGML_PATH)/include/ggml.h"
	@test "$$(git -C "$(SENSEVOICE_SOURCE)/$(GGML_PATH)" rev-parse HEAD)" = "$(GGML_REV)"
	cmake -S "$(SENSEVOICE_SOURCE)" -B "$(SENSEVOICE_BUILD)" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DSENSE_VOICE_BUILD_EXAMPLES=OFF
	cmake --build "$(SENSEVOICE_BUILD)" --config Release --target sense-voice-core --parallel "$(JOBS)"

model:
	@set -eu; \
	if [ ! -f "$(SENSEVOICE_MODEL)" ]; then \
		mkdir -p "$$(dirname "$(SENSEVOICE_MODEL)")"; \
		part=$$(mktemp "$(SENSEVOICE_MODEL).XXXXXX"); \
		trap 'rm -f "$$part"' EXIT; \
		curl -fL --retry 2 "$(MODEL_URL)" -o "$$part"; \
		echo "$(MODEL_SHA)  $$part" | shasum -a 256 -c -; \
		mv "$$part" "$(SENSEVOICE_MODEL)"; \
	else \
		echo "$(MODEL_SHA)  $(SENSEVOICE_MODEL)" | shasum -a 256 -c -; \
	fi

build:
	cargo build --release --locked

run: build
	./target/release/sensevoice-metal-api

check:
	cargo fmt --check
	cargo clippy --locked --all-targets -- -D warnings
	openapi-spec-validator openapi.yaml

test:
	cargo test --locked

smoke: build
	python3 scripts/smoke.py "$(SAMPLE)"
