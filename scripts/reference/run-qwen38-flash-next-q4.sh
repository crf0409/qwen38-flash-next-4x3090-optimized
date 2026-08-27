#!/usr/bin/env bash
set -euo pipefail

QWEN38_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
QWEN38_BIN="${QWEN38_ROOT}/llama.cpp-qwen38/build-qwen38/bin/llama-server"
QWEN38_MODEL="${QWEN38_ROOT}/Qwen3.8-Flash-Next-GGUF-UD-Q4_K_XL/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"
QWEN38_MMPROJ="${QWEN38_ROOT}/Qwen3.8-Flash-Next-GGUF-UD-Q4_K_XL/mmproj-BF16.gguf"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

for QWEN38_REQUIRED in "${QWEN38_BIN}" "${QWEN38_MODEL}" "${QWEN38_MMPROJ}"; do
    if [[ ! -f "${QWEN38_REQUIRED}" ]]; then
        echo "Missing required file: ${QWEN38_REQUIRED}" >&2
        exit 1
    fi
done

exec "${QWEN38_BIN}" \
    --model "${QWEN38_MODEL}" \
    --mmproj "${QWEN38_MMPROJ}" \
    --mmproj-device CUDA1 \
    --alias qwen3.8-flash-next-q4 \
    --host "${QWEN38_HOST:-127.0.0.1}" \
    --port "${QWEN38_PORT:-30000}" \
    --parallel 1 \
    --ctx-size 262144 \
    --batch-size 2048 \
    --ubatch-size 512 \
    --flash-attn on \
    --cache-type-k q8_0 \
    --cache-type-v q8_0 \
    --split-mode layer \
    --tensor-split 11,12,12,13 \
    --n-gpu-layers all \
    --fit off \
    --override-tensor per_layer_token_embd.weight=CPU \
    --threads 20 \
    --threads-batch 20 \
    --load-mode mmap \
    --image-min-tokens 1024 \
    --metrics \
    --reasoning-format deepseek
