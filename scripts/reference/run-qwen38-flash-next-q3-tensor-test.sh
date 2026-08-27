#!/usr/bin/env bash
set -euo pipefail

QWEN38_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
QWEN38_BIN="${QWEN38_ROOT}/llama.cpp-qwen38/build-qwen38/bin/llama-server"
QWEN38_MODEL="${QWEN38_ROOT}/Qwen3.8-Flash-Next-GGUF-UD-Q3_K_XL/UD-Q3_K_XL/Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00003.gguf"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

exec "${QWEN38_BIN}" \
    --model "${QWEN38_MODEL}" \
    --alias qwen3.8-flash-next-q3 \
    --host 127.0.0.1 \
    --port 30000 \
    --parallel 1 \
    --ctx-size 262144 \
    --batch-size 512 \
    --ubatch-size 128 \
    --flash-attn on \
    --cache-type-k q4_0 \
    --cache-type-v q4_0 \
    --split-mode tensor \
    --n-gpu-layers all \
    --fit off \
    --threads 20 \
    --threads-batch 20 \
    --load-mode mmap \
    --metrics \
    --reasoning-format deepseek \
    --log-verbosity 4
