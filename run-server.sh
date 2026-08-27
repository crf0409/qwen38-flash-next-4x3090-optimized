#!/usr/bin/env bash
set -euo pipefail

QWEN38_BUNDLE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
QWEN38_WORKSPACE_ROOT="${QWEN38_WORKSPACE_ROOT:-$(cd -- "${QWEN38_BUNDLE_DIR}/.." && pwd)}"
QWEN38_BIN="${QWEN38_BIN:-${QWEN38_WORKSPACE_ROOT}/llama.cpp-qwen38/build-qwen38/bin/llama-server}"
QWEN38_MODEL="${QWEN38_MODEL:-${QWEN38_WORKSPACE_ROOT}/Qwen3.8-Flash-Next-GGUF-UD-Q3_K_XL/UD-Q3_K_XL/Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00003.gguf}"
QWEN38_MMPROJ="${QWEN38_MMPROJ:-${QWEN38_WORKSPACE_ROOT}/Qwen3.8-Flash-Next-GGUF-UD-Q4_K_XL/mmproj-BF16.gguf}"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export LLAMA_QWEN4EXP_PLE_GPU_SPLIT="${LLAMA_QWEN4EXP_PLE_GPU_SPLIT:-4,4,4,4}"

for QWEN38_REQUIRED in "${QWEN38_BIN}" "${QWEN38_MODEL}" "${QWEN38_MMPROJ}"; do
    if [[ ! -f "${QWEN38_REQUIRED}" ]]; then
        echo "Missing required file: ${QWEN38_REQUIRED}" >&2
        exit 1
    fi
done

exec "${QWEN38_BIN}" \
    --model "${QWEN38_MODEL}" \
    --mmproj "${QWEN38_MMPROJ}" \
    --mmproj-device "${QWEN38_MMPROJ_DEVICE:-CUDA0}" \
    --alias "${QWEN38_MODEL_ALIAS:-qwen3.8-flash-next-q3}" \
    --host "${QWEN38_HOST:-127.0.0.1}" \
    --port "${QWEN38_PORT:-30000}" \
    --parallel 1 \
    --ctx-size 262144 \
    --batch-size 2048 \
    --ubatch-size 512 \
    --flash-attn on \
    --cache-type-k q4_0 \
    --cache-type-v q4_0 \
    --split-mode layer \
    --tensor-split "${QWEN38_TENSOR_SPLIT:-10,13,12,13}" \
    --n-gpu-layers all \
    --fit off \
    --override-tensor per_layer_token_embd.weight=CPU \
    --threads "${QWEN38_THREADS:-20}" \
    --threads-batch "${QWEN38_THREADS_BATCH:-20}" \
    --load-mode mmap \
    --image-min-tokens "${QWEN38_IMAGE_MIN_TOKENS:-1024}" \
    --cache-ram "${QWEN38_PROMPT_CACHE_MIB:-8192}" \
    --metrics \
    --reasoning-format deepseek \
    --log-verbosity "${QWEN38_LOG_VERBOSITY:-4}"
