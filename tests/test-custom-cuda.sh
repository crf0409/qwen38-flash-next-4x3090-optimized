#!/usr/bin/env bash
set -euo pipefail

QWEN38_BUNDLE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
QWEN38_WORKSPACE_ROOT="${QWEN38_WORKSPACE_ROOT:-$(cd -- "${QWEN38_BUNDLE_DIR}/.." && pwd)}"
QWEN38_LLAMA_DIR="${QWEN38_LLAMA_DIR:-${QWEN38_WORKSPACE_ROOT}/llama.cpp-qwen38}"

cmake --build "${QWEN38_LLAMA_DIR}/build-qwen38" \
    --target llama-server test-backend-ops -j "${QWEN38_BUILD_JOBS:-4}"
"${QWEN38_LLAMA_DIR}/build-qwen38/bin/test-backend-ops" \
    test -b CUDA0 -o GET_ROWS -p 'type=iq4_nl,n=160' -j 4
