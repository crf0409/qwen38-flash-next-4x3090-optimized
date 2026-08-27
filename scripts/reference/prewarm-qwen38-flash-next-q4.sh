#!/usr/bin/env bash
set -euo pipefail

QWEN38_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
QWEN38_PLE_SHARD="${QWEN38_ROOT}/Qwen3.8-Flash-Next-GGUF-UD-Q4_K_XL/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

if [[ ! -f "${QWEN38_PLE_SHARD}" ]]; then
    echo "Missing PLE shard: ${QWEN38_PLE_SHARD}" >&2
    exit 1
fi

exec dd \
    if="${QWEN38_PLE_SHARD}" \
    of=/dev/null \
    iflag=skip_bytes,count_bytes \
    skip=682472000 \
    count=28800138240 \
    bs=16M \
    status=progress
