#!/usr/bin/env bash
set -euo pipefail

QWEN38_BUNDLE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
QWEN38_WORKSPACE_ROOT="${QWEN38_WORKSPACE_ROOT:-$(cd -- "${QWEN38_BUNDLE_DIR}/.." && pwd)}"
QWEN38_SERVICE="${QWEN38_SERVICE:-qwen38-llama-server.service}"
QWEN38_LOG="${QWEN38_LOG:-${QWEN38_BUNDLE_DIR}/logs/final/llama-server.log}"

if systemctl is-active --quiet "${QWEN38_SERVICE}"; then
    sudo systemctl stop "${QWEN38_SERVICE}"
fi
sudo systemctl reset-failed "${QWEN38_SERVICE}" 2>/dev/null || true

sudo systemd-run \
    --unit="${QWEN38_SERVICE}" \
    --collect \
    --description='Qwen3.8 Flash Next optimized llama.cpp server' \
    --setenv="QWEN38_WORKSPACE_ROOT=${QWEN38_WORKSPACE_ROOT}" \
    --property=Type=simple \
    --property=Restart=on-failure \
    --property=RestartSec=5s \
    --property=MemorySwapMax=0 \
    --property=TimeoutStopSec=20s \
    --property="StandardOutput=append:${QWEN38_LOG}" \
    --property="StandardError=append:${QWEN38_LOG}" \
    "${QWEN38_BUNDLE_DIR}/run-server.sh"

echo "Service: ${QWEN38_SERVICE}"
echo "Log: ${QWEN38_LOG}"
echo "Health: http://127.0.0.1:30000/health"
