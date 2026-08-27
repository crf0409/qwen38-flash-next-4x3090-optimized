#!/usr/bin/env bash
set -euo pipefail

QWEN38_SERVICE="${QWEN38_SERVICE:-qwen38-llama-server.service}"
QWEN38_HEALTH_URL="${QWEN38_HEALTH_URL:-http://127.0.0.1:30000/health}"

systemctl show "${QWEN38_SERVICE}" \
    -p ActiveState -p SubState -p MainPID -p Restart -p NRestarts \
    -p MemoryCurrent -p MemoryPeak -p MemorySwapCurrent
curl -fsS --max-time 2 "${QWEN38_HEALTH_URL}"
echo
nvidia-smi \
    --query-gpu=index,name,memory.used,memory.free,power.draw,utilization.gpu \
    --format=csv,noheader
