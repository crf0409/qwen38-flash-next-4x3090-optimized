#!/usr/bin/env bash
set -euo pipefail

QWEN38_SERVICE="${QWEN38_SERVICE:-qwen38-llama-server.service}"
sudo systemctl stop "${QWEN38_SERVICE}"
echo "Stopped ${QWEN38_SERVICE}; model VRAM has been released."
