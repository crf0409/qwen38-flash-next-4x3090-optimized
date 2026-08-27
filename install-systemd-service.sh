#!/usr/bin/env bash
set -euo pipefail

QWEN38_BUNDLE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
QWEN38_UNIT_SOURCE="${QWEN38_BUNDLE_DIR}/systemd/qwen38-llama-server.service"
QWEN38_UNIT_TARGET="/etc/systemd/system/qwen38-llama-server.service"

sudo install -m 0644 "${QWEN38_UNIT_SOURCE}" "${QWEN38_UNIT_TARGET}"
sudo systemctl daemon-reload
sudo systemctl enable --now qwen38-llama-server.service
systemctl status qwen38-llama-server.service --no-pager -l
