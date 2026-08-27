#!/usr/bin/env bash
set -euo pipefail

QWEN38_IMAGE="${1:?Usage: $0 /absolute/path/to/image}"
QWEN38_API_URL="${QWEN38_API_URL:-http://127.0.0.1:30000/v1/chat/completions}"
QWEN38_MODEL="${QWEN38_MODEL_ALIAS:-qwen3.8-flash-next-q3}"

if [[ ! -f "${QWEN38_IMAGE}" ]]; then
    echo "Image not found: ${QWEN38_IMAGE}" >&2
    exit 1
fi

base64 -w0 "${QWEN38_IMAGE}" |
jq -Rs --arg model "${QWEN38_MODEL}" \
    '{model:$model,messages:[{role:"user",content:[{type:"text",text:"请用一句中文准确描述图片主要内容。"},{type:"image_url",image_url:{url:("data:image/jpeg;base64," + .)}}]}],temperature:0,max_tokens:256,stream:false}' |
curl -fsS --max-time 180 \
    -H 'Content-Type: application/json' \
    --data-binary @- \
    "${QWEN38_API_URL}" |
jq '{answer:.choices[0].message.content,usage,timings,error}'
