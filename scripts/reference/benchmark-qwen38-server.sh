#!/usr/bin/env bash
set -euo pipefail

QWEN38_BENCH_URL="${QWEN38_BENCH_URL:-http://127.0.0.1:30000/v1/chat/completions}"
QWEN38_BENCH_MODEL="${QWEN38_BENCH_MODEL:-qwen3.8-flash-next-q3}"
QWEN38_BENCH_KIND="${1:-short}"
QWEN38_BENCH_TAG="$(date +%s%N)"

case "${QWEN38_BENCH_KIND}" in
    short)
        QWEN38_BENCH_CONTENT="BENCH-${QWEN38_BENCH_TAG}：请连续讨论本地大模型推理优化，输出足够长的中文段落。"
        QWEN38_BENCH_MAX_TOKENS=256
        ;;
    long)
        QWEN38_BENCH_PREFIX="$(awk 'BEGIN { for (i = 0; i < 4000; ++i) printf "alpha beta gamma delta " }')"
        QWEN38_BENCH_CONTENT="BENCH-${QWEN38_BENCH_TAG} ${QWEN38_BENCH_PREFIX} 请忽略前面的重复词，连续讨论本地大模型推理优化。"
        QWEN38_BENCH_MAX_TOKENS=128
        ;;
    *)
        echo "Usage: $0 {short|long}" >&2
        exit 2
        ;;
esac

jq -nc \
    --arg model "${QWEN38_BENCH_MODEL}" \
    --arg content "${QWEN38_BENCH_CONTENT}" \
    --argjson max_tokens "${QWEN38_BENCH_MAX_TOKENS}" \
        '{model: $model, messages: [{role: "user", content: $content}], temperature: 0.2, max_tokens: $max_tokens, ignore_eos: true, stream: true}' |
    curl -fsS --max-time 600 \
        -H 'Content-Type: application/json' \
        --data-binary @- \
        -o /dev/null \
        -w "${QWEN38_BENCH_KIND} http=%{http_code} total=%{time_total}s first_byte=%{time_starttransfer}s\n" \
        "${QWEN38_BENCH_URL}"
