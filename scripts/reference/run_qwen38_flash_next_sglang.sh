#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONUNBUFFERED=1
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost
# systemd does not inherit the interactive shell's CUDA_HOME. Pin TileLang
# JIT compilation to the complete, internally consistent system toolkit; the
# Python environment currently contains mixed CUDA 13.0/13.4 wheel headers.
export CUDA_HOME=/usr/local/cuda-12.4
export CUDA_PATH=/usr/local/cuda-12.4
export PATH="${CUDA_HOME}/bin:${PATH}"
export SGLANG_SERIALIZE_MODEL_INIT_ACROSS_TP=1
export SGLANG_QWEN4_PLE_PAGEABLE_HOST=1

exec /home/siton02/miniconda3/envs/sglang_qwen38/bin/python \
  -m sglang.launch_server \
  --model-path /home/siton02/disk_sdg/md0_backup_2026-04-28/crf/qwensb/Qwen3.8-Flash-Next-FP8 \
  --host 127.0.0.1 \
  --port 30000 \
  --tp-size 4 \
  --ep-size 4 \
  --context-length 4096 \
  --max-total-tokens 4096 \
  --max-running-requests 1 \
  --max-prefill-tokens 4096 \
  --chunked-prefill-size 1024 \
  --mem-fraction-static 0.94 \
  --max-mamba-cache-size 5 \
  --ple-offload-embedding \
  --cpu-offload-gb 11 \
  --offload-mode cpu \
  --startup-weight-load-mode serial \
  --weight-loader-drop-cache-after-load \
  --mm-processor-worker-num 1 \
  --disable-custom-all-reduce \
  --cuda-graph-backend-decode disabled \
  --cuda-graph-backend-prefill disabled \
  --skip-server-warmup
