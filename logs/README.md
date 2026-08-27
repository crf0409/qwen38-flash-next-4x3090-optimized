# 日志分类

- `final/`：最终正式服务日志、权重校验结果。
- `experiments/llama.cpp/`：CPU PLE、混合 PLE、全 GPU PLE、tensor split、
  CUDA scheduler debug、graph reuse 和构建日志。
- `experiments/sglang/`：FP8、CPU offload、pageable host、串行加载等实验。
- `downloads/`：ModelScope 国内直连下载、mmproj、预热和量化过程日志。

默认方案的关键结果以 `final/llama-qwen38-q3-optimized.log` 和
`docs/EXPERIMENT_REPORT.md` 为准。
