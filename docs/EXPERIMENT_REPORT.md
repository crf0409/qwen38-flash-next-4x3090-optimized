# 完整实验报告

## 结论摘要

最终方案相对最初 CPU-PLE 基线，把短文本生成从 40.27 tok/s 提高到
53.9 tok/s，提升约 34%；16K 后的生成从 31.56 tok/s 提高到 39.05 tok/s。
服务常驻 RAM 从约 43–45 GiB 降到约 3.96 GB，推理期间没有模型磁盘读取、
major fault 或服务 swap。

## 实验路径

| 阶段 | 方案 | 结果 |
| --- | --- | --- |
| 1 | 官方/本地 SGLang FP8，TP4/EP4 | 125B 主体加增强/PLE 模块无法稳定全部塞入 4×24 GiB |
| 2 | SGLang PLE CPU offload、串行加载、pageable host | 降低瞬时显存，但 RAM 压力和主机交换延迟明显；出现过 RAM OOM |
| 3 | Unsloth UD-Q4_K_XL GGUF | 权重质量更高，但总尺寸约 103.69 GiB，四卡无法让主要模块充分驻留 |
| 4 | UD-Q3_K_XL + CPU PLE | 可稳定运行；短生成约 40.27 tok/s，但 26.82 GiB PLE 留在 RAM |
| 5 | llama.cpp tensor split | Qwen3.8 recurrent/index KV 图发生 shape assertion，不适合作为生产路径 |
| 6 | PLE 四卡切分初版 | 能加载，但 IQ4_NL 行宽 160 不受 CUDA `GET_ROWS` 支持，调度器复制数 GiB 权重回主机，极慢 |
| 7 | 新增 IQ4_NL CUDA 内核 | PLE gather 真正在 GPU 执行，主机巨量复制消失 |
| 8 | QSA/PLE graph input 复用 | CUDA Graph decode 生效，生成速度从约 39.6 提升到约 52.8 tok/s |
| 9 | 16 个 PLE 头全上卡 + mmproj | 文本、262K 预分配、真实 JPEG 和 OpenCode 全部通过 |

## 固定基线和最终结果

### 初始 CPU-PLE 基线

| 场景 | 预填 | 生成 | 总耗时 |
| --- | ---: | ---: | ---: |
| 48-token / 256-token 输出 | 119.67 tok/s | 40.27 tok/s | 6.73 s |
| 16048-token / 128-token 输出 | 800.46 tok/s | 31.56 tok/s | 24.07 s |

CPU-PLE graph reuse 对照组的短生成可达到约 54.22 tok/s，但仍占用约
45.43 GB 服务内存。这个对照说明生成提升主要来自图复用，而全 GPU PLE 的核心
价值是去除约 40 GB 常驻 RAM/文件映射压力，并改善长上下文预填与稳定性。

### 最终正式配置

| 场景 | 预填 | 生成 | 模型总耗时 | HTTP/CLI 总耗时 |
| --- | ---: | ---: | ---: | ---: |
| 短文本 48+256 | 121.85–122.52 tok/s | 53.90–53.91 tok/s | 5.12 s | 5.42–5.49 s |
| 长文本 16048+128 | 793.10 tok/s | 39.05 tok/s | 23.49 s | 23.95 s |
| API 图片 1108+133 | 487.77 tok/s | 54.50 tok/s | 4.69 s | 4.81 s |
| OpenCode 图片 8573+137 | 795.95 tok/s | 44.54 tok/s | 13.82 s | 18.22 s |

OpenCode 冷请求包含约 8.6K agent/system/image token，因此端到端时间高于直接
API；模型本身没有额外降速。`opencode run` 显式传 `--title` 可避免自动标题生成
造成的第二次模型请求。

## 资源验证

- 空闲时显存：约 23.51/23.95/23.00/23.91 GiB 已使用。
- 16K 文本峰值功耗：约 158/184/187/181 W。
- 1024 视觉 token 图片请求 GPU0 峰值约 214 W。
- 服务 `MemoryCurrent` 约 3.96 GB，`MemorySwapCurrent=0`。
- 固定短短长整轮基准：block-device read bytes 增量 0。
- 同一轮 `pgmajfault`、`pswpin`、`pswpout` 增量均为 0。
- CUDA Graph 日志显示 decode graph 持续复用。

## 失败方案保留的意义

`logs/experiments` 和 `scripts/reference` 中保留了 tensor split、CPU PLE、混合
PLE、调度器 debug、FP8/SGLang offload 等记录，便于未来显卡或内存扩容后重新
评估；它们不应直接替代根目录的正式启动脚本。
