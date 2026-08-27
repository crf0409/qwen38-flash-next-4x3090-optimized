# Qwen3.8 Flash Next 四卡 3090 优化部署包

[中文](README.md) | [English](README_EN.md)

这是本机 Qwen3.8 Flash Next 部署、源码适配、性能实验和 OpenCode 配置的
汇总目录。默认方案是 llama.cpp + UD-Q3_K_XL，支持 262144 上下文与图片输入。

模型权重和编译目录没有重复复制；本目录默认引用上级工作区现有文件，因此只占
约 24 MB，而不是再次占用近百 GB。

## 当前最佳方案

- 4 × RTX 3090 24 GiB，layer split 为 `10,13,12,13`。
- 26.82 GiB PLE/N-gram embedding 按 `4,4,4,4` 个头驻留四卡。
- Q4_0 KV cache，262144 上下文，batch 2048，ubatch 512。
- BF16 mmproj 驻留 CUDA0，图片最少 1024 个视觉 token。
- 自定义 IQ4_NL 160 元素行 CUDA `GET_ROWS` 内核。
- QSA/PLE 图输入支持复用，CUDA Graph 已启用。
- systemd 服务禁用 swap，并可在失败后自动重启。

实测结果：

| 场景 | 预填 | 生成 | 总耗时 |
| --- | ---: | ---: | ---: |
| 48-token 输入，生成 256 token | 121.9–122.5 tok/s | 53.9 tok/s | 5.12 s |
| 16048-token 输入，生成 128 token | 793.1 tok/s | 39.05 tok/s | 23.49 s |
| 1108-token 图片输入，生成 133 token | 487.8 tok/s | 54.5 tok/s | 4.69 s |

最终服务常驻 RAM 约 3.96 GB，服务 swap 为 0；文本短/长基准期间磁盘读取、
major fault、swap-in 和 swap-out 增量均为 0。四卡峰值显存约为
23.51/23.95/23.00/23.91 GiB。

## 快速使用

前台启动：

```bash
./run-server.sh
```

临时 systemd 服务：

```bash
./start-service.sh
./status.sh
./stop-service.sh
```

安装为开机可启动的永久 systemd 服务：

```bash
./install-systemd-service.sh
```

基准和图片测试：

```bash
./benchmark.sh short
./benchmark.sh long
./tests/test-multimodal.sh /absolute/path/to/image.jpg
./tests/test-custom-cuda.sh
```

## 目录结构

```text
.
├── run-server.sh                 # 当前正式参数
├── start-service.sh              # 临时 systemd 启动
├── install-systemd-service.sh    # 安装永久 systemd 单元
├── stop-service.sh
├── status.sh
├── benchmark.sh
├── config/                       # 运行环境与 OpenCode 配置
├── docs/                         # 项目、实验、构建和权重说明
├── external/                     # 本机外部资源链接说明（链接本身不上传）
├── logs/                         # 最终、llama.cpp、SGLang、下载日志
├── patches/                      # 两套仓库的完整 git diff
├── scripts/reference/            # 工作区原始启动/实验脚本
├── source-snapshots/             # 所有修改文件的完整快照
├── systemd/                      # 永久服务单元
├── third-party-licenses/         # llama.cpp 与 SGLang 上游许可证
└── tests/                        # 多模态与 CUDA 回归测试
```

## 重要说明

当前默认配置把显存压得很满，GPU1/GPU3 空闲显存最低约 180/218 MiB。
服务运行时不要再启动其他 CUDA 程序。需要留出显存时，可以把
`LLAMA_QWEN4EXP_PLE_GPU_SPLIT` 改为 `3,4,4,4`，代价是一个 PLE 头回到 CPU。

源码补丁基于：

- llama.cpp-qwen38：`6c5afc86ae84448ae4d744e357017e2c490ad9c3`
- sglang-qwen38flashnext-local：`73a255206f916366c8d26d4022f82ddfb0ab558d`

详细信息见：

- [项目与架构汇总](docs/PROJECT_SUMMARY.md)
- [本机配置与优化前后性能](docs/HARDWARE_AND_PERFORMANCE.md)
- [Hardware and before/after performance (English)](docs/HARDWARE_AND_PERFORMANCE_EN.md)
- [完整实验报告](docs/EXPERIMENT_REPORT.md)
- [源码构建与补丁复现](docs/BUILD_AND_PATCH.md)
- [权重和外部依赖清单](docs/ARTIFACTS.md)
- [OpenCode 配置](docs/OPENCODE.md)
- [整理包验收结果](docs/VALIDATION.md)
- [第三方许可证说明](THIRD_PARTY_NOTICES.md)
