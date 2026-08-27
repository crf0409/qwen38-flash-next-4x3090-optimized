# 本机配置与 Qwen3.8 Flash Next 优化前后性能

[中文版](HARDWARE_AND_PERFORMANCE.md) | [English version](HARDWARE_AND_PERFORMANCE_EN.md)

本文记录 2026-08-27 在本机完成的 Qwen3.8 Flash Next 部署环境、测试方法、
主要源码优化和优化前后固定基准。数据来自同一台机器、同一套 GGUF 权重和
`llama-server` 日志，便于复现和判断优化收益来自哪里。

## 1. 本机硬件配置

### CPU 与 NUMA

| 项目 | 配置 |
| --- | --- |
| CPU | 2 × Intel Xeon Silver 4210R @ 2.40 GHz |
| 每路核心 | 10 核 / 20 线程 |
| 总计 | 20 物理核心 / 40 逻辑 CPU |
| NUMA | 2 个节点 |
| NUMA0 CPU | 0-9, 20-29 |
| NUMA1 CPU | 10-19, 30-39 |

### GPU

| GPU | 型号 | 显存 | NUMA | 相邻 GPU |
| --- | --- | ---: | ---: | --- |
| GPU0 | NVIDIA GeForce RTX 3090 | 24 GiB | 0 | GPU1（NODE） |
| GPU1 | NVIDIA GeForce RTX 3090 | 24 GiB | 0 | GPU0（NODE） |
| GPU2 | NVIDIA GeForce RTX 3090 | 24 GiB | 1 | GPU3（NODE） |
| GPU3 | NVIDIA GeForce RTX 3090 | 24 GiB | 1 | GPU2（NODE） |

四卡总显存为 96 GiB，单卡功耗上限 350 W。机器没有 NVLink，也没有可用的
CUDA P2P；GPU0/1 与 GPU2/3 之间的通信还要跨 CPU NUMA 互联。因此 layer
split 下单 token 会依次经过多张 GPU，功耗和利用率不会像数据并行那样同时拉满。

### 内存和存储

| 项目 | 配置 |
| --- | --- |
| 物理内存 | 125 GiB 可见（128 GB 级） |
| 系统 swap | 127 GiB；模型服务 cgroup 强制 `MemorySwapMax=0` |
| 工作区文件系统 | `/dev/sdf1`，ext4，7.3 TiB |
| 测试时空间 | 已用 6.7 TiB，可用约 177 GiB |
| 其他阵列 | 2 × 1.8 TiB RAID0，挂载到 `/home/siton02/md0` |

模型服务禁用 swap 只作用于该 systemd cgroup；系统中其他程序仍可能占用全局
swap，不能把 `free` 输出中的全局 swap 使用量误认为模型正在交换权重。

## 2. 软件环境

| 项目 | 版本/配置 |
| --- | --- |
| 操作系统 | Ubuntu 24.04.3 LTS |
| Kernel | 6.17.0-40-generic |
| NVIDIA Driver | 580.126.09 |
| CUDA Toolkit | 12.4.131 |
| GCC | 13.3.0 |
| CMake | 3.28.3 |
| GPU 架构 | CUDA SM 86 |
| OpenCode | 1.18.23 |
| llama.cpp 基线 | `6c5afc86ae84448ae4d744e357017e2c490ad9c3` |
| 构建 | Release、CUDA、CUDA Graph、native CPU，关闭 CURL |

## 3. 模型与最终部署参数

| 项目 | 最终值 |
| --- | --- |
| 主模型 | `Qwen3.8-Flash-Next-UD-Q3_K_XL` |
| 主模型大小 | 89,986,353,824 bytes，约 83.81 GiB |
| 视觉投影 | BF16 mmproj，约 865.5 MiB |
| API 上下文 | 262144 token |
| 并发槽 | 1 |
| batch / ubatch | 2048 / 512 |
| KV cache | Q4_0 / Q4_0 |
| Layer split | `10,13,12,13` |
| PLE/N-gram split | `4,4,4,4` 个头 |
| mmproj device | CUDA0 |
| 图片最小 token | 1024 |

PLE 张量 `per_layer_token_embd.weight` 约 26.82 GiB，共 16 个头，单头约
1.72 GiB。最终实现把它切成四个约 6.87 GiB 的 GPU buffer，使 16 个头全部
驻留四卡，不再在每轮推理时从主机 RAM gather 巨型权重。

## 4. 优化前的问题

最初可运行配置把 PLE 留在 CPU，主模型其余部分按层放入四卡：

- 每卡只使用约 17.2–17.3 GiB 显存，GPU 功率偏低。
- 服务 RAM 在长请求后约 43–45 GiB，其中大部分与 PLE/mmap 页面有关。
- PLE gather 和图调度导致 decode 速度只有约 40 tok/s。
- 官方 Qwen3.8 分支缺少 QSA/PLE graph input 复用，decode 无法持续复用
  CUDA Graph。
- 直接把 PLE 切到 GPU 后，IQ4_NL 的行宽是 160；旧 CUDA `GET_ROWS`
  只接受 256 对齐，调度器又会把数 GiB 权重复制回主机，性能反而极差。

## 5. 实施的优化

### 5.1 PLE 分头驻留四卡

在 Qwen3.8 模型加载器中增加 `LLAMA_QWEN4EXP_PLE_GPU_SPLIT`，把 16 个 PLE
头按连续行切分并复制到指定 GPU。图构建阶段分别在各卡执行 `GET_ROWS`，然后
拼接很小的 embedding 输出；不再搬运完整 PLE 权重。

### 5.2 IQ4_NL 行宽 160 CUDA 内核

增加 32-value IQ4_NL 解量化路径，并把 CUDA `GET_ROWS` 的要求从必须
`ne0 % 256 == 0` 扩展为支持 `ne0 % 32 == 0`。新增四个 backend 测试，覆盖：

- batch 1 与 batch 7；
- 普通 tensor 与 view tensor；
- `type=iq4_nl,n=160`。

四项测试全部通过。

### 5.3 QSA/PLE 图输入复用和 CUDA Graph

为 QSA 和 PLE graph input 实现严格的 shape/cache 校验与 `can_reuse()`。
正式日志中 decode graph 可以持续复用，单 token 的 launch 和调度开销显著下降。

### 5.4 显存、KV 与视觉布局

- KV 从 Q8_0 改为 Q4_0，为全 PLE 上卡和 262K 上下文预分配腾出显存。
- 主模型采用 `10,13,12,13` layer split，给承载 mmproj 的 GPU0 留空间。
- mmproj 驻留 CUDA0，图片最少 1024 token，真实 JPEG 和 OpenCode CLI 均通过。
- 服务使用 mmap，但不 mlock；已上卡权重不会在推理期间重新从磁盘读取。
- systemd 禁止服务 swap，并启用失败自动重启。

## 6. 固定测试方法

短测试：

- 唯一 48-token 中文提示；
- 强制生成 256 token；
- `ignore_eos=true`，排除模型提前停止造成的误差。

长测试：

- 唯一 16048-token 提示；
- 强制生成 128 token；
- 每次使用新 tag，避免把整段输入命中 prompt cache。

图片测试使用真实 JPEG，并检查模型是否能识别 1969-07-21《纽约时报》登月头版。

## 7. 优化前后性能

### 7.1 短请求：48-token 输入，生成 256 token

| 指标 | 优化前 | 优化后 | 变化 |
| --- | ---: | ---: | ---: |
| 预填速度 | 119.67 tok/s | 121.85–122.52 tok/s | 约 **+2.1%** |
| 生成速度 | 40.27 tok/s | 53.90–53.91 tok/s | 约 **+33.9%** |
| 模型总耗时 | 6.73 s | 5.12 s | 约 **-23.9%** |

### 7.2 长请求：16048-token 输入，生成 128 token

| 指标 | 优化前 | 优化后 | 变化 |
| --- | ---: | ---: | ---: |
| 预填速度 | 800.46 tok/s | 793.10 tok/s | **-0.9%** |
| 生成速度 | 31.56 tok/s | 39.05 tok/s | **+23.7%** |
| 模型总耗时 | 24.07 s | 23.49 s | **-2.4%** |

长请求总耗时改善较小，是因为 16K 预填占总时间约 20 秒，且预填本来就主要
依赖 GPU 矩阵计算；本次优化的最大收益集中在逐 token decode 和 RAM/I/O。

### 7.3 内存、显存和 I/O

| 指标 | 优化前 | 优化后 | 变化 |
| --- | ---: | ---: | ---: |
| 服务 RAM（完成工作负载后） | 约 45.43 GB | 约 3.96 GB | 约 **-91.3%** |
| 每卡显存 | 约 17.3 GiB | 约 23.0–23.95 GiB | 主权重主动迁入 GPU |
| 服务 swap | 0 | 0 | 保持为 0 |
| 固定短/长测试磁盘读取增量 | 未隔离 | 0 bytes | 推理不再读权重文件 |
| major fault 增量 | 未隔离 | 0 | 无磁盘缺页 |

刚启动且没有 prompt/checkpoint cache 时，正式服务 `MemoryCurrent` 约 0.8 GB；
执行请求后会按需增长到约 4 GB，这是 prompt cache、checkpoint 和普通运行时内存，
不是 26.82 GiB PLE 又回到了 RAM。

### 7.4 多模态与 OpenCode

多模态在优化前没有形成稳定可用基线，因此只列优化后结果：

| 场景 | 预填 | 生成 | 模型耗时 |
| --- | ---: | ---: | ---: |
| 1108-token 直接图片 API | 487.77 tok/s | 54.50 tok/s | 4.69 s |
| 8573-token OpenCode 图片冷请求 | 795.95 tok/s | 44.54 tok/s | 13.82 s |

OpenCode 请求包含约 8K agent/system prompt，CLI 总耗时约 18.22 秒。显式传入
`--title` 可避免 OpenCode 为新会话再次调用同一大模型生成标题。

## 8. 如何理解提升来源

- 短 decode 的约 34% 提升主要来自 QSA/PLE 图输入复用和 CUDA Graph。
- PLE 全上卡的主要收益是把约 40 GB 服务 RAM 压力降到约 4 GB，并消除主机
  gather/文件缺页风险；它也改善了较长上下文后的生成速度。
- Q4 KV 是在 96 GiB 总显存中同时容纳 262K 上下文、PLE 和 mmproj 的必要取舍。
- 预填没有明显加速，因为它原本已是 GPU compute-bound；最终 -0.9% 属正常波动/
  Q4 KV 与布局代价。
- 由于没有 NVLink/P2P，单请求 layer split 仍有 PCIe/NUMA 通信上限。这是后续
  单流速度继续提升时最难绕开的硬件瓶颈。

## 9. 最终状态

正式服务端点：

```text
http://127.0.0.1:30000/v1
model: qwen3.8-flash-next-q3
context: 262144
modalities: text, image
```

当前参数已经接近显存极限。典型稳定态 GPU1/GPU3 只余约 180–400 MiB，运行
模型时不应启动其他 CUDA 程序。若必须留余量，可把 PLE split 改为
`3,4,4,4`，让一个约 1.72 GiB 的 PLE 头回到 CPU，代价是重新引入部分主机访问。
