# 项目与架构汇总

## 目标

在 4 张 RTX 3090 24 GiB、无 NVLink/P2P 的服务器上部署 Qwen3.8 Flash Next，
保持官方 262144 上下文、多模态输入和 OpenAI 兼容接口，同时尽量让权重驻留显存，
降低 PLE/N-gram embedding 带来的 RAM 与主机 I/O 延迟。

## 机器结构

- 4 × NVIDIA RTX 3090 24 GiB，CUDA compute capability 8.6。
- 40 个逻辑 CPU，2 个 NUMA 节点，125 GiB RAM。
- GPU0/1 位于 NUMA0，GPU2/3 位于 NUMA1。
- 四卡之间没有可用 CUDA P2P，跨卡激活需要经过 PCIe/主机路径。

这意味着单请求的 layer split 不会让四卡始终同时满功率。优化重点是消除巨型
PLE 权重的逐 token 主机读取，并用 CUDA Graph 降低小算子和调度开销。

## 最终运行架构

```text
OpenCode / OpenAI-compatible client
                │
                ▼
       llama-server :30000
                │
      ┌─────────┴─────────┐
      │                   │
  BF16 mmproj          Qwen3.8 model
    CUDA0       layer split 10/13/12/13
                          │
               PLE heads 4/4/4/4
                 GPU0/GPU1/GPU2/GPU3
```

主要参数：

| 参数 | 值 |
| --- | --- |
| 模型 | UD-Q3_K_XL，3 个 GGUF 分片 |
| 上下文 | 262144 |
| 并发槽 | 1 |
| batch / ubatch | 2048 / 512 |
| KV cache | Q4_0 / Q4_0 |
| layer split | 10,13,12,13 |
| PLE split | 4,4,4,4 |
| mmproj | BF16，CUDA0 |
| 图片最小 token | 1024 |
| prompt cache | 8192 MiB 上限 |
| swap | 服务 cgroup 禁用 |

## 本地源码适配

### llama.cpp

1. 在 Qwen3.8 模型加载阶段解析 `LLAMA_QWEN4EXP_PLE_GPU_SPLIT`。
2. 把 `per_layer_token_embd.weight` 按 PLE 头切成最多四个 GPU buffer；不足
   16 个头时保留 CPU 尾部。
3. 图构建时分别执行各卡 `GET_ROWS`，再拼接结果。
4. 为 QSA 与 PLE graph input 实现严格的 `can_reuse()`，使 CUDA Graph 能够
   在 decode 轮次复用。
5. 增加 IQ4_NL 行宽 160 的 CUDA 解量化/`GET_ROWS` 路径；原实现只接受
   256 对齐，导致调度器把数 GiB PLE 权重复制回主机。
6. 加入 `n=160`、batch 1/7、view/non-view 的 CUDA backend 回归测试。

### SGLang

SGLang 目录保存了早期 FP8、PLE CPU offload、pageable host、串行加载、QSA、
MoE 与测试适配。这套代码是完整实验记录，不是当前默认生产路径；最终选择
llama.cpp GGUF 是因为 125B FP8 主体与增强/PLE 模块在 4×24 GiB 上需要大量
CPU offload，启动和运行容易受 RAM 容量与主机交换限制。

## 接口

- Base URL：`http://127.0.0.1:30000/v1`
- Model：`qwen3.8-flash-next-q3`
- Health：`http://127.0.0.1:30000/health`
- Metrics：`http://127.0.0.1:30000/metrics`
- 输入模态：text、image
- 输出模态：text
