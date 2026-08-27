# Qwen3.8 Flash Next 本机优化部署

## 正式启动

前台启动：

```bash
cd /home/siton02/disk_sdg/md0_backup_2026-04-28/crf/qwensb
./run-qwen38-flash-next-q3.sh
```

当前 systemd 服务：

```bash
systemctl status qwen38-llama-server.service
curl http://127.0.0.1:30000/health
```

接口地址为 `http://127.0.0.1:30000/v1`，模型名为
`qwen3.8-flash-next-q3`。服务端上下文长度为 262144。

## 当前显存策略

- 主模型：UD-Q3_K_XL，三个 GGUF 分片共约 83.81 GiB。
- 26.82 GiB 的 PLE/N-gram embedding 按 4/4/4/4 个头切到四张 RTX 3090；每卡约 6.87 GiB。
- 其余层按 `10,13,12,13` 分配，视觉投影模型放在 CUDA0。
- KV cache 使用 Q4_0，并在启动时为 262144 上下文预分配。
- 图片最少使用 1024 个视觉 token；输入支持 text/image。
- 服务 cgroup 设置 `MemorySwapMax=0`，推理期间不会使用 swap。

该策略依赖 `llama.cpp-qwen38` 中的本地适配：PLE 分头上卡、IQ4_NL 的
160 元素行 CUDA `GET_ROWS` 内核，以及 Qwen3.8 图输入复用/CUDA Graph。

可临时覆盖的参数：

```bash
LLAMA_QWEN4EXP_PLE_GPU_SPLIT=4,4,4,4 \
QWEN38_TENSOR_SPLIT=10,13,12,13 \
QWEN38_MMPROJ_DEVICE=CUDA0 \
./run-qwen38-flash-next-q3.sh
```

## 2026-08-27 固定基准

| 场景 | 预填 | 生成 | 总耗时 |
| --- | ---: | ---: | ---: |
| 48-token 提示，生成 256 token | 121.9–122.5 tok/s | 53.9 tok/s | 5.12 s |
| 16048-token 提示，生成 128 token | 793.1 tok/s | 39.05 tok/s | 23.49 s（HTTP 23.95 s） |
| 1108-token 图片请求，生成 133 token | 487.8 tok/s | 54.5 tok/s | 4.69 s |

上述文本短/长基准期间，服务 cgroup 的磁盘读取、major fault、swap-in 和
swap-out 增量均为 0。四卡文本峰值显存约为
23.51/23.95/23.00/23.91 GiB。

重复基准命令：

```bash
./benchmark-qwen38-server.sh short
./benchmark-qwen38-server.sh long
```

## OpenCode

OpenCode 已配置为 `llamacpp-local/qwen3.8-flash-next-q3`，上下文 262144，
最大输出 32768，并声明 text/image 输入。CLI 图片测试示例：

```bash
opencode run \
  --model llamacpp-local/qwen3.8-flash-next-q3 \
  --title qwen38-image \
  '请用一句中文描述图片。' \
  --file /absolute/path/to/image.jpg
```

`opencode run` 新建会话时建议显式给 `--title`。否则 OpenCode 会先调用同一
模型自动生成会话标题，造成一次额外推理；这不影响交互会话中的模型生成速度。
