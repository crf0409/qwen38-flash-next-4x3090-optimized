# 权重和外部依赖清单

## 最终服务需要的外部文件

这些大文件保留在部署包上级工作区，没有重复复制。

### UD-Q3_K_XL 主模型

```text
Qwen3.8-Flash-Next-GGUF-UD-Q3_K_XL/UD-Q3_K_XL/
├── Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00003.gguf       10,946,624 bytes
├── Qwen3.8-Flash-Next-UD-Q3_K_XL-00002-of-00003.gguf   49,983,253,824 bytes
└── Qwen3.8-Flash-Next-UD-Q3_K_XL-00003-of-00003.gguf   39,992,153,376 bytes
```

总计 89,986,353,824 bytes，约 83.81 GiB。三个分片的校验结果保存在
`logs/final/qwen38-gguf-sha256.log`。

### 多模态投影

```text
Qwen3.8-Flash-Next-GGUF-UD-Q4_K_XL/mmproj-BF16.gguf
907,542,944 bytes（约 865.5 MiB）
```

### llama.cpp 构建产物

```text
llama.cpp-qwen38/build-qwen38/bin/llama-server
llama.cpp-qwen38/build-qwen38/bin/test-backend-ops
```

## 历史 Q4 权重

UD-Q4_K_XL 的四个分片仍在上级目录，总计 111,334,654,784 bytes，约
103.69 GiB。它们只用于历史实验，不是当前 Q3 正式服务的必要文件。

## 运行工具

- Bash
- jq
- curl
- systemd/systemd-run
- NVIDIA driver 与 CUDA 12.x runtime
- CMake/Ninja（重新构建时）
- OpenCode 1.18.23（OpenCode 集成时）
