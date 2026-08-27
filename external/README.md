# 外部大文件与仓库链接

本机工作副本通过相对符号链接集中展示现有资源，不复制数据。`.gitignore` 会排除
这些链接，因此公开 GitHub 仓库只保留本说明，不会上传权重或产生失效链接：

- `llama.cpp-qwen38`：最终后端、构建目录和本地源码改动。
- `sglang-qwen38flashnext-local`：历史 FP8/offload 实验仓库。
- `model-UD-Q3_K_XL`：当前正式主模型权重。
- `model-UD-Q4_K_XL-and-mmproj`：历史 Q4 权重和当前 BF16 mmproj。

移动整个部署包到其他位置后，这些相对链接可能失效；可以删除并重新创建链接，
或通过 `QWEN38_WORKSPACE_ROOT`、`QWEN38_MODEL`、`QWEN38_MMPROJ` 指定资源路径。
