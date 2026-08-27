# 修改源码快照

这里按上游仓库的相对路径保存所有本地修改文件：

- `llama.cpp-qwen38/`：6 个文件，当前生产方案。
- `sglang-qwen38flashnext-local/`：14 个文件，历史 FP8/offload 实验。

快照便于直接阅读；迁移到同一基线 commit 时，优先使用 `../patches/` 中的
git patch，以保留上下文并检查冲突。
