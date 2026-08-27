# 源码构建与补丁复现

## llama.cpp 最终生产补丁

基线仓库：

```text
directory: llama.cpp-qwen38
branch: qwen4exp-pr
commit: 6c5afc86ae84448ae4d744e357017e2c490ad9c3
```

在干净的相同 commit 上应用：

```bash
git apply --check patches/llama.cpp-qwen38-optimization.patch
git apply patches/llama.cpp-qwen38-optimization.patch
```

构建参数：

```bash
cmake -S ../llama.cpp-qwen38 \
  -B ../llama.cpp-qwen38/build-qwen38 \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DGGML_CUDA_GRAPHS=ON \
  -DGGML_NATIVE=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DLLAMA_CURL=OFF

cmake --build ../llama.cpp-qwen38/build-qwen38 \
  --target llama-server test-backend-ops -j 4
```

CUDA 回归：

```bash
./tests/test-custom-cuda.sh
```

预期四个 IQ4_NL `GET_ROWS(type=iq4_nl,n=160)` 用例全部通过，覆盖 batch 1/7
和 view/non-view。

## SGLang 实验补丁

基线仓库：

```text
directory: sglang-qwen38flashnext-local
commit: 73a255206f916366c8d26d4022f82ddfb0ab558d
```

补丁：

```bash
git apply --check patches/sglang-qwen38flashnext-local-experiments.patch
git apply patches/sglang-qwen38flashnext-local-experiments.patch
```

这份补丁包含 PLE offload、pageable host、串行权重加载、QSA、MoE 和配套测试，
用于复现实验，不是当前默认服务所需。

## 源码快照

若不方便应用 git patch，`source-snapshots/` 保留了两个仓库全部修改文件的完整
内容和原目录层级：llama.cpp 6 个文件，SGLang 14 个文件。

## 离线构建提示

当前构建关闭 `LLAMA_CURL`。llama.cpp UI 资源在离线环境缺失时会显示 warning，
但不影响 `llama-server` 的 OpenAI API、模型推理、多模态或 CUDA 测试。
