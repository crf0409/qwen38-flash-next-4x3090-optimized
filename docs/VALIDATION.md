# 整理包验收结果

验收日期：2026-08-27。

| 检查 | 结果 |
| --- | --- |
| 所有 Bash 脚本 `bash -n` | 通过 |
| JSON/JSONC `jq empty` | 通过 |
| systemd 单元 `systemd-analyze verify` | 通过 |
| llama.cpp 补丁反向 `git apply --check` | 通过 |
| SGLang 补丁反向 `git apply --check` | 通过 |
| 6 个 llama.cpp 源码快照逐字比对 | 通过 |
| 14 个 SGLang 源码快照逐字比对 | 通过 |
| 凭据扫描 | 无非空 API key、Bearer token 或签名 URL |
| 汇总目录 `benchmark.sh short` | HTTP 200 |
| 汇总目录真实 JPEG 测试 | HTTP 200，正确识别登月报纸头版 |
| 当前服务 health | `{"status":"ok"}` |

修正后的多模态测试上限为 256 token，实测完整返回中文图片描述，生成速度约
51.75 tok/s。CUDA IQ4_NL 的四个 `n=160` backend 用例在整理前已全部通过。

根目录最终会生成 `MANIFEST.sha256`，用于验证普通文件内容；`external/` 中的
符号链接和其指向的大文件不纳入复制或哈希。
