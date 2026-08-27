# OpenCode 配置与测试

当前用户配置位于 `~/.config/opencode/opencode.jsonc`。本目录中的
`config/opencode-provider.jsonc` 是不含密钥的可移植配置副本。

配置要点：

- Provider：`llamacpp-local`
- Model：`qwen3.8-flash-next-q3`
- Base URL：`http://127.0.0.1:30000/v1`
- Context：262144
- Maximum output：32768
- Input modalities：text、image

文本调用：

```bash
opencode run \
  --model llamacpp-local/qwen3.8-flash-next-q3 \
  --title qwen38-test \
  '分析当前项目。'
```

图片调用：

```bash
opencode run \
  --model llamacpp-local/qwen3.8-flash-next-q3 \
  --title qwen38-image \
  '请用一句中文描述图片。' \
  --file /absolute/path/to/image.jpg
```

显式设置 `--title` 可以避免新会话自动调用同一大模型生成标题。实测不设置标题
时产生两次多模态请求，总耗时约 29.6 秒；设置标题后只有一次主请求。首次冷前缀
仍需处理 OpenCode 大约 8K 的 agent/system prompt，后续相同前缀可利用服务缓存。
