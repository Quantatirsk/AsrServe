# AsrServe 2.0 · Alpha

同一个 Cohere Transcribe 2.0 模型处理文件和准实时转写。Apple Silicon 使用本机 MLX + Metal，Linux 网关向指定的私有 vLLM 服务发送音频段。每个实例只启用一个后端；本地识别失败不会转发到云端。

当前为独立开发版，不是 1.x 的原位升级。开发端口 `18003`。不安装 R2T2、Rust、外部标点或对齐模型，不提供热词、词级时间戳或说话人识别。旧模块暂存于 `legacy/v1/`，不在运行时、镜像和测试发现路径中。完整方案见 [重构设计](docs/cohere-v2-plan.md)，以本页为当前接口说明。

## Apple Silicon

需要 uv、支持 MLX 的 macOS 和 Python 3.11–3.13，建议 3.13。首次需联网获取原版 2B 权重（约 4.29 GB），另预留本地量化缓存和临时空间。请在 **2.0 worktree 根目录**执行：

```bash
uv sync --locked --python 3.13
uv run --no-sync python -m scripts.prepare_models
uv run --no-sync python start.py
```

打开 [本地转写页](http://127.0.0.1:18003/realtime)，可以上传文件、使用麦克风、复制定稿、导出 TXT。模型准备可断点续传；第二次启动无需联网。不要把 1.x 的 `.env` 或权重复制过来。

## Linux 天数智芯 CoreX（`ivcore11` · 天垓 150 / 智铠 100 / 智铠 50）

本分支（`feat/cohere-v2-iluvatar`）基于 `refactor/cohere-v2` 基线适配天数智芯 `ivcore11` 通用 GPU（`BI-V150`、`MR-V100`、`MR-V50`）。网关容器保持纯 Python + FFmpeg 零异构依赖，内部推理容器基于 CoreX PyTorch 与可选 `ixformer` 算子直接运行原版 BF16 2B 权重（规避 `vllm-iluvatar` 锁定 `vLLM 0.31` 尚未收录 v2 模型的版本断代，并内置 `ivcore11` 架构防乱码校验）：

```bash
python3 -m scripts.prepare_models --download-only
./scripts/check_iluvatar_host.sh
docker compose config --quiet
docker compose up -d --build
docker compose logs -f cohere-iluvatar api
```

Compose 只发布 `127.0.0.1:18003`，推理容器 `cohere-iluvatar` 不暴露宿主端口，宿主机 CoreX 运行库采用 `create_host_path: false` 安全挂载。详见 [天数智芯 ivcore11 部署说明](docs/deployment-iluvatar.md) 与 [通用部署说明](docs/deployment.md)。

## 文件转写

```bash
curl -f http://127.0.0.1:18003/health
curl -f http://127.0.0.1:18003/v1/audio/transcriptions -F file=@speech.wav
curl -f http://127.0.0.1:18003/v1/audio/transcriptions \
  -F file=@speech.wav -F language=zh -F response_format=srt
```

`POST /v1/audio/transcriptions` 只接受 multipart 表单。`file` 必填（≤256 MiB，解码后 ≤1 小时）。默认返回 `{"text":"…"}`。可选字段：

- `language`：省略或 `auto` 自动识别，或者指定 `ar de el en es fr it ja ko nl pl pt vi zh` 之一。短音频建议显式指定。
- `response_format`：`json`、`verbose_json`、`text`、`srt`、`vtt`。`verbose_json` 返回秒数 `duration`、`segments[{id,start,end,text}]`，仅在显式指定语言时返回 `language`。时间轴取自实际音频切点，不代表逐词精度。字幕使用最长 10 秒的短段，普通文本最长 30 秒，分段不同可能导致识别文字不同。
- `model`：仅为 SDK 保留，唯一合法值 `cohere-transcribe-2.0`，可由 `GET /v1/models` 查询。
- `enable_speaker_diarization`：可选布尔值（默认 `false`）。启用后由独立 CPU Nemotron 服务先做说话人分离并按换人点切段转写，`verbose_json` 返回每段 `speaker` 及原始 `speaker_segments`（未配置 `DIARIZER_URL` / `DIARIZER_MODEL_DIR` 时返回 503）。

不支持 `audio_address`、`prompt`、`hotwords`、`temperature`、`word_timestamps`、`timestamp_granularities[]` 等历史字段。未知或重复字段返回 400；超限 413、满载 429、推理失败 502。没有 HTTP 心跳，代理须允许等待完整结果。

## 准实时

`WS /v1/stream`：先发 `{}` 或 `{"language":"zh","api_key":"…","enable_speaker_diarization":true}`，收到 `{"type":"ready","sample_rate":16000,"diarization":true}` 再发送 16 kHz、单声道、PCM16 小端二进制帧（建议每帧 100–200 ms）。最后发送文本 `end`，等待 `done` 再关闭。

- `partial`：同一 `id` 按递增的 `rev` 整句替换，不可拼接为定稿。
- `final`：按段顺序交付，清除同 `id` 草稿，时间单位秒。`done.text` 是完整正文；`error` 表示失败，不能把草稿冒充最终结果。
- `speaker`：当服务端启用了说话人分离（且握手未显式关闭）时，按 `id` 异步回填说话人标签（如 `{"type":"speaker","id":1,"speaker":"说话人1"}`）；所有未决标签会在 `done` 之前送达，分人服务异常时自动降级为 `null`、不中断实时转写。
- `WS /v1/realtime?intent=transcription`：OpenAI 转写子集，默认 24 kHz PCM16 Base64，`input_audio_buffer.append` 后由客户端 `commit` 或 `clear`。仅发送定稿 `delta`，拼接等于 `completed.transcript`。不支持自由提示和服务器自动提交。

模型本身不做流式解码。网关定期重识别当前短句，在停顿或最长窗口处收口；短句自动语言可能不稳定。不要把预览延迟当作最终文字延迟。

## 验证

```bash
uv run --no-sync python -m pytest -q
uv run --no-sync ruff check app scripts tests start.py
# 在实际服务启动后，以有人声的文件测试文件转写和 1× WebSocket 回放
uv run --no-sync python -m scripts.smoke speech.wav --language zh --realtime
```

真实 2B 解码、WebSocket 回放和 Linux 网关构建结果见 [Alpha 本机验收记录](docs/v2-alpha-verification.md)。单元测试使用可控后端或模拟 HTTP，不能替代真实模型的准确率、延迟、并发及显存验收。浏览器需要 localhost 或 HTTPS。1.x 仍通过原部署独立运行，回滚时切回原地址，不在请求内切换引擎。

## 来源

- [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) 与 [vLLM 布局](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-vllm)：Apache-2.0 权重，仓库不包含权重。
- [nvidia/Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization)：独立 CPU 说话人分离模型，通过 `python -m scripts.prepare_models --with-diarizer` 下载校验。
- [ninehills/cohere-asr-mlx](https://github.com/ninehills/cohere-asr-mlx)：MLX 推理及纯 NumPy 切段，MIT，Copyright (c) 2026 Tao Yang。见 [版本与改动](vendor/cohere_mlx/VENDORED_FROM.md) 和 [许可证](vendor/cohere_mlx/LICENSE)。
