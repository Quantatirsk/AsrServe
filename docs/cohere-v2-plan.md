# AsrServe 2.0：Cohere 单模型、Mac 与服务器双后端重构方案

2026-12-24 · 设计基线，2.0 Alpha 实施中。当前可用接口与部署命令见 [README](../README.md)。基线 `943694e`（1.0.5）。本方案取代一期调研中的 R2T2/Cohere 双引擎路线；旧版仅作为对照和部署级回滚，不进入 2.0 进程。

## 1. 产品边界

**一个服务只运行一份 Cohere Transcribe 2.0。** 离线和实时共用它；用户不选模型、不选后端、不选对齐方式。Apple Silicon 在本机推理，Linux NVIDIA 通过内网 vLLM 推理。没有“本地失败就上传服务器”的自动降级。

| 决策 | 2.0 首发 | 明确代价 |
| --- | --- | --- |
| Mac 本地版 | 原生 MLX + Metal，2B Q8-Q6；LaunchAgent + 本地网页，支持文件、麦克风、复制/导出 | 非 Intel Mac；不是现成的 Swift 原生 GUI。签名 `.app` 可后置 |
| Linux 服务版 | 一份轻量 API 镜像 + 一份固定版本的 Cohere vLLM GPU 容器 | 不再维护单容器内私有 R2T2 服务，不发布旧 Linux CPU 镜像；昇腾分支独立冻结 |
| 识别 | 模型原生标点，`verbatim`，自动语言或显式 `language` | 无词表、自由上下文、热词；不再把预留但无效的参数列为能力 |
| 时间 | 两端统一输出**音频段**起止时间。字幕用相同时间轴，不承诺逐字、逐词卡点 | 删除强制对齐、均分估算和对齐方法参数。vLLM 原生词时标不作为公共契约 |
| 多人会议 | 建议保留为**独立安装的离线会议能力**，与基础转写解耦；不作为默认依赖 | 基础版、实时版不再默认分人。若首发必须有分人，将下文 M5 提前到发布前，不把 `speaker` 填成猜测值 |
| 实时 | 同一模型周期重识别当前短句，草稿可改，定稿只增不改 | 不宣称模型原生流式；旧客户端看不到可回改草稿，首个稳定增量可能更迟 |

**不做**：R2T2 兼容开关、请求级路由、多模型并驻、另一个 Nano 专职流式、MLX 重写时间戳头、字幕按字数摊时间、把一整套旧参数搬到环境变量。Nano 仅作为低内存 Mac 的独立构建/安装候选，实测后再决定是否发布。

## 2. 已验证什么

### 上游代码核查

固定 [ninehills/cohere-asr-mlx `0fabd5f`](https://github.com/ninehills/cohere-asr-mlx/tree/0fabd5f9246a0a0a834774249a06990d0c6c61d3)，包版本 0.2.0，MIT。它是 Python 引擎和 CLI，而不是桌面 App 或网络服务。

- [engine.py](https://github.com/ninehills/cohere-asr-mlx/blob/0fabd5f9246a0a0a834774249a06990d0c6c61d3/src/cohere_asr_opt/engine.py)：真实内存入口 `transcribe_one(waveform, language=None, transcript_mode='verbatim')`，不是 README 示例中的 `transcribe_waveform`。`transcribe_file` 返回 `(result, duration_s)`。默认 preset 为 **Nano**。指定本地权重目录时应显式传 `quant_mode='q8-q6'`，否则默认 BF16；同时给 `preset` 会优先走 preset 解析。
- `TranscribeResult` 只有合并正文、token、统计与切段数，**无逐段正文、采样位置、CTC 时间戳或流式状态**。内部批解码在合并前有 `ordered_token_ids`，可小改暴露按段结果，不需要重写 Metal。`max_new_tokens=256`，达上限但无 EOS 必须识别为截断，不可默默交稿。
- [segmenter.py](https://github.com/ninehills/cohere-asr-mlx/blob/0fabd5f9246a0a0a834774249a06990d0c6c61d3/src/cohere_asr_opt/segmenter.py)：纯 NumPy 的 `find_segment_boundaries()` 返回采样区间；默认不超过 30 秒直接整段，长音频以 22 秒为目标、6 秒为软下限，缺少停顿时会选局部能量低点。它是离线全局切段器，**不是流式 VAD**，不能保证永远不切词。包的 `__init__.py` 会导入 MLX，Linux 不能直接从该包导入切段函数。
- [模型实现](https://github.com/ninehills/cohere-asr-mlx/blob/0fabd5f9246a0a0a834774249a06990d0c6c61d3/src/cohere_asr_opt/mlx_model.py)：单引擎有共享编译/缓存状态；长音频逐段编码后批量解码，2B 上游上限 8 段，Nano 12 段，不等于可以让任意数量 HTTP 线程同时操作同一个实例。量化缓存对普通本地目录以目录名为键，需防同名不同权重碰撞。
- [官方模型卡](https://huggingface.co/CohereLabs/cohere-transcribe-2.0#strengths-and-limitations)：没有原生流式、自由提示或分人。短于 4 秒自动语言较不稳。vLLM 的原生时标为 80 ms CTC 网格，MLX 未实现。上次静态样例中有中日文时标缺字，不能把 `words` 作为正文来源。[Transformers #51946](https://github.com/huggingface/transformers/pull/51946) 的修复不等于其他后端已修复。

### 本机验证与证据限制

M5 Pro、64 GiB、macOS 27.3.1；临时环境 Python 3.13.11、MLX 0.33.0、NumPy 2.5.5，Metal 设备 `gpu:0`。使用官方 Nano 的处理器、词表及 3 份经 SHA-256 核对的 FLEURS WAV（中文 25.02、10.00 秒，英文 10.02 秒）。

1. 实测 3 份音频的 MLX Mel 特征为 `(1,2502,128)`、`(1,1000,128)`、`(1,1002,128)`，均为有限值。另测 100 ms 至 30 s 的 11 个前缀长度，特征提取通过；不等于短句可准确识别。
2. 三段顺序拼接重复 3 次共 135.12 秒，上游切成 6 段，拼回与输入逐采样点相同。30 秒与 30 秒多一个采样点分别走 1 段和 2 段。本测试不证明每个词都没有被切开。
3. 直接调用上游提示 token 构造，`None` 正常映射到 `unklang`，`'zh'` 正常，字面量 `'auto'` 报 `Unknown prompt token '<|auto|>'`。公共层统一将省略/auto 转成内部 `None`。
4. 权重下载超时，**没有完成本机端到端解码、实时延迟或 GPU 服务器实测**。[上游报告](https://github.com/ninehills/cohere-asr-mlx/blob/0fabd5f9246a0a0a834774249a06990d0c6c61d3/REPORT.md) 的 M5 2B Q8-Q6 单句 91.16 RTFx、约 2.23 GB、中文 CER 5.95% 来自其 240 句中英评测，不是本机成绩、进程峰值或实时 SLA。上游 `mlx>=0.30` 也不是所有 macOS 版本均能安装同一 wheel 的保证；需独立测试最低支持系统。

## 3. 融合方式：共享业务代码，只分推理实现

```text
Mac 本地页面 / 浏览器 / SDK
              │ 文件上传、原生 WS、OpenAI 转写 WS
              ▼
   公共 API：鉴权、限额、会话、取消、错误
              │
      单声道 16 kHz float32，整数采样位置
              ├─ 文件 → 一次切段 → 有界离线队列 ─┐
              └─ 实时 → 端点检测 → 草稿 / 定稿 ─┤
                                             ▼
                                  每实例一个调度器 / Backend
                         ┌───────────────────┴────────────────┐
                  Mac: MLX 常驻 worker                Linux: 异步 HTTP 客户端
                  官方原版 → 本地 Q8-Q6               → 内网 vLLM 专用版本
                         └───────────────────┬────────────────┘
                                   按 segment_id 组装
                           JSON / 文本 / 段级字幕 / WS 事件
```

**建议按 MIT 许可引入最小源码快照，而不是每次 `subprocess` 调 CLI，也不是直接合并两个仓库历史。** 原因是要改批量入口、部署缓存和平台导入。保留 `LICENSE`、原作者版权、`VENDORED_FROM.md`（完整 commit、文件清单、差异及更新办法），不带 SRE 实验、权重、上游锁文件和 CLI 下载逻辑。给上游回提批量入口，稳定后可恢复为固定版本依赖。Cohere 权重单独按 Apache-2.0 处理。

```text
app/
  api/             files.py, stream.py, openai_realtime.py, health.py
  core/            audio.py, segments.py, transcript.py, scheduler.py
  backends/        protocol.py, mlx.py, vllm_http.py
  realtime/        endpoint.py, session.py, events.py
  static/          本地文件 + 录音页面
vendor/            cohere_mlx/（Mac 专用），切段模块单独保留 MIT 来源
scripts/           prepare_models.py, macos-service.py, benchmark/
deploy/            API Dockerfile、双服务 Compose、健康检查
```

### 唯一内部推理契约

```python
# 概念接口。start/end 为统一 16 kHz 时间轴的半开区间；不传文件名给模型。
Clip(id, start_sample, end_sample, pcm, language=None)
Hypothesis(id, text, finish_reason)  # eos / length / unknown / error
async def decode_batch(clips: list[Clip]) -> list[Hypothesis]: ...
```

- 外层负责切段、时钟、顺序和资源归属，后端只识别片段。输入输出 ID 一一对应，空文本保留占位；不能按完成先后拼接。只在响应序列化时把采样点换成秒。`finish_reason` 不可观测时标记 `unknown`，不能假装拿到 EOS。
- Mac：单进程、单常驻推理工作线程，初始化和执行在同一线程。先以 `transcribe_one` 串行跑通，随后抽出 `transcribe_batch` 复用上游编码与 `batch_greedy_decode`，相同语言和模式才组批。长文件按小批让出执行权；达到生成上限无 EOS 的文件段优先找低能量点二分再试，限定次数，仍失败则明确报错。禁止二次切段。
- Linux：轻量 API 不安装 torch、MLX、vLLM；只用连接池将每段封装成 16 kHz PCM16 WAV，multipart 请求私有 `/v1/audio/transcriptions`，固定 `model=cohere`，默认取 JSON 文本。显式语言才发送语言字段；实测省略语言时的行为。由 vLLM 负责连续批处理，应用用信号量限制在途段数，预留实时名额，不在 API 进程再启动模型。
- 音频解码：Mac 标准 PCM WAV 直读，其他格式优先系统 `afconvert`；服务端 FFmpeg。不能承诺两个平台支持完全相同的容器；回归 m4a/mp3/mp4、立体声、24 位、可变码率，不能解码就返回明确错误。文件用临时文件或只读映射，限制上传及解码后时长；不为每个片段建磁盘文件。保留取消后清理、限流和健康探测。
- 离线切分：复用纯 NumPy DP，按采样点验证连续、无重叠、末段完整且每段 ≤480000 点；保留弱语音，不因静音判定删整段。纯文本用目标 22 秒、最长 30 秒。字幕用单独的短段策略（建议目标 5–7 秒、最长 10 秒，注意上游短于上限直接返回一段），**先切再识别**，因此不同输出模式的断句、文字可能略有不同。若必须同一请求正文与字幕严格一致，从同一短段清单派生。禁止将一个 22 秒段按字数伪造逐句时间。

## 4. 准实时：预览可以改，定稿不回写

**不把语音端点检测等同于原生流式。** 仅等停顿会让长句没有反馈；每次重跑整场会让成本持续上升。采用“当前句周期重识别 + 端点收口”，两端共用同一个状态机。以下数字为起测值，不开放为用户参数。

1. WebSocket 16 kHz PCM16；OpenAI 入口的 24 kHz 按连接连续重采样，提交时冲刷滤波器。20 ms 能量帧、动态底噪、滞回和约 200 ms 前滚，短停顿不切句。噪声场景误触发过多再评估轻量 VAD，不让 Nemotron 成为基础转写前置条件。
2. 约 0.8–1.2 秒有效语音后首次识别，之后约每 600–900 ms 重跑**当前未定稿句**。每句至多一个在途预览和一个待处理的最新快照；旧快照可覆盖，原始音频不可丢。短音频自动语言可能漂移，预览只展示，不锁定猜测语言。
3. 停顿约 500–700 ms 或手动结束，冻结采样边界，按完整片段重新识别一次并发 `final`；后续音频立刻进入下一段。连续讲话到约 10–12 秒，在最近低能量点结束一段，最长约 15 秒必须前进。切点两侧精确分配采样点；草稿允许被替换，不做相似字符串强行去重。对无停顿、弱语音、重复短语、专有名词切断单独验收。
4. 事件带 `turn_id/segment_id/revision`，草稿是**整条替换**，定稿是唯一的追加单元。断线、`clear` 和新轮次推进 generation，迟到的任务即使底层不能抢占也不得发回。按段序提交、每段最多一次；`end/commit` 必须排空尾段再完成。纯静音不生成虚构正文。
5. 调度：实时定稿优先，其次当前预览，离线有保底配额；过载先降预览频率、缩小离线批次，再拒绝新流。硬上限控制排队音频与会话数量。10 秒语句每 0.8 秒从头重识别加末次定稿，粗算总处理量约 7 倍音频时长；**不能按离线 RTFx 直接推并发**。记录每流重解码倍数和排队耗时。

原生 WebSocket 示例（同一 `id` 的草稿覆盖，不能累加）：

```jsonl
{"type":"partial","id":7,"rev":1,"text":"今天我们"}
{"type":"partial","id":7,"rev":2,"text":"今天我们讨论部署"}
{"type":"final","id":7,"start":1.2,"end":4.6,"text":"今天我们讨论部署。"}
{"type":"done","text":"今天我们讨论部署。"}
```

`app/static/realtime.html` 目前直接追加 `delta`，必须改为“已提交正文 + 当前草稿”，预览浅色，复制/导出只取定稿。`/v1/realtime` 只把 `final` 映射到不可撤回 `delta`，其拼接严格等于 `completed.transcript`；`clear` 由客户端丢弃当前轮已展示文字。OpenAI 客户端若要求亚秒稳定增量，此方案**不等价**；不把草稿冒充稳定结果，不额外维护一套推理状态。

## 5. 精简后的 API

产品版本升为 2.0。对 OpenAI 工具保留标准 `/v1` 路径，不表示和 1.x 自定义字段全兼容；原生流因消息语义变化使用新路径。旧 API 留在独立旧部署，迁移时按实例改地址，2.0 不做静默兼容层。

| 接口 | 约定 |
| --- | --- |
| `POST /v1/audio/transcriptions` | 仅 `file` 必填，`language` 可选，`response_format` 可选（默认 `json`，支持 `text/verbose_json/srt/vtt`）。仅为 SDK 接受固定 `model=cohere-transcribe-2.0`，省略等效，不允许靠参数切引擎 |
| `WS /v2/stream` | 原生 `partial/final/done/error`，可选语言；PCM16 二进制，`end` 收口。不复用旧 `/v1/stream` 的只追加语义 |
| `WS /v1/realtime?intent=transcription` | 保留最小 OpenAI 转写子集：append、commit、clear、多轮、定稿 delta/completed；不支持自由提示。若不需要 SDK 可后置此适配，不复制状态机 |
| `GET /v1/models`、`GET /health`、`GET /realtime` | 固定部署信息、就绪/队列状态、跨平台本地网页。删除 `/v1/config` 的 R2T2 私有能力协商 |

删除 `audio_address`（下载交给调用方）、`prompt`、`hotwords`、`keywords`、`temperature`、`timestamp_granularities[]`、`word_timestamps`、`enable_speaker_diarization`、多语言列表、对齐方法字段/头。对曾经生效但废弃的参数和未知字段给出带迁移提示的 400，不能依赖 FastAPI 表单默认忽略；WS 同样明确拒绝。最小请求 `curl -F file=@meeting.wav http://127.0.0.1:18003/v1/audio/transcriptions`。自动语言没有标签时不猜成英语，`verbose_json` 只给正文、时长、段列表及真实已知信息。长任务不在响应前发送不可撤回的成功头；服务端/代理超时需覆盖限额内最长任务，进度另议。

### 会议能力如何保留

`app/utils/speaker_diarizer.py` 依赖 Torch、Transformers、librosa，原长音频流程即使关掉分人也运行 Nemotron。2.0 将其从主链路、模型预下载、启动检查完全移除。若会议客户需要，单独提供离线 `POST /v1/meetings`（只传文件和可选语言），由独立进程或容器运行 Nemotron：先获得活动区间，再以换人点和停顿构造连续识别段，每段归属一个主说话人；重叠/不确定处标为未知，原始活动单列。避免频繁切成极短段。此方案不同于 1.x 字级归属，先测换人点准确率、串人率、短插话召回和 CER；不达标就不宣称等效。Mac 基础包不捆绑此模型，不自动把会议上传远端。

## 6. 部署与删除清单

- **Mac**：`uv` 平台依赖只装 Web 服务、NumPy、MLX、需要的流式重采样库。固定[原版 2B](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/tree/e7a14c47621a0b2f905fe22e42f601ac0e218201)，四文件 `config.json/processor_config.json/tokenizer.json/model.safetensors`，准备阶段校验并量化。缓存键带权重 revision/哈希、量化模式、格式版本，进程锁 + 原子写；热启动只访问已验证本地目录，离线缺件直接失败。首装同时预留原权重约 4.29 GB、量化副本及临时空间。默认只监听 loopback，校验浏览器 Origin，凭据不入 URL 日志。`scripts/macos-service.py` 使用新 Label、目录、端口，不再检测 Rust 动态库、复制旧 `.env` 或要求 FFmpeg。不要直接覆盖正在运行的 1.x LaunchAgent。
- **Linux**：API 与模型容器独立，只有 API 暴露端口；选择[官方 vLLM 专用镜像](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-vllm) `vllm/vllm-openai:cohere-asr-v2`（调研 digest `sha256:e9017cae8e0c7ef40f68fe4dd811b355a327fb88bf5d0449b9e6d5f4b3480901`），权重 `CohereLabs/cohere-transcribe-2.0-vllm@faabecdb2427a8a7d2ea1715927cb8cf8caf4f25`。固定 revision、核对目标架构，按官方 V2 runner 启动，独立缓存、鉴权与健康检查；按目标 GPU 调优，不抄 H100 的 1024 序列。API readiness 要做一次真实短音频探测，日常探活不占推理队列。原版与 `-vllm` 布局不可混装。
- **删除而非闲置**：`vendor/qwenasr/`、`scripts/build-rust.sh`、`app/services/realtime/{engine,rust_engine,server,client}.py` 的 R2T2 私有推理协议、`app/services/asr/{r2t2_engine,rust_backend,forced_aligner,qwen3_alignment,uniform_alignment,punctuation}.py`；合并单模型 `manager/model_plan/model_selection/runtime/router`；重写 `long_audio.py` 与 `app/utils/audio.py`，清掉顶层 torch/torchaudio/librosa 引入。旧分人代码仅在选做会议模块中使用。
- **同步清理**：`deploy/entrypoint.py` 双进程监督、CPU Docker/Compose、旧环境变量、`uv.lock`、模型下载/完整性列表、启动日志、benchmark 固定 `MODEL_ID`、浏览器页脚、GitHub Actions 旧镜像矩阵和文档。仅在核实无复用代码后移除对应许可文件，新增 MIT 归属与权重说明。保留 API 鉴权、上传限制、断连取消、临时文件回收、背压、重采样和协议测试中的有效约束。

## 7. 独立 worktree 执行顺序

本分支已创建独立 worktree；以下为首次创建记录，不要重复执行。调研文档若尚未提交，新 worktree 不会自动带过去。不要复制 `.env`、虚拟环境、旧模型目录或线上服务配置。

```bash
# 在 AsrServe 主目录执行；固定基线，确保该目录与分支未被占用
 git worktree add -b refactor/cohere-v2 ../AsrServe-cohere-v2 943694e
 cp docs/cohere-v2-plan.md docs/cohere-transcribe-2-feasibility.md ../AsrServe-cohere-v2/docs/
 cd ../AsrServe-cohere-v2
 git status --short --branch
```

开发隔离：试验 API 端口 `18003`，Compose 项目 `asrserve-v2-dev`，LaunchAgent `com.asrserve.cohere.dev`，运行目录 `~/Library/Application Support/AsrServe-v2-dev/`；CI 试验镜像不得覆盖 `gpu/cpu/latest`。先在工作树前台启动，确认隔离后再测试登录服务。不要把 worktree 误当作端口或 launchd 隔离机制。

| 阶段 | 可独立评审的交付 | 通过条件 | 估算人日 |
| --- | --- | --- | ---: |
| M0 | 固定 1.x 对照数据与新契约；Mac 2B 和 vLLM 各跑一条完整解码、语言/标点、短前缀回放 | 先证明两后端能出完整中英文、单句重解码跟得上目标节奏，再投入重写 | 1–2 |
| M1 | 轻量音频管线、共同切段与结果类型、MLX 最小快照及批量入口、本地文件 API | Mac 断网启动；长音频不缺段、不重复，达到 token 上限可观测 | 2–3 |
| M2 | vLLM HTTP 适配、Compose、调度器及格式输出 | 同一套契约测试在两个后端通过，Linux API 镜像无 MLX/torch，断连释放资源 | 2–3 |
| M3 | 端点状态机、原生 WS 草稿/定稿、网页、OpenAI 薄适配 | 长句、末尾、clear、乱序、过载均不重稿；浏览器与 SDK 回放通过 | 3–5 |
| M4 | 删除旧依赖和代码、Mac 安装升级、CI、迁移说明、压测 | 全新安装、断网复启、故障回滚通过；发布独立 2.0 镜像 | 2–3 |
| M5 可选 | 独立离线会议模块 | 对照人工标注，分人与识别均单独验收 | 另估 3–5 |

主线约 **10–16 人日**，假设设备和标注样本可用；不含 Swift 客户端、签名公证、其他平台移植。建议每阶段做小提交，先留 1.x 基线再清旧测试，不将旧模型作为 2.0 回退依赖。

## 8. 发布门槛（建议值，非已测承诺）

- **识别**：至少 5 小时授权录音；普通话近讲/远场、技术会议中英混说、数字专名、方言、静音、重叠、1 小时长音频。两端都对比 1.x **无提示**基线；另列旧热词依赖场景的损失，不混入平均数。关键中文 CER 劣化 ≤0.3 个百分点，分列英文 WER、混说 MER、专名召回与标点 F1。无需两端逐字完全相同。
- **实时**：按真实 1× 音频回放。单流预热后，从语音起点到首个非空草稿 P95 ≤1.8 秒、从真实句尾到定稿 P95 ≤1.2 秒；另报首个不可回改增量延迟、每分钟改写量、重解码倍数。相同录音的流式终稿 CER 相对本后端离线结果的劣化 ≤1 个百分点。未达标先调整刷新、切句和微批，不承诺旧 R2T2 延迟。
- **正确性**：音频全覆盖无重复；每段恰好一次定稿，`done`/`completed` 与提交文本一致，`clear` 后无旧轮迟到消息；无截断静默成功、无伪词时标。测试空白、连续讲话、快速重复、人名与数字跨切点、短词、断网、取消、失序和长连接。
- **部署**：分别测 Mac 内存峰值、首次量化、冷/热启动、休眠唤醒；服务器 1/2/4/8 并发及实时与文件混合压测，记录 GPU 峰值、排队和 P95。上线按独立实例切流，异常切回原 1.x 地址或恢复原 LaunchAgent；不在同一个会话中切换后端。
