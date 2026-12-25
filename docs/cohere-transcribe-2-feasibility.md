# Cohere Transcribe 2.0 vLLM：AsrServe 替换评估与改造清单

评估日期：2026-12-24 · 基线：AsrServe 1.0.5 / `943694e` · 范围：官方 2B vLLM 版。已核对模型、论文、镜像和项目源码，并用官方样例回放说话人归属逻辑。当前是 Apple Silicon 环境，未跑 CUDA 推理、业务录音识别或显存压测。下列开关、阈值和工期是建议，不是已有功能或实测承诺。

## 结论

**建议先评估 GPU 上无提示词的文件转写，不建议全量替换 Confucius4-R2T2。** 优先试远场会议、中英混说、字幕。决定是否上线的两个问题是：我们的中文会议识别是否更准，以及实际 vLLM 返回的中文时间戳能否用于分人。二者均未证实。若必须维持单套权重、热词和低延迟增量三项，继续用 R2T2。

| 场景 | 建议 | 依据和限制 |
| --- | --- | --- |
| GPU 离线，无上下文 | 有条件可行 | 16 kHz 单声道输入、原生标点和可选时间戳；现有预处理、分段、结果组装可复用 |
| 文件含 `prompt` 或 `hotwords` | 仍走 R2T2 | Cohere 不支持自由文本引导或自定义词表。不得接受后忽略，也不以事后字符串替换冒充热词 |
| `/v1/stream`、`/v1/realtime` | 保留 R2T2 | Cohere 无原生流式；vLLM 的 VAD 分句 WebSocket 不等于边说边输出且已发文字不回改。不能用不同的 Cohere 终稿覆盖已发 `delta` |
| 多人会议 | 保留 Nemotron；对齐通过验收再放量 | Cohere 不做分人。默认分人开启，即使 `word_timestamps=false` 也需要内部对齐 |
| Linux CPU、macOS、昇腾 | 本期不切 | 现有 Rust 后端不能直接换权重。MLX、GGUF、Rust 移植及昇腾分支要独立验证，不属于该 vLLM 镜像的替换范围 |

## 收益证据与边界

- [技术报告表 17](https://arxiv.org/html/2612.19230v1#Sx7.T17)提供了同一英语远场榜单上的直接参照：Cohere 2 与 R2T2 平均 WER **8.13% vs 14.16%**，低信噪比 **16.34% vs 30.59%**，近讲 **3.58% vs 3.88%**。更值得优先试远场，而不是据此预期近讲也有同等收益。这不是本服务同参数的 A/B。
- [主模型卡](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)及[技术报告表 16](https://arxiv.org/html/2612.19230v1#Sx7.T16)：FLEURS 普通话 CER **6.84%**，SwitchLingua 中英混说 CER **3.14%**；缺少对应 R2T2 同条件成绩，不能拿 Qwen3-ASR 基座成绩代替。14 种语言中中文指普通话，非粤语或所有方言；自动识别不返回语言标签，短于 4 秒建议指定已知语言。
- [技术报告表 10](https://arxiv.org/html/2612.19230v1#Sx6.T10)：1 张 H100、128 并发、每条约 20 分钟 Earnings-22，纯转写 4,310 RTFx，带时间戳 3,969 RTFx。这是总音频时长除以墙钟时间，不是单请求加速倍数，不含我们额外的 FFmpeg、Nemotron、API 排队等。当前 `runtime/router.py` 整文件持锁，GPU 单文件最多 8 段并行，不能照搬此吞吐。
- [vLLM 模型仓库](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-vllm)为同权重重新打包，Apache-2.0；[权重清单](https://huggingface.co/api/models/CohereLabs/cohere-transcribe-2.0-vllm)为 2,147,302,279 个 BF16 参数，约 4.29 GB 权重，不是运行显存。保留 R2T2 时仍须遵守[其模型许可](https://huggingface.co/netease-youdao/Confucius4-R2T2)。
- vLLM 用 **80 ms** CTC 时间网格；Transformers 的 **10 ms** 边界头不是该接口能力。分辨率不是误差保证，官方时间戳评测仅覆盖英、法、荷。中文和日文按 token 计时，不承诺按词或每字一条。可先旁路 CT-Transformer 和 Qwen 对齐做对照，不直接删依赖。本机 `.env` 选择 `uniform`，普通启动默认 `forced`，现网基线要另行确认；若已用 `uniform`，不能算节省了 Qwen 的显存。

## 本地发现：中文时间戳会影响分人

使用固定版本的 [tests/samples.json](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-vllm/blob/faabecdb2427a8a7d2ea1715927cb8cf8caf4f25/tests/samples.json)，把每条音频的前后半段分别标成 A、B，调用当前 `assign_speakers()`。28 条录音、14 种语言，`verbatim` 与 `clean` 分别检查 `ctc_words` 和 `words`，四组均为 **24 条拆成两人、4 条保持整段**（2 条中文、2 条日文）。中文 `verbatim` 的计时文本按现有规则去标点后，仅覆盖 **19/20、55/71** 个字符；第一条正文有末字“飞”，时间戳中没有。不是正文漏识别。

`app/services/asr/speaker_attribution.py` 要求计时单元拼接与正文规范化后完全相等，否则保留全文、整段归属一人。**这是静态样例的兼容性测试，不是实测 vLLM 漏字率或真实分人准确率。** 样例来自 Transformers 导出。上游 [Transformers #51946](https://github.com/huggingface/transformers/pull/51946) 已于 12 月 11 日修复中日文 byte fallback 字符缺时间戳；[专用镜像标签](https://hub.docker.com/v2/repositories/vllm/vllm-openai/tags/cohere-asr-v2) 的更新时间更早，且可能使用不同实现。必须用选定镜像请求原始 WAV 复核，不能只看 HTTP 200 或 `words` 非空。

<details><summary>复现静态检查（仓库根目录，Python 3.11+，不加载模型）</summary>

```bash
python3 -B - <<'PY'
import json, sys
from types import SimpleNamespace as NS
from urllib.request import urlopen
# 仅替代类型导入；实际使用项目的文本匹配与分人函数，不运行声学分人模型。
sys.modules['app.utils.speaker_diarizer'] = NS(DiarizationResult=NS)
from app.services.asr.speaker_attribution import assign_speakers, _text_positions
from app.services.asr.engines import ASRSegmentResult, WordToken
revision = 'faabecdb2427a8a7d2ea1715927cb8cf8caf4f25'
url = f'https://huggingface.co/CohereLabs/cohere-transcribe-2.0-vllm/raw/{revision}/tests/samples.json'
with urlopen(url, timeout=30) as f:
    samples = json.load(f)['samples']
for mode in ('verbatim', 'clean'):
    for key in ('ctc_words', 'words'):
        single = []
        for s in samples:
            out, d = s['outputs'][mode], s['duration_s']
            words = [WordToken(*w) for w in out[key]]
            segment = ASRSegmentResult(out['transcript'], 0, d, word_tokens=words)
            spans = [NS(start_sec=0, end_sec=d/2, speaker_id='A'),
                     NS(start_sec=d/2, end_sec=d, speaker_id='B')]
            groups = assign_speakers([segment], NS(duration=d, segments=spans))
            assert ''.join(g.text for g in groups) == segment.text
            if len(groups) == 1:
                single.append((s['sample_id'], sum(len(_text_positions(w.text)) for w in words),
                               len(_text_positions(segment.text))))
        print(mode, key, len(samples), single)
PY
```

</details>

## 推荐接入方式

保留现有公共 API 和私有 R2T2 服务，在 GPU 试验环境另起内网 Cohere 服务，先独立跑评测，再接应用路由。最好分卡；只有一张卡时先分时跑两套基线，再测共存。若显存或实时延迟不达标，停止同卡混部，不为离线牺牲实时。

```text
公共 API ── 两个实时 WS ────────────────────────→ 原 R2T2
         └─ 文件上传 / audio_address → FFmpeg → Nemotron → 按后端切段
             ├─ 当前默认、带上下文、非试点请求 → R2T2 → CT 标点 → 原对齐
             └─ 试点且无上下文 → Cohere 内网 HTTP → 原生标点 → 校验原生时间戳
                   ↓
          原有 PreparedLongAudio.finish → 说话人归属、时间缩放、各格式输出
```

首次验证固定 `CohereLabs/cohere-transcribe-2.0-vllm@faabecdb2427a8a7d2ea1715927cb8cf8caf4f25`（用 `--revision` 传版本），镜像 `vllm/vllm-openai:cohere-asr-v2`，本次查询多平台 digest `sha256:e9017cae8e0c7ef40f68fe4dd811b355a327fb88bf5d0449b9e6d5f4b3480901`。按[官方启动说明](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-vllm#use-with-vllm)设置 V2 runner、`--served-model-name cohere`；如启用 `--trust-remote-code`，先审查并固定版本。项目 [vLLM 0.30.0 注册表](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/model_executor/models/registry.py)没有 `CohereAsrV2ForConditionalGeneration`；现有 `realtime/engine.py` 依赖 Qwen 处理器、`<asr_text>` 前缀和二次补尾，改模型路径不可行。首期不升级主容器依赖。

独立探测示例（`COHERE_URL` 为内网服务根地址，不是 AsrServe 的公开地址；按部署配置鉴权）：

```bash
curl --fail-with-body -sS "$COHERE_URL/v1/audio/transcriptions" \
  -F model=cohere -F language=zh -F file=@meeting.wav \
  -F response_format=verbose_json -F 'timestamp_granularities[]=word'
```

## 改造清单（按合入次序）

### P0：先验证，未通过不改默认值（建议 1–2 人日，已有 GPU 和标注数据）

- [ ] 独立部署、锁版本、鉴权、预下载与离线启动；测无时间戳/有时间戳、自动/指定语言、`verbatim` 默认行为、空音频/静音和长音频。抓取脱敏的真实 JSON 固定契约，验证端点是否接受 `transcript_mode`，不假定支持所有 Transformers 选项。
- [ ] 复跑官方 `tests/audio/cmn_hans_cn-*.wav` 和日文样例，记录规范化原文与 `words` 的完整匹配率、越界、缺字和分人退化。若未通过，先以 **Cohere 正文 + 原对齐** 评估识别收益，暂不启用原生计时做分人；不能用 `words` 重建正文。
- [ ] 对比真实中文及混说录音，分别测引擎和全链路；确认目标卡、峰值并发、热词请求占比和当前对齐模式。不要把官方 `0.9` 显存比例与已有 R2T2 `0.30`、可选对齐器 `0.15` 叠加，另留 Nemotron FP32、图捕获及运行时空间。

### P1：可灰度的离线后端（建议 3–5 人日）

- [ ] `app/core/config.py`、`.env.example`：新增 `OFFLINE_ASR_BACKEND=r2t2|hybrid`（默认 `r2t2`）、`COHERE_URL`、独立令牌、并发上限、超时；先用独立试点实例分流。`hybrid` 下只让符合试点语言策略且无上下文的文件使用 Cohere。保留外部 `model` 任意值兼容语义；同步修正 OpenAPI 里“其他 ID 拒绝”的矛盾描述。
- [ ] `app/api/v1/openai_compatible.py` → `offline_transcription_service.py` → `long_audio.py` → `runtime/router.py`：透传 `language` 与已解析的内部后端。目前 `language` 只影响响应，`detect_language()` 只猜中/英；显式语言按支持清单处理，未知语言不要谎报英文。`prompt` 与 `hotwords` 仍按原顺序合并、限制 2048 字。保留外部 `word_timestamps`，内部单独构造 `timestamp_granularities[]=word`。
- [ ] `app/services/asr/{manager,model_selection,model_plan,runtime/router}.py`：抽离离线引擎接口，按内部 ID 缓存和关闭，防止现有单一 `_engine` 复用错后端；实时 `protocol.MODEL_ID` 不变。初版保留文件锁和取消安全。新增 `cohere_client.py`、`cohere_engine.py`，不要把 `R2T2_URL` 指向 Cohere：旧协议是 `/v1/transcribe` + float32 PCM，新协议是 multipart WAV。限流、有限响应大小、超时、异常映射、按原序合并、断连清理；不得将用户 URL、公共 API 密钥或原始录音写入日志。
- [ ] `app/utils/audio_splitter.py`、`long_audio.py`：Cohere 单独试 30–35 秒上限，自动语言时尽量合并不足 4 秒的相邻段，保留完整时间轴和弱语音间隙。现有上限 60 秒、最小合并阈值 1 秒；[处理器配置](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-vllm/blob/main/processor_config.json)的 35 秒是内部窗口，不是接口文件长度限制。比较二次切段对断词和时间偏移的影响，不改变 R2T2 参数。
- [ ] `engines/base.py`、`speaker_attribution.py`、`long_audio.py`：转换为段内相对秒 `WordToken`，校验有限、单调、不越界、正文匹配；只在原有流程加偏移和缩放。`word_timestamps || enable_speaker_diarization` 时内部取时间，未请求时最终隐藏词表。保留原生标点，回归段间拼接、数字、人名、英文空格。对齐不全时按预定策略整文件重新对齐或明确失败，不静默退化。
- [ ] `openai_compatible.py`：`X-Word-Timestamp-Method` 和 `word_timestamp_method` 同源，新增 `cohere_ctc_80ms`。JSON 心跳可能提前发送响应头，不能再根据全局 `ALIGNMENT_MODE` 猜实际方法；试点先固定每请求策略，已发头后不跨方法静默重试。测试 JSON、verbose JSON、text、SRT、VTT 和 `audio_address`。

### P2：上线保障（建议 2–4 人日，不含另建标注集或跨平台移植）

- [ ] `compose.yml` 或独立 override、`deploy/entrypoint.py`、`app/utils/model_loader.py`、`app/services/asr/model_capabilities.py`、`app/api/v1/__init__.py`：独立容器负责 Cohere 权重与健康探测；原组件仅按所需能力预热。混合模式仍需 R2T2、Nemotron、CT 和配置指定的对齐器。`/health` 分开报告实时、离线可用性，不能只查本进程对象和显存；`/v1/models` 不把内部别名冒充客户端可选模型。
- [ ] 扩展 `tests/test_{api_contract,alignment_modes,diarized_pipeline,speaker_attribution,runtime_router,offline_lifecycle,shared_inference}.py` 和 `scripts/benchmark/`，增加真实响应样例、超时、无效时间、并发乱序、心跳后失败、断连回收、双后端切换、实时回归。只在确认 Nemotron、标点和对齐器并发安全后拆整文件锁，单独给 Cohere 有界并发。
- [ ] `README.md`、`docs/deployment.md` 更新依赖、许可证、部署与回滚。按实例 5% → 25% → 100% **合格文件请求** 放量；异常时先摘试点实例，切回 `OFFLINE_ASR_BACKEND=r2t2` 重启，保留旧镜像和模型缓存。不要在单个文件中混用两套识别结果。

## 上线判据（建议先约定再跑）

1. **语料**：至少 5 小时已授权、人工校对的真实录音；覆盖普通话远场多人、近讲、中英混说、专名数字、方言、噪声静音、短句、35/60 秒边界和 1 小时长会。热词请求单列验证路由。相同音频、相同规范化、相同 Nemotron 活动区间，先固定切段对照，再试后端专用切段。
2. **对照组**：A 现网 R2T2；B Cohere 原生标点 + 与 A 同方法对齐；C Cohere 原生标点 + 原生 CTC。另抽人工标记的换人点与字边界，不能拿均分时间当真值。统计中文 CER、英文 WER、混说 MER、专名召回、标点 F1、说话人归属错误率、词边界误差和整段退化率。
3. **建议放量门槛**：关键中文子集 CER 劣化不超过 0.3 个百分点、专名召回与分人准确率各不降超过 1 个百分点；无未处理的漏时标、错归整段、越界、正文丢失或响应方法误报。再满足远场 CER 相对下降 ≥10% 或同卡全链路吞吐提升 ≥20% 之一，否则不值得引入双引擎。
4. **资源及回滚**：在目标机测 1/2/4/8 并发及实时混跑，分列排队、FFmpeg、Nemotron、ASR、对齐、端到端 P50/P95、RTFx、整卡峰值显存、错误率。文件 P95 与实时首个非空增量 P95 均不恶化超过 10%，无 OOM；验证 `delta` 拼接等于终稿、`commit/clear` 和断连回收。未通过则保留 R2T2 默认，单独评估分卡成本。
