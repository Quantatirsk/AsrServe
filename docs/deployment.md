# AsrServe 2.0 开发部署

本分支从 `943694e` 分出，和 1.x 可以并存。请分别使用各自的虚拟环境、模型目录、启动命令和端口。不要在 1.x 目录运行 2.0 安装脚本或覆盖 1.x 镜像标签。

## Mac

在 Apple Silicon 本机执行（不要在 Linux 容器里使用 MLX）：

```bash
uv sync --locked --python 3.13
uv run --no-sync python -m scripts.prepare_models
uv run --no-sync python -m scripts.prepare_models --verify
uv run --no-sync python start.py
```

- `scripts.prepare_models` 固定从 `CohereLabs/cohere-transcribe-2.0@e7a14c47621a0b2f905fe22e42f601ac0e218201` 取四个文件，校验大小及 SHA-256 后原子发布，默认同时准备 Q8-Q6。`--download-only` 跳过量化；`--verify` 仅检查本地原始权重和配置。启动时只读本地快照，不走在线兜底；首次量化需要模型目录可写。
- 下载和初始化使用同一进程锁。遇到网络超时可重新执行相同命令续传，勿同时执行多个实例。断网复制需携带 `models/<revision>/` 中全部四个原始文件及匹配的量化缓存，不要混用 `-vllm` 布局。建议至少预留 10 GB 可用空间。第一版只验证同一实例一个常驻 Metal 工作线程。
- 普通 PCM16、单声道、16 kHz WAV 直接读取。其他容器交给系统 `/usr/bin/afconvert`；并非所有视频均能解码。无法解码时可先转成标准 WAV。
- 启动命令只读进程环境，不自动读取 `.env`。默认 `HOST=127.0.0.1`、`PORT=18003`。仅本机匿名使用时可不设置 `API_KEY`。跨主机使用须设置强密钥、启用 HTTPS，不能把无鉴权的 API 暴露到公网。

可选登录启动（只在手动测试通过并停止前台开发进程后使用）：

```bash
uv run --no-sync python scripts/macos-service.py show
uv run --no-sync python scripts/macos-service.py install
uv run --no-sync python scripts/macos-service.py disable
```

Label 为 `com.asrserve.cohere.dev`。安装器仅复制应用、MLX 源码及锁文件，在 `~/Library/Application Support/AsrServe-v2-dev/` 建独立环境，使用 APFS 克隆已验证的原始权重；第一次启动在运行目录生成量化缓存。不会复制 `.env`、1.x 配置、Python 环境或现有密钥。登录服务固定监听回环地址，适合单用户本机。`disable` 禁止自启并停止该 Label，保留日志及模型。更新前先 disable。当前未做签名应用分发。

## Linux / NVIDIA

需要 Docker Compose、NVIDIA 驱动及 Container Toolkit。`compose.yml` 项目名为 `asrserve-v2-dev`。只构建本地 `asrserve-v2-dev-api:local`，不发布 `gpu`、`cpu` 或 `latest` 标签。API 镜像包括 FFmpeg，不包含 MLX、PyTorch、CUDA 或模型。vLLM 镜像固定到 Cohere 专用 digest，内部模型为 `CohereLabs/cohere-transcribe-2.0-vllm@faabecdb2427a8a7d2ea1715927cb8cf8caf4f25`，服务名 `cohere`，使用 V2 runner。

1. 可根据根目录 `.env.example` 在本 worktree 单独配置 Compose。为 API 和推理服务设置不同的 `API_KEY`、`VLLM_API_KEY`。`ASR_GPU` 默认 `0`。`VLLM_GPU_MEMORY_UTILIZATION` 和 `VLLM_MAX_NUM_SEQS` 默认 `0.80`、`32`，是起测值，不是特定显卡的容量承诺。
2. `docker compose config --quiet` 后 `docker compose up -d --build`。用 `docker compose ps` 及 `docker compose logs -f cohere-vllm api` 查看启动过程。只对宿主机回环地址公开 18003；不要直接暴露模型端口。
3. 首次联网获取模型，缓存进独立 Docker 具名卷。断网重启前应确认权重、镜像均已存在；设置 `HF_HUB_OFFLINE=1`，使用 `docker compose up -d --no-build --pull never`。迁移到别的机器还需分别迁移两个镜像和模型卷。此流程需在目标 GPU 实测。
4. 已有兼容推理服务时，可不启动 Compose，直接运行 `ASR_BACKEND=vllm VLLM_URL=http://127.0.0.1:8000 uv run --no-sync python start.py`。URL 为基础地址，不含 `/v1`；网关向其发送分段 WAV。私有上游连接不使用系统代理，也不会自动重定向。

## 验收与安全

- HTTP 使用 `Authorization: Bearer <API_KEY>`，包括 `/health` 和 `/v1/models`。原生浏览器 WebSocket 在第一条 JSON 中传 `api_key`，不要写进 URL。网关检查浏览器 Origin；代理必须保留正确的 Host/协议并支持 WebSocket Upgrade。请给长音频预留足够的上传与响应时间。
- `/health` 返回 `ready`、`backend`、`model`、`active` 和 `queued`，不可用时 HTTP 503。vLLM 启动探针会执行一次短音频推理，后续探测只访问上游 `/health`。`scripts.smoke` 用真实人声检测非空文本、时间轴及可选实时回放，不输出原文，不能替代准确率评测。
- 基础版不含分人、模型切换、外置强制对齐和 URL 抓取。会议能力另行验收。对比旧版使用同一授权录音，分开测中文 CER、英文 WER、首稿和最终定稿延迟；在目标硬件完成之前不要替换生产部署。
