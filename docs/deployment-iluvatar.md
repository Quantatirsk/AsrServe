# AsrServe 2.0 · 天数智芯 CoreX（`ivcore11`）部署说明

本分支 `feat/cohere-v2-iluvatar` 从 2.0 基线 `refactor/cohere-v2`（`3817365`）分出，专门面向 **天数智芯 `ivcore11` 架构通用 GPU（天垓 150 `BI-V150`、智铠 100 `MR-V100`、智铠 50 `MR-V50`）**。

## 架构设计

两个容器通过 Compose 私有桥接网络通信，网关完全与 CoreX 驱动解耦：

| 服务 | 镜像 / 构建文件 | 职责与依赖 |
| --- | --- | --- |
| `api`（公开 `127.0.0.1:18003`） | [Dockerfile](../Dockerfile) | 纯 Python 3.12 + FFmpeg 网关（多格式解码、16 kHz 重采样、自适应切段、准实时状态机、优先级调度），**零 `torch` / `ixformer` / `vllm` 依赖** |
| `cohere-iluvatar`（仅内网 `:8000`） | [Dockerfile.iluvatar](../Dockerfile.iluvatar) | 基于宿主机配套的 CoreX PyTorch / `vllm-iluvatar` 镜像，通过 `safetensors` + 纯 Python 分词器直接加载原版 Cohere 2B BF16 权重，提供微批推理（`/health` 与 `/v1/audio/transcriptions`） |

### 针对天数 `ivcore11` 的专门保护与优化

1. **启动期 `COREX_ARCH=ivcore11` 严格防乱码校验**：天数编译扩展（如 `ixformer`）若与物理卡 `ivcore` 代号不匹配，加载时不会崩溃但会静默输出乱码文本。`worker.iluvatar` 在启动时主动核对 `ixformer.cuda.cuda_arch == "ivcore11"`，不匹配立即报错阻断启动。
2. **保护 CoreX 定制 `torch` 与 `ixformer` 不被覆盖**：`Dockerfile.iluvatar` 先导出基础镜像 `pip freeze` 作为强约束（`-c /tmp/corex-constraints.txt`）并校验 `pip check` 前后零退化，不安装 `transformers`（避免 Python 3.10 环境及 `huggingface-hub` / `tokenizers` 冲突）。
3. **`ixformer` `160 -> 256` 变长 FlashAttention 加速与自动回退**：对齐 `vllm-iluvatar` 的 `IluMMEncoderAttention` 策略，将 Cohere 48 层 Conformer Encoder 的 `head_dim=160` 自动补零至 `256`（固定 `scale = 160 ** -0.5`），优先调用 `ixformer.contrib.vllm_flash_attn.flash_attn_varlen_func` 并切回 `[:160]`；未装 `ixformer` 的精简 CoreX PyTorch 镜像自动回退至重新开启 `cudnn_sdp` / `flash_sdp` 的标准 `scaled_dot_product_attention`。
4. **安全宿主机驱动映射（`create_host_path: false`）**：`compose.yml` 对 `/usr/local/corex/lib64/libcuda.so`、`libcuda.so.1`、`libixml.so` 与 `/usr/local/corex/bin/ixsmi` 均启用 `create_host_path: false`，防止宿主机未装好驱动时被 Docker 误建空目录污染宿主机路径。

## 部署步骤

### 1. 确认宿主机驱动与配套基础镜像

天数要求**宿主机 `ix-driver` 与容器内 CoreX toolkit 版本来自同一轮发布**。请在 `.env` 中将 `COREX_BASE_IMAGE` 设为与当前宿主机驱动及 CPU 架构（`x86_64` 或 `aarch64`）匹配的开发者社区镜像 tag：

```bash
cp .env.example .env
# 编辑 .env 设置 COREX_BASE_IMAGE、API_KEY、VLLM_API_KEY、ILUVATAR_GPU
```

### 2. 预下载并校验原版 2B 权重（约 4.29 GB）

使用原版 `CohereLabs/cohere-transcribe-2.0@e7a14c47621a0b2f905fe22e42f601ac0e218201`（不要混用 `-vllm` 重打包仓库）：

```bash
python3 -m scripts.prepare_models --download-only
python3 -m scripts.prepare_models --verify
```

### 3. 宿主机自检并启动服务

```bash
./scripts/check_iluvatar_host.sh
docker compose config --quiet
docker compose up -d --build
docker compose logs -f cohere-iluvatar api
```

### 4. 冒烟验收

```bash
curl -fsS http://127.0.0.1:18003/health
uv run --no-sync python -m scripts.smoke speech.wav --language zh --realtime
```
