# AsrServe 2.0 · 天数智芯 CoreX（`ivcore11`）部署说明

本分支 `feat/cohere-v2-iluvatar` 从 2.0 基线 `refactor/cohere-v2`（`3817365`）分出，专门面向 **天数智芯 `ivcore11` 架构通用 GPU（天垓 150 `BI-V150`、智铠 100 `MR-V100`、智铠 50 `MR-V50`）**。

## 架构设计

默认采用 **单镜像多角色**（统一使用 `asrserve-iluvatar:local`，由 [Dockerfile.iluvatar](../Dockerfile.iluvatar) 构建）：`worker-0` + `worker-1` 各绑定一张 `ivcore11` GPU 跑 Cohere 转写，`api` 不挂 GPU、在 CPU 上运行网关与进程内 Nemotron 说话人分离（离线文件 + 实时流式）：

| 服务 | 镜像 / 启动命令 | 职责与依赖 |
| --- | --- | --- |
| `api`（默认 `127.0.0.1:18003`，可通过 `API_BIND_ADDR` 覆盖） | `asrserve-iluvatar:local` / `python3 start.py` | 网关（FFmpeg 多格式解码、16 kHz 重采样、自适应切段、准实时状态机、多 Worker 负载均衡）+ **进程内 CPU Nemotron 说话人分离**（`user: "65534:65534"`、`entrypoint: []`、`HOME=/tmp`、`CUDA_VISIBLE_DEVICES=""`，不挂载 GPU，设 `init: false` 兼容宿主机仅 root 可执行的 `docker-init`） |
| `worker-0` / `worker-1`（仅内网 `:8000`） | `asrserve-iluvatar:local` / `python3 -m worker.server` | 基于宿主机配套的 CoreX PyTorch / `vllm-iluvatar` 镜像，分别通过 `CUDA_VISIBLE_DEVICES=${ILUVATAR_GPU_0}` 与 `${ILUVATAR_GPU_1}` 绑定两张物理卡（容器内逻辑编号均为 `cuda:0`），直接通过 `safetensors` + 纯 Python 分词器加载原版 Cohere 2B BF16 权重 |

### 针对天数 `ivcore11` 的专门保护与优化

1. **启动期 `COREX_ARCH=ivcore11` 严格防乱码校验**：天数编译扩展（如 `ixformer`）若与物理卡 `ivcore` 代号不匹配，加载时不会崩溃但会静默输出乱码文本。`worker.iluvatar` 在启动时主动核对 `ixformer.cuda.cuda_arch == "ivcore11"`，不匹配立即报错阻断启动。
2. **保护 CoreX 定制 `torch` 与 `ixformer` 不被覆盖**：`Dockerfile.iluvatar` 先导出基础镜像 `pip freeze` 作为强约束（`-c /tmp/corex-constraints.txt`）并校验 `pip check` 前后零退化，不安装 `transformers`（避免 Python 3.10 环境及 `huggingface-hub` / `tokenizers` 冲突）。
3. **`ixformer` `160 -> 256` 变长 FlashAttention 加速与自动回退**：对齐 `vllm-iluvatar` 的 `IluMMEncoderAttention` 策略，将 Cohere 48 层 Conformer Encoder 的 `head_dim=160` 自动补零至 `256`（固定 `scale = 160 ** -0.5`），优先调用 `ixformer.contrib.vllm_flash_attn.flash_attn_varlen_func` 并切回 `[:160]`；未装 `ixformer` 的精简 CoreX PyTorch 镜像或设 `ILUVATAR_USE_IXFORMER_FA=0` 时自动回退至标准 `scaled_dot_product_attention`。
4. **安全宿主机驱动映射与离线兼容**：
   - 对 `/usr/local/corex/lib64/libcuda.so`、`libcuda.so.1`、`libixml.so` 与 `/usr/local/corex/bin/ixsmi` 均启用 `create_host_path: false`，防止未装驱动时误建空目录；
   - `api` 服务显式设 `init: false`（兼容宿主机仅 root 可执行的 `docker-init`）；
   - `compose.yml` 默认纯离线运行（`pull_policy: never`、无 `build:`），支持通过 `ASRSERVE_2GPU_SUBNET` 指定空闲网段规避宿主机 Docker 地址池耗尽。

## 部署步骤

### 1. 准备原版 2B BF16 权重（约 4.0 GiB）

使用原版 `CohereLabs/cohere-transcribe-2.0@e7a14c47621a0b2f905fe22e42f601ac0e218201`（不要混用 `-vllm` 重打包仓库或 MLX 量化文件）：

```bash
python3 -m scripts.prepare_models --download-only --with-diarizer
python3 -m scripts.prepare_models --verify --with-diarizer
```

### 2. 配置 `.env` 并检查宿主机驱动

天数要求**宿主机 `ix-driver` 与容器内 CoreX toolkit 版本来自同一轮发布**。请在 `.env` 中配置卡号及配套基础镜像：

```bash
cp .env.example .env
# 编辑 .env 设置 ILUVATAR_GPU_0、ILUVATAR_GPU_1、COREX_BASE_IMAGE、API_KEY、API_BIND_ADDR 等
./scripts/check_iluvatar_host.sh
```

### 3. 启动服务

**方式 A — 单镜像离线直接启动（默认推荐）**：

```bash
docker load -i asrserve-iluvatar.tar.gz
docker compose config --quiet
docker compose up -d
docker compose logs -f worker-0 worker-1 api
```

**方式 B — 从源码构建并启动**：

```bash
docker compose -f compose.yml -f compose.build.yml up -d --build
```

### 4. 健康检查

```bash
curl -fsS http://127.0.0.1:18003/health
```
