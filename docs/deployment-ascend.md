# AsrServe 2.0 · 昇腾 910B（`aarch64`）部署说明

本分支 `feat/cohere-v2-ascend-910b` 从 2.0 基线 `refactor/cohere-v2`（`3817365`）分出，专门面向 **Linux `aarch64`（鲲鹏）+ 华为昇腾 910B** 服务器环境，并已在真实 910B 宿主机验证通过。

## 架构设计

默认采用 **单镜像多角色**（统一使用 `asrserve-ascend:local`，由 [Dockerfile.ascend](../Dockerfile.ascend) 构建）：`worker-0` + `worker-1` 各绑定一张 910B NPU 跑 Cohere 转写，`api` 不挂 NPU、在 CPU 上运行网关与进程内 Nemotron 说话人分离（离线文件 + 实时流式）：

| 服务 | 镜像 / 启动命令 | 职责与依赖 |
| --- | --- | --- |
| `api`（默认 `127.0.0.1:18003`，可通过 `API_BIND_ADDR` 覆盖） | `asrserve-ascend:local` / `python3 start.py` | 网关（FFmpeg 多格式解码、16 kHz 重采样、自适应切段、准实时状态机、多 Worker 负载均衡）+ **进程内 CPU Nemotron 说话人分离**（`user: "65534:65534"`、`entrypoint: []`、`HOME=/tmp`、`TORCH_DEVICE_BACKEND_AUTOLOAD=0`，不挂载 NPU，设 `init: false` 兼容宿主机仅 root 可执行的 `docker-init`） |
| `worker-0` / `worker-1`（仅内网 `:8000`） | `asrserve-ascend:local` / `python3 -m worker.server` | 基于 `quay.io/ascend/vllm-ascend:v0.30.0.post2`（`linux/arm64`）内置 CANN 9.2.1 与 `torch_npu`，各透传单张物理卡（`/dev/davinci${ASCEND_NPU_0}` 与 `/dev/davinci${ASCEND_NPU_1}`），容器内逻辑索引固定为 `npu:0`，直接通过 `safetensors` + 纯 Python 分词器加载原版 Cohere 2B BF16 权重 |

### 针对 910B DaVinci 算子与实机运行的专门优化

1. **零 `transformers` 版本冲突**：直接读取 SHA-256 校验后的原版 `CohereLabs/cohere-transcribe-2.0@e7a14c47621a0b2f905fe22e42f601ac0e218201` 四文件快照，`Dockerfile.ascend` 通过 `pip freeze` 约束锁死基础镜像中的 `torch` 与 `torch_npu`，构建阶段执行 `pip check` 差异校验。
2. **Encoder `head_dim = 160 -> 256` 自动对齐**：Cohere 2.0 的 48 层 Conformer Encoder 头宽为 `160`（`1280 / 8`），自动对 Q/K/V 补零至 `256`（显式锁定 `scale = 160 ** -0.5` 保持数学等价）并在输出切片还原 `[:160]`。
3. **`RMSNorm` 精度保护与 NPU 算子加速**：模型 `rms_norm_eps = 2.44140625e-10`，优先调用 `torch_npu.npu_rms_norm`（异常时自动回退至 FP32 方差累加），杜绝低精度下溢。
4. **`BatchNorm1d` 预折叠 + 2D 深度可分离卷积**：加载权重时在 FP32 下将 48 层 `BatchNorm1d` 精确折叠进 `Depthwise Conv1d (k=9, groups=1280)` 并转为 `Conv2d (1, 9)` 布局。
5. **实机踩坑固化**：
   - `PYTORCH_NPU_ALLOC_CONF` 仅设置 `expandable_segments:True`，**禁止与 `max_split_size_mb` 同时启用**；
   - `api` 服务显式设置 `init: false`，兼容宿主机 `/usr/bin/docker-init` 仅 root 可执行的环境；
   - `compose.yml` 默认纯离线运行（`pull_policy: never`、无 `build:`），支持通过 `ASRSERVE_2NPU_SUBNET` 指定空闲网段规避宿主机 Docker 地址池耗尽。

## 部署步骤

### 1. 准备原版 2B BF16 权重（约 4.0 GiB）

在有网络的机器拉取原版权重（**使用原版 `CohereLabs/cohere-transcribe-2.0`，不要混用 `-vllm` 重打包仓库或 MLX 量化文件**）：

```bash
python3 -m scripts.prepare_models --download-only --with-diarizer
python3 -m scripts.prepare_models --verify --with-diarizer
```

离线部署时，将校验通过的 `models/e7a14c47621a0b2f905fe22e42f601ac0e218201/` 与 `models/nemotron-3-diarization/` 复制到宿主机目录，并通过 `.env` 中的 `ASRSERVE_MODELS_DIR`（默认 `./models`）挂载。

### 2. 配置 `.env` 并检查宿主机环境

```bash
cp .env.example .env
# 按需编辑 .env 设置 ASCEND_NPU_0、ASCEND_NPU_1（例如 6 和 7）、API_KEY、API_BIND_ADDR 等
./scripts/check_ascend_host.sh
```

### 3. 启动服务

**方式 A — 单镜像离线直接启动（默认推荐）**：

```bash
docker load -i asrserve-ascend-arm64.tar.gz
docker compose config --quiet
docker compose up -d
docker compose logs -f worker-0 worker-1 api
```

**方式 B — 从源码构建并启动**：

```bash
docker compose -f compose.yml -f compose.build.yml up -d --build
```

`worker-0` 与 `worker-1` 启动时会自动做 SHA-256 快照校验及 0.5 秒静音短音频真实 NPU 预热探针，均健康后 `api` 网关才会启动并放通 `/health`。

### 4. 健康检查

```bash
curl -fsS http://127.0.0.1:18003/health
```
