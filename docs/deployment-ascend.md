# AsrServe 2.0 · 昇腾 910B（`aarch64`）部署说明

本分支 `feat/cohere-v2-ascend-910b` 从 2.0 基线 `refactor/cohere-v2`（`3817365`）分出，专门面向 **Linux `aarch64`（鲲鹏）+ 华为昇腾 910B** 服务器环境。

## 架构设计

两个独立 `linux/arm64` 容器，职责严格隔离：

| 服务 | 镜像 / 构建文件 | 职责与依赖 |
| --- | --- | --- |
| `api`（公开 `127.0.0.1:18003`） | [Dockerfile](../Dockerfile) | 纯 Python 3.12 + FFmpeg 网关（文件解码、16 kHz 重采样、自适应切段、准实时状态机、优先级调度），**零 `torch` / `torch_npu` / `vllm` 依赖** |
| `cohere-ascend`（仅内网 `:8000`） | [Dockerfile.ascend](../Dockerfile.ascend) | 基于 `quay.io/ascend/vllm-ascend:v0.30.0.post2`（`linux/arm64`）内置 CANN 与 `torch_npu`，直接通过 `safetensors` + 纯 Python 分词器加载原版 Cohere 2B BF16 权重，提供微批推理（`/health` 与 `/v1/audio/transcriptions`） |

### 针对 910B DaVinci 算子的专门优化

1. **零 `transformers` 版本冲突**：直接读取 SHA-256 校验后的原版 `CohereLabs/cohere-transcribe-2.0@e7a14c47621a0b2f905fe22e42f601ac0e218201` 四文件快照，`Dockerfile.ascend` 通过 `pip freeze` 约束锁死基础镜像中的 `torch` 与 `torch_npu`，构建阶段执行 `pip check` 差异校验。
2. **Encoder `head_dim = 160 -> 256` 自动对齐**：Cohere 2.0 的 48 层 Conformer Encoder 头宽为 `160`（`1280 / 8`），不在 CANN FlashAttention / FIA 原生宽度 `[64, 72, 128, 256]` 内。`AscendTorchOps` 自动对 Q/K/V 补零至 `256`（显式锁定 `scale = 160 ** -0.5` 保持数学等价）并在输出切片还原 `[:160]`。
3. **`RMSNorm` 精度保护与 NPU 算子加速**：模型 `rms_norm_eps = 2.44140625e-10`，优先调用 `torch_npu.npu_rms_norm`（异常时自动回退至 FP32 方差累加），杜绝低精度下溢。
4. **`BatchNorm1d` 预折叠 + 2D 深度可分离卷积**：加载权重时在 FP32 下将 48 层 `BatchNorm1d` 精确折叠进 `Depthwise Conv1d (k=9, groups=1280)` 并转为 `Conv2d (1, 9)` 布局，贴合 CANN ACLNN 立方/向量算子路径。
5. **单线程设备亲和 + 多语种动态微批**：所有 `torch.npu` 初始化、预热与推理均绑定在单一设备所属线程执行；`MicroBatchRunner` 将并发分段请求（含不同 `language`）合并为同一批次解码。

## 部署步骤

### 1. 预下载并校验原版 2B 权重（约 4.29 GB）

在有网络的机器（或宿主机）拉取原版权重（注意：**使用原版 `CohereLabs/cohere-transcribe-2.0`，不要混用 `-vllm` 重打包仓库**）：

```bash
python3 -m scripts.prepare_models --download-only
python3 -m scripts.prepare_models --verify
```

离线部署时，将校验通过的 `models/e7a14c47621a0b2f905fe22e42f601ac0e218201/` 整目录复制到 910B 宿主机仓库根目录下的 `models/`。

### 2. 宿主机环境自检

确认宿主机为 `aarch64`、已安装 Ascend 驱动且目标 NPU 可见：

```bash
cp .env.example .env   # 按需配置 API_KEY、VLLM_API_KEY、ASCEND_NPU
./scripts/check_ascend_host.sh
```

### 3. 构建并启动服务

```bash
docker compose config --quiet
docker compose up -d --build
docker compose logs -f cohere-ascend api
```

`cohere-ascend` 启动时会自动做 SHA-256 快照校验及 0.5 秒静音短音频真实 NPU 预热探针，就绪后 `api` 网关才会放通 `/health`。

### 4. 冒烟验收

```bash
curl -fsS http://127.0.0.1:18003/health
uv run --no-sync python -m scripts.smoke speech.wav --language zh --realtime
```
