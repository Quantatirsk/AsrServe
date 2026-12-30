FROM ghcr.io/astral-sh/uv:0.9.22 AS uv

FROM python:3.12-slim-bookworm AS builder
ARG TARGETARCH
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG PYTORCH_CPU_INDEX_URL=https://download.pytorch.org/whl/cpu
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy
WORKDIR /app
COPY pyproject.toml uv.lock /app/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project \
    && if [ "${TARGETARCH}" = "amd64" ]; then \
         uv pip install --python /opt/venv/bin/python \
           --index-url "${PYTORCH_CPU_INDEX_URL}" \
           --extra-index-url "${PIP_INDEX_URL}" \
           "torch>=2.5,<3" "safetensors>=0.5,<1"; \
       else \
         uv pip install --python /opt/venv/bin/python \
           --index-url "${PIP_INDEX_URL}" \
           "torch>=2.5,<3" "safetensors>=0.5,<1"; \
       fi \
    && uv pip check --python /opt/venv/bin/python

FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH=/opt/venv/bin:$PATH \
    ASR_BACKEND=vllm \
    VLLM_URL=http://cohere-vllm:8000 \
    OMP_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=4 \
    HOST=0.0.0.0 \
    PORT=18003

# Keep partial downloads outside the image across interrupted builds.
RUN --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    --mount=type=cache,target=/var/cache/apt,sharing=locked \
    apt-get -o Acquire::Retries=3 update && \
    apt-get -o Acquire::Retries=3 install -y --no-install-recommends ca-certificates ffmpeg

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY pyproject.toml uv.lock start.py /app/
COPY app /app/app
COPY diarizer /app/diarizer
COPY vendor/cohere_mlx/LICENSE /app/vendor/cohere_mlx/LICENSE

USER 65534:65534
EXPOSE 18003

HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import os, sys, urllib.request; port = os.environ.get('PORT', '18003'); key = os.environ.get('API_KEY', '').strip(); headers = {'Authorization': f'Bearer {key}'} if key else {}; req = urllib.request.Request(f'http://127.0.0.1:{port}/health', headers=headers); opener = urllib.request.build_opener(urllib.request.ProxyHandler({})); resp = opener.open(req, timeout=4); sys.exit(0 if resp.status == 200 else 1)"]

CMD ["python", "start.py"]
