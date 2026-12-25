#!/usr/bin/env bash
# Preflight check for Huawei Ascend 910B (Linux aarch64) hosts before `docker compose up`.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

arch="$(uname -m)"
if [[ "$arch" != "aarch64" && "$arch" != "arm64" ]]; then
  echo "ERROR: Expected aarch64 Ascend 910B host, got ${arch}" >&2
  exit 1
fi

npu_id="${ASCEND_NPU:-0}"
for dev in "/dev/davinci${npu_id}" /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc; do
  if [[ ! -e "$dev" ]]; then
    echo "ERROR: Missing Ascend NPU device node: ${dev}" >&2
    exit 1
  fi
done

for host_path in /usr/local/Ascend/driver /usr/local/dcmi /usr/local/bin/npu-smi; do
  if [[ ! -e "$host_path" ]]; then
    echo "ERROR: Missing Ascend host driver component: ${host_path}" >&2
    exit 1
  fi
done

/usr/local/bin/npu-smi info >/dev/null
python3 -m scripts.prepare_models --verify
echo "Ascend 910B (aarch64) host, NPU ${npu_id}, and local Cohere 2B snapshot verified."
