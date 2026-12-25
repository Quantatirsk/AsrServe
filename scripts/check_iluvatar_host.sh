#!/usr/bin/env bash
# Preflight check for Iluvatar CoreX (ivcore11 — BI-V150 / MR-V100 / MR-V50) hosts.
# Stops immediately if any CoreX host runtime library is missing so Docker never
# creates empty directories over /usr/local/corex paths.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

for runtime_file in \
  /usr/local/corex/lib64/libcuda.so \
  /usr/local/corex/lib64/libcuda.so.1 \
  /usr/local/corex/lib64/libixml.so \
  /usr/local/corex/bin/ixsmi; do
  if [[ ! -e "$runtime_file" ]]; then
    echo "ERROR: Missing Iluvatar CoreX runtime file: ${runtime_file}" >&2
    echo "Install matching ix-driver on the host before starting containers." >&2
    exit 1
  fi
done

/usr/local/corex/bin/ixsmi >/dev/null
python3 -m scripts.prepare_models --verify
echo "Iluvatar CoreX (ivcore11) runtime files, ixsmi, and local Cohere 2B snapshot verified."
