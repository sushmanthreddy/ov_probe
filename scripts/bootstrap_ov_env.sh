#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
cd "${repo_root}"

# shellcheck disable=SC1091
source scripts/session_env.sh >/dev/null

if [[ ! -d .venv ]]; then
    python -m venv --system-site-packages .venv
fi

.venv/bin/python -m pip install --require-virtualenv -r requirements-ov.txt

.venv/bin/python - <<'PY'
import importlib.metadata
import torch

for package in ("huggingface-hub", "jlens", "numpy", "pytest", "transformers"):
    print(f"{package}: {importlib.metadata.version(package)}")
print(f"torch: {torch.__version__}")
print(f"cuda_available: {torch.cuda.is_available()}")
PY
