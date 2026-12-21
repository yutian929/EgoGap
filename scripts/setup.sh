#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
venv="$root/cache/qwen3vl_vllm/env"
if [[ -e "$venv" ]]; then
    echo "Environment already exists at $venv. Leaving it unchanged."
    "$venv/bin/python" -c 'import av,numpy,matplotlib,pydantic,vllm,transformers,yaml; print("vLLM",vllm.__version__)'
    exit 0
fi
mkdir -p "$(dirname "$venv")"
if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.12 "$venv"
    uv pip install --python "$venv/bin/python" -r "$root/requirements.txt"
else
    python3.12 -m venv "$venv"
    "$venv/bin/python" -m pip install -r "$root/requirements.txt"
fi
