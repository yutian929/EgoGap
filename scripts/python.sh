# Shared interpreter selection. Keep the caller's working directory for CLI paths.
PY="${EGOGAP_PYTHON:-$root/cache/qwen3vl_vllm/env/bin/python}"
if [[ ! -x "$PY" ]]; then
  echo "EgoGap Python not found at $PY. Run bash scripts/setup.sh or set EGOGAP_PYTHON." >&2
  exit 1
fi
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHON}"
export PYTHONUNBUFFERED=1
