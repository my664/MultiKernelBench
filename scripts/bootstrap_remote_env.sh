#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/bootstrap_remote_env.sh [--skip-runtime-env] [--run-doctor] [--python /path/to/python3]

Environment overrides:
  KERNEL_AGENT_VENV_DIR
  KERNEL_AGENT_ENV_FILE
  KERNEL_AGENT_LLM_BASE_URL
  KERNEL_AGENT_LLM_MODEL
  KERNEL_AGENT_LLM_API_KEY

Examples:
  scripts/bootstrap_remote_env.sh
  scripts/bootstrap_remote_env.sh --skip-runtime-env
  KERNEL_AGENT_LLM_API_KEY=sk-... scripts/bootstrap_remote_env.sh --run-doctor
EOF
}

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/.." && pwd)"
python_bin="${PYTHON_BIN:-python3}"
venv_dir="${KERNEL_AGENT_VENV_DIR:-$repo_root/.venv}"
setup_runtime_env=1
run_doctor=0

while (($#)); do
  case "$1" in
    --skip-runtime-env)
      setup_runtime_env=0
      ;;
    --run-doctor)
      run_doctor=1
      ;;
    --python)
      shift
      if (($# == 0)); then
        echo "--python requires a value" >&2
        exit 1
      fi
      python_bin="$1"
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
  shift
done

if ! command -v "$python_bin" >/dev/null 2>&1; then
  echo "Python executable not found: $python_bin" >&2
  exit 1
fi

echo "[bootstrap] repo_root=$repo_root"
echo "[bootstrap] python=$python_bin"
echo "[bootstrap] venv=$venv_dir"

"$python_bin" -m venv "$venv_dir"
"$venv_dir/bin/python" -m pip install --upgrade pip setuptools wheel
"$venv_dir/bin/pip" install -r "$repo_root/requirements.txt"

if [[ "$setup_runtime_env" -eq 1 ]]; then
  runtime_env_args=()
  if [[ -n "${KERNEL_AGENT_LLM_API_KEY:-}" ]] || [[ ! -t 0 ]]; then
    runtime_env_args+=(--non-interactive)
  fi
  "$repo_root/scripts/setup_kernel_agent_runtime_env.sh" "${runtime_env_args[@]}"
fi

echo "[bootstrap] environment ready"
echo "[bootstrap] verify with:"
echo "  $venv_dir/bin/python -m kernel_agent.cli runtime-doctor --timeout-sec 30"

if [[ "$run_doctor" -eq 1 ]]; then
  "$venv_dir/bin/python" -m kernel_agent.cli runtime-doctor --timeout-sec 30
fi
