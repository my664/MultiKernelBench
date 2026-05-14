#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/setup_kernel_agent_runtime_env.sh [--non-interactive]

Environment overrides:
  KERNEL_AGENT_ENV_FILE
  KERNEL_AGENT_LLM_BASE_URL
  KERNEL_AGENT_LLM_MODEL
  KERNEL_AGENT_LLM_API_KEY

Examples:
  scripts/setup_kernel_agent_runtime_env.sh
  KERNEL_AGENT_LLM_API_KEY=sk-... scripts/setup_kernel_agent_runtime_env.sh --non-interactive
EOF
}

non_interactive=0
while (($#)); do
  case "$1" in
    --non-interactive)
      non_interactive=1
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

target="${KERNEL_AGENT_ENV_FILE:-$HOME/.config/multikernelbench/kernel_agent.env}"
mkdir -p "$(dirname "$target")"

default_base_url="${KERNEL_AGENT_LLM_BASE_URL:-https://x.mkai.de5.net/v1}"
default_model="${KERNEL_AGENT_LLM_MODEL:-gpt-5.5}"
default_api_key="${KERNEL_AGENT_LLM_API_KEY:-}"

if [[ "$non_interactive" -eq 0 ]]; then
  read -r -p "Base URL [$default_base_url]: " base_url
  base_url="${base_url:-$default_base_url}"

  read -r -p "Model [$default_model]: " model
  model="${model:-$default_model}"

  if [[ -n "$default_api_key" ]]; then
    read -r -s -p "API key [from env, press Enter to keep]: " api_key
    printf "\n"
    api_key="${api_key:-$default_api_key}"
  else
    read -r -s -p "API key: " api_key
    printf "\n"
  fi
else
  base_url="$default_base_url"
  model="$default_model"
  api_key="$default_api_key"
fi

if [[ -z "$api_key" ]]; then
  echo "API key is required" >&2
  exit 1
fi

umask 077
tmp="$(mktemp)"
{
  printf "KERNEL_AGENT_RUNTIME=direct_llm\n"
  printf "KERNEL_AGENT_LLM_BASE_URL=%q\n" "$base_url"
  printf "KERNEL_AGENT_LLM_MODEL=%q\n" "$model"
  printf "KERNEL_AGENT_LLM_API_KEY=%q\n" "$api_key"
} > "$tmp"
mv "$tmp" "$target"
chmod 600 "$target"

echo "Wrote $target"
echo "Permissions: $(stat -c '%a' "$target" 2>/dev/null || stat -f '%Lp' "$target")"
