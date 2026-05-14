# Remote Experiment Setup

This repository is now set up so one machine can author code while another
machine or server can reproducibly pull and run experiments.

## Recommended Control Plane

Use Git as the single source of truth.

- Author code on the development machine.
- Push commits to the shared branch on `origin`.
- Pull the same branch on the relay machine or GPU server.
- Run experiments only on the GPU server.
- Treat `artifacts/` and `state/` on the GPU server as the source of experiment
  results.

Do not hand-edit code on both machines. That will break reproducibility.

## Clone And Bootstrap On The Other Machine

```bash
git clone https://github.com/my664/MultiKernelBench.git
cd MultiKernelBench
git checkout reproduce-multikernelbench
scripts/bootstrap_remote_env.sh
```

If the runtime env file is already managed separately:

```bash
scripts/bootstrap_remote_env.sh --skip-runtime-env
```

If you already have the API key in the shell environment:

```bash
KERNEL_AGENT_LLM_API_KEY=sk-... scripts/bootstrap_remote_env.sh --run-doctor
```

## Configure The Agent Runtime

The runtime config lives at:

```text
~/.config/multikernelbench/kernel_agent.env
```

Interactive setup:

```bash
scripts/setup_kernel_agent_runtime_env.sh
```

Non-interactive setup:

```bash
KERNEL_AGENT_LLM_BASE_URL=https://x.mkai.de5.net/v1 \
KERNEL_AGENT_LLM_MODEL=gpt-5.5 \
KERNEL_AGENT_LLM_API_KEY=sk-... \
scripts/setup_kernel_agent_runtime_env.sh --non-interactive
```

Verify the runtime:

```bash
.venv/bin/python -m kernel_agent.cli runtime-doctor --timeout-sec 30
```

## Pull Updates For New Experiments

On the machine that runs experiments:

```bash
cd MultiKernelBench
git fetch origin
git checkout reproduce-multikernelbench
git pull --ff-only origin reproduce-multikernelbench
```

## Suggested Server Workflow

Run long jobs inside `tmux` so the experiment survives disconnects:

```bash
tmux new -s kernelpilot
cd MultiKernelBench
.venv/bin/python -m kernel_agent.cli optimize-task \
  --task local_sum_shard_pack \
  --language triton \
  --model llm \
  --objective optimize_latency \
  --max-iterations 5 \
  --rounds-per-iteration 3
```

Results will accumulate under:

- `artifacts/`
- `state/`

Pull those files back for analysis instead of relying on screenshots or terminal
history.
