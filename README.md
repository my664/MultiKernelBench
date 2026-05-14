# KernelPilot

KernelPilot is an agentic kernel optimization harness built on top of the
MultiKernelBench benchmark corpus. It is designed for research on autonomous
GPU kernel generation, repair, optimization, measurement, and long-running
experiment management.

The benchmark side provides deterministic task contracts, references, backends,
correctness checks, and performance measurement. The agent side is responsible
for hypothesis formation, resource search, operator proposal, code generation,
reflection, and experience reuse.

## Project Status

The active route is the project LLM runtime plus the local harness:

- `kernel_agent.agent_runtime` calls an OpenAI-compatible LLM endpoint.
- `kernel_agent.runner` executes the per-round agent loop.
- `kernel_agent.task_optimizer` runs a single task across multiple optimization
  iterations with resume and rebenchmark support.
- `kernel_agent.campaign` manages long-running experiment queues, reports, and
  archives.

The older Codex executor path has been removed from the active runtime. Historical
design notes that mention Codex are kept under `docs/superpowers/` as archived
project history.

## Repository Layout

See [docs/project-structure.md](docs/project-structure.md) for the current file
classification.

High-level directories:

- `kernel_agent/` - agent loop, LLM runtime, optimization state, campaign runner.
- `task_manifests/` - task contracts and benchmark protocol metadata.
- `reference/` - reference task implementations grouped by operator family.
- `backends/` - hardware/backend execution adapters.
- `utils/` - shared evaluation and experience-store utilities.
- `tests/` - regression tests for the harness.
- `docs/` - architecture notes, historical specs, workspace metadata.
- `scripts/` - small setup and maintenance scripts.

Generated outputs live under `artifacts/`, `output/`, and local `state/`; these
are not part of the source tree.

## Runtime Setup

Configure the direct LLM runtime:

```bash
scripts/setup_kernel_agent_runtime_env.sh
```

For a fresh relay machine or GPU server, bootstrap everything in one pass:

```bash
scripts/bootstrap_remote_env.sh
```

The runtime config is stored at:

```text
~/.config/multikernelbench/kernel_agent.env
```

Check connectivity before running experiments:

```bash
.venv/bin/python -m kernel_agent.cli runtime-doctor --timeout-sec 30
```

Expected successful result:

```json
{"ok": true, "status": "ok"}
```

For the multi-machine workflow, see
[docs/remote-experiment-setup.md](docs/remote-experiment-setup.md).

## Run A Smoke Loop

```bash
.venv/bin/python -m kernel_agent.cli smoke \
  --task relu \
  --language cuda \
  --max-rounds 2
```

For Triton communication tasks:

```bash
.venv/bin/python -m kernel_agent.cli smoke \
  --task transpose_last_two_dims \
  --language triton \
  --max-rounds 2
```

## Optimize One Task

```bash
.venv/bin/python -m kernel_agent.cli optimize-task \
  --task local_sum_shard_pack \
  --language triton \
  --model llm \
  --objective optimize_latency \
  --max-iterations 5 \
  --rounds-per-iteration 3 \
  --run-state-path artifacts/runs/task_optimize/local_sum_shard_pack_triton/run_state.json
```

The task optimizer:

- resumes from a safe correct checkpoint when available;
- asks the agent loop for the next optimization step;
- evaluates correctness;
- runs repeated benchmark protocol;
- writes `run_state.json` and `task_optimize_summary.json`;
- stops on claim readiness, budget exhaustion, missing correct checkpoint, or
  repeated external provider failure.

## Run A Long Campaign

Create a campaign queue:

```bash
.venv/bin/python -m kernel_agent.cli campaign-init \
  --campaign-dir artifacts/campaigns/local_sum_campaign \
  --task local_sum_shard_pack \
  --language triton \
  --objective optimize_latency \
  --max-iterations 2 \
  --rounds-per-iteration 2
```

Run pending items:

```bash
.venv/bin/python -m kernel_agent.cli campaign-run \
  --campaign-dir artifacts/campaigns/local_sum_campaign \
  --max-items 1
```

Rebuild the campaign report:

```bash
.venv/bin/python -m kernel_agent.cli campaign-report \
  --campaign-dir artifacts/campaigns/local_sum_campaign
```

Campaign artifacts include:

- `campaign_manifest.json`
- `campaign_queue.json`
- `campaign_state.json`
- `campaign_report.json`
- `runs/<item_id>/run_state.json`
- `archive/completed/`
- `archive/failed/`

## Backend Setup

Install the project dependencies according to your target hardware. The original
benchmark supports CUDA GPUs, Triton kernels, and additional backend adapters.

For a fresh Python environment:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

Set hardware and backend configuration in `config.py`. For CUDA-based evaluation,
set `arch_list`. For AscendC evaluation, set `ascendc_device = ai_core-<soc_version>`.

## Credits

KernelPilot builds on the MultiKernelBench benchmark corpus and uses code derived
from KernelBench, licensed under the MIT License.
