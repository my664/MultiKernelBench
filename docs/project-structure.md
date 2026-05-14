# KernelPilot Project Structure

This file is the source-tree map for the current KernelPilot project. It separates
source code, benchmark inputs, research notes, generated artifacts, and local
runtime state.

## Source Code

`kernel_agent/`

- `agent_runtime/` - OpenAI-compatible runtime, env loading, runtime doctor.
- `campaign/` - long-running experiment queue, orchestrator, policies, report,
  and archive logic.
- `runner.py` - per-round harness that executes agent decisions and evaluation.
- `task_optimizer.py` - single-task multi-iteration optimization loop.
- `llm_executor.py` - role-specific LLM calls for generator, critic, planner, and
  related agent actions.
- `optimization_episode_agent.py` and `optimization_explorer_agent.py` - agent
  actions for hypothesis-centered optimization search.
- `memory_reader.py`, `resource_search_session.py`, `reflection_lesson_agent.py`
  - resource and experience interaction agents.
- `optimization_hypothesis.py`, `operator_action.py`, `operator_ledger.py`,
  `lineage_state_machine.py`, `optimization_state_machine.py` - structured
  optimization state.
- `benchmark_protocol.py`, `basic_perception.py`, `target_contract.py` - task
  contracts, measurement protocol, and hardware/workload perception.

`utils/`

- Shared evaluation and experience-store helpers.

`backends/`

- Backend adapters for executing generated kernels.

`scripts/`

- Small operational scripts. Current runtime setup lives in
  `scripts/setup_kernel_agent_runtime_env.sh`.

## Benchmark Inputs

`task_manifests/`

- Task contracts, language boundaries, benchmark protocol metadata, and
  task-specific requirements.

`reference/`

- Reference implementations grouped by operator/task family.

`baselines/`, `prompt_generators/`, `prompts/`

- Baseline and prompt assets inherited from the benchmark corpus.

## Tests

`tests/`

- Regression tests for runtime, runner, task optimizer, campaign, memory,
  operator lineage, target contracts, and benchmark protocol.

## Documentation

`docs/`

- `project-structure.md` - this source-tree map.
- `superpowers/` - historical implementation specs and plans.
- `project-notes/` - archived project planning notes.
- `workspace-meta/` - archived agent/workspace metadata.

The active research notebook lives outside the repo in the user's Obsidian vault:

```text
C:\Users\86152\Documents\Obsidian Vault\...\Agent Project
```

## Generated Or Local State

These directories are not source:

- `artifacts/` - experiment outputs, run states, campaign outputs, experience
  artifacts.
- `output/` - generated benchmark outputs.
- `state/` - local Codex/project cache.
- `.venv/`, `__pycache__/`, `.pytest_cache/` - local Python/tooling state.

They are intentionally ignored by git.

## Naming Policy

The project display name is **KernelPilot**.

The repository directory and some historical docs may still use
`MultiKernelBench` because the benchmark corpus and prior code were derived from
that project. The Python package remains `kernel_agent` to avoid a disruptive
import rename.
