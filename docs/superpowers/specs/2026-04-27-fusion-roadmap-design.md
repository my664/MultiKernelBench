# Fusion Roadmap Design

## Final Goal

The project target is a Codex-first system for distributed multi-operator fusion.
The agent should eventually generate and optimize tile-level fused operators where
local compute, layout movement, packing, dependency scheduling, and communication
are planned together instead of treated as isolated kernels.

The final target is not a single hard-coded fused kernel. It is an evolvable
agent loop that can start from primitives, learn from bench feedback, preserve
correct checkpoints, and progressively search larger fusion spaces.

## Stage Ladder

1. `primitive_correctness`: generate one correct primitive such as layout
   transform, elementwise compute, local reduce, tile load, or tile store.
2. `primitive_performance`: optimize a correct primitive while preserving the
   latest correct checkpoint.
3. `pattern_correctness`: compose primitives into small patterns such as
   compute plus pack, reduce plus pack, or pack plus activation.
4. `single_fused_operator`: fuse multiple local primitives into one operator.
5. `multi_operator_fusion`: cross an operator boundary and optimize the dataflow
   between neighboring operators.
6. `distributed_fused_operator`: include inter-GPU communication primitives and
   optimize tile-level compute/communication overlap.

## Current Scope

The current repository should stay in the first half of the ladder:

- existing CUDA/Triton tasks are treated as primitive or early single-fused tasks;
- Triton communication tasks are the first bridge from layout primitives to
  communication-facing pack and reduce patterns;
- the bench still owns correctness and performance measurement;
- the agent owns context use, candidate generation, repair, optimization, and
  rollback decisions.

## Agent Context Contract

Every task context should expose:

- `fusion_goal`: the final target and the stage ladder;
- `fusion_profile`: the current task's stage, primitive ids, and optimization
  objective;
- `contracts`: compact always-on contracts, currently `contracts.manifest` for
  the current smoke tier;
- `context_resources`: the grouped tools and stores the agent may query:
  `contracts`, `knowledge`, `experience`, and `state`.

This keeps the human-defined final goal stable while allowing Codex to decide
how to use available primitives and resources inside each run.

The default context should not inline the full primitive catalog or full
reference source. It should show the current stage, recommended primitive ids,
and resource map, then let the agent fetch details just in time through
`query_primitive_catalog` or `read_reference`. This keeps context small and
keeps the system closer to an experience-driven harness instead of a giant
hand-authored prompt.

`contracts`, `knowledge`, `experience`, and `state` are the canonical roles.
`contracts` are already-materialized hard constraints, while
`context_resources.contracts` tells the agent which contract tools can refresh
or expand them. `knowledge` covers public or task-semantic facts, `experience`
covers project-native lessons from previous runs, and `state` covers current
candidate lineage and rollback-safe checkpoints.

`reference` is task semantic knowledge and should be queried through
`context_resources.knowledge.task_reference` when behavior or correctness is
unclear. It should not be a separate third evidence class outside knowledge and
experience. `manifest` belongs to `contracts` and remains compact and always-on
because dtype, shape, tolerance, allowed libraries, and forbidden patterns define
the environment boundary.

Generation feedback should be materialized as a unified evidence packet, not as
a hand-authored prompt bundle. The runner may keep legacy top-level aliases for
compatibility, but the canonical structure passed to Codex is
`evidence_packet` with `task`, `contracts`, `knowledge`, `experience`, `state`,
`evaluation`, and `agent_trace`. The runner only transports and groups evidence;
Codex owns interpretation, resource use, and next-step reasoning.

The evidence packet is role-neutral. `critic`, `planner`, and `generator`
should all receive an `evidence_packet`; their role contracts decide which
parts they emphasize. Critic focuses on evaluation and failure facts, planner
focuses on trajectory, population, critic feedback, rollback, and resources,
and generator focuses on planner decision, contracts, retrieved knowledge,
experience, and seed candidate context. Snapshot-style arguments may remain for
backward compatibility, but they should not be the primary evidence contract.

The planner owns both the next action and the resource request plan. Its action
space includes `repair`, `rewrite`, `optimize`, `rollback_to_last_correct`,
`retry_generation`, and `stop`. When the planner needs more context, it emits
`resource_requests` with concrete tool calls. The runner validates and executes
those requests instead of asking a second retrieval prompt to make another
decision. This keeps planning and retrieval under one agent decision.

`optimize` is a first-class protocol, not only an action name. An optimization
step should carry `optimization_plan` with objective, primary metric, direction,
baseline candidate, rollback candidate, mutation intent, and acceptance
criteria. The default stage-one protocol optimizes `latency` against the best
correct candidate and requires correctness preservation before accepting a
performance change. After bench runs an optimization offspring, the runner
materializes `optimization_feedback` into the next evidence packet so the agent
can see whether the candidate was correct, whether it improved against
baseline, and which checkpoint is safe for rollback.

The experience store is layered. The first layer is `kind=raw_attempt`, a
lossless candidate-level record of what was tried: candidate lineage, fusion
stage, generation round, strategy, next action, mutation intent, source role,
code hash, status, compile/correctness/benchmark flags, and failure summary.
This is the stable evidence anchor for higher-level performance, failure,
bottleneck, and lesson records.

The second layer is `kind=performance`, a bench-fact record separated from
success/failure status. It stores candidate lineage, fusion stage, latency,
baseline latency, speedup, speedup delta, throughput, bandwidth, memory usage,
variance/std/p50/p90, hardware fingerprint, input shape, dtype, and benchmark
protocol when those facts are available. This gives planner and generator a
direct performance memory to compare against without mining metrics out of
raw attempt or success/failure metadata.

The failure-analysis layer is `kind=failure_analysis`, a critic-produced
attribution record separated from raw bench facts. It stores error type, error
message, failure stage, root-cause hypotheses, broken invariant, violated
contract, likely fix direction, and the critic role that produced it. Bench
still owns facts; critic owns attribution. This lets future planner/generator
steps retrieve not only "this failed" but "what invariant was probably broken
and how similar failures were repaired."

The store also persists optimization attempts as their own experience kind.
Stage one records `kind=optimization` with candidate lineage, baseline
candidate, rollback candidate, optimization plan, optimization feedback,
accepted/improved flags, rejection reason, primary metric, candidate metric,
baseline metric, mutation intent, optimization knobs, resource profile,
bottleneck profile, hardware scope, fusion stage, and primitive ids. This keeps
optimization memory separate from plain correctness success/failure records
while still allowing `query_experience` to return raw attempts, performance
records, failure analyses, successes, failures, lessons, optimization attempts,
optimization lessons, and store capabilities in one retrieved evidence bundle.

The store is schema-first but not data-fiction-first. If no optimization
attempts exist yet, `query_experience` should still expose
`experience_capabilities` so Codex knows which fields and tools are available,
but it must not invent successful attempts or lessons. `optimization_lesson`
records are written only after evidence exists, and they can connect a lesson to
supporting or contradicting optimization attempt ids. This leaves room for
future Bottleneck Experience and Lesson Experience without polluting public
knowledge or correctness records.

Each loop records explicit agent role status. `critic`, `planner`, and
`generator` expose an `agent_role` payload with role, backend, and invocation
status. The runner persists these under each history entry so a run can be
audited for the intended order: `critic`, `planner`, `resource_requests`,
`generator`, then `bench`. The initial round may use a bootstrap planner status,
but subsequent rounds should show Codex-backed critic/planner/generator roles
when the model is a Codex model.

Critic and planner roles are Codex-first. Heuristic rules remain only as
fallbacks for Codex errors or invalid planner output; they should not be used as
normal decision drafts. This keeps analysis and planning agent-led while
preserving a deterministic safety net for tests and failed model calls.

The agent loop also maintains an explicit `agent_trajectory`. This is not
long-term memory and is not a human-written prompt summary. It is a compact,
run-local state object built by the runner from objective, phase, task profile,
candidate lineage, last critic diagnosis, last planner decision, resource
requests, retrieval result, rollback checkpoint, and history length. The same
trajectory is passed to Codex critic and planner calls, and the generator sees
it inside `evidence_packet.agent_trace.trajectory`. This makes repeated Codex
role calls act on one shared task trajectory instead of behaving like unrelated
LLM function calls.

Role contracts are centralized in `kernel_agent/role_contracts.py`. `critic`
means explain the past, `planner` means decide the future, and `generator`
means produce the next candidate. Prompt payloads should include the relevant
`role_contract` instead of re-defining role purpose, allowed actions, resource
tools, and `must_not` boundaries inside each Codex wrapper. The runner may
sequence roles, but it should not duplicate their semantic contracts.

## Primitive Catalog Contract

Each primitive record should include:

- `primitive_id`
- `kind`
- `description`
- `optimization_knobs`
- `communication`
- `stages`

The catalog is public structural knowledge, not generated experiment memory.
It tells the agent what building blocks exist; it does not tell the agent which
past candidate won.

## Near-Term Path

The next implementation steps are:

1. keep extending primitive profiles for real Triton tasks;
2. let the runner pass fusion context into Codex generation and planning;
3. add primitive/pattern performance profiling once correctness is stable;
4. introduce explicit multi-operator task specs only after local fused patterns
   are reliable.
