# Tile Fusion Candidate Framework Design

## Goal

Upgrade KernelPilot from a code-centric candidate model to a tile-fusion
candidate model that can carry the full optimization lifecycle:

`tile_graph -> tile_community -> fusion_plan -> generated_implementation -> measurement -> lesson`

The first stage is an object-model upgrade. We keep the current runner,
selection, rollback, and benchmark flow compatible, while making room for
future agent-driven tile-level compute/communication fusion planning.

## Scope

This stage does not rewrite the planner or episode agent into a full tile-fusion
searcher. It introduces the new candidate shape, lifecycle fields, and summary
surfaces so the current harness can start storing tile-fusion state without
breaking legacy code-generation loops.

## Candidate Model

Every candidate remains a top-level lineage object with:

- `candidate_id`
- `parent_candidate_id`
- `generation_round`
- `status`
- `evaluation_summary`
- `checkpoint`
- `metadata`

The candidate payload is upgraded with these first-class fields:

- `candidate_kind`
- `lifecycle_stage`
- `tile_graph`
- `tile_community`
- `fusion_plan`
- `generated_implementation`
- `measurement`
- `lesson`

### Field semantics

`candidate_kind`

- Defaults to `tile_fusion_candidate`.
- Lets the harness distinguish the upgraded schema from older snapshots.

`lifecycle_stage`

- Identifies the furthest materialized stage for this candidate.
- First-stage default is `generated_implementation` when legacy code already
  exists at candidate creation time.

`tile_graph`

- Logical tile graph derived from manifest and semantic contract.
- First stage stores this as a structured placeholder object, not a full graph
  builder.

`tile_community`

- Graph-structure-based tile community metadata.
- Represents the community chosen for joint optimization, even if only as an
  empty placeholder in the first stage.

`fusion_plan`

- Holds tile/layout/buffer/overlap planning state.
- First stage provides the container and stable field boundary, not full planner
  semantics.

`generated_implementation`

- Stores materialized artifacts derived from the plan.
- Legacy top-level `code` remains for compatibility, but the canonical kernel
  code field becomes `generated_implementation.generated_kernel_code`.

`measurement`

- Stores evaluation and benchmark facts attached to the candidate.
- In this stage it is synchronized from the existing evaluation result.

`lesson`

- Stores per-candidate learning or reflection output.
- First stage initializes the object boundary so later planner/reflection work
  has a stable home.

## Compatibility rules

- Existing code paths may continue reading top-level `code`.
- New code should prefer `generated_implementation.generated_kernel_code`.
- `attach_evaluation` should update both `evaluation_summary` and the new
  `measurement` field.
- State serialization must preserve the new fields without special migration
  steps for fresh runs.

## Population Summary Changes

Population summaries should expose the upgraded framework in a lightweight way:

- `candidate_kinds`
- `lifecycle_stage_counts`

This gives planner, debugging, and report surfaces a cheap way to see whether a
population is still code-centric or already carrying tile-fusion structure.

## Initial implementation boundary

The first code slice will modify:

- `kernel_agent/candidate_store.py`
- `kernel_agent/population_view.py`
- `tests/test_kernel_agent_population_modules.py`

Optional follow-up slices can extend:

- `kernel_agent/candidate_export.py`
- runner summaries and persistence helpers
- planner and optimization feedback contracts

## Non-goals for this stage

- No full tile-graph builder from manifest yet.
- No automatic community discovery.
- No fusion-plan search semantics in planner or episode agent.
- No new benchmark protocol for overlap-specific measurement.

## Success criteria

- A new candidate is initialized as a `tile_fusion_candidate`.
- Legacy code generation still works without caller changes.
- Population summaries expose tile-fusion framework metadata.
- Existing population tests stay green after the schema upgrade.
