from __future__ import annotations

from copy import deepcopy
from typing import Any

from kernel_agent.task_operator_policy import (
    LOCAL_REDUCE_PACK_OPERATOR_IDS,
    coerce_task_operator_id,
    task_specific_default_operator_id,
)


VARIATION_OPERATOR_SCHEMA_VERSION = "variation_operator_v1"
VARIATION_OPERATOR_APPLICATION_SCHEMA_VERSION = "variation_operator_application_v1"
LOCAL_REDUCE_PACK_SEARCH_SPACE = [
    {
        "operator_id": "triton_local_reduce_pack_single_program",
        "operator_params": {
            "block_b": 4,
            "block_s": 8,
            "block_w": 16,
            "num_warps": 1,
            "num_stages": 3,
            "program_mapping": "single_program_full_tensor",
            "search_step": 0,
        },
    },
    {
        "operator_id": "triton_local_reduce_pack_one_program_per_shard",
        "operator_params": {
            "block_b": 4,
            "block_w": 16,
            "num_warps": 1,
            "num_stages": 3,
            "program_mapping": "one_program_per_shard",
            "search_step": 1,
        },
    },
    {
        "operator_id": "triton_local_reduce_pack_one_program_per_shard",
        "operator_params": {
            "block_b": 4,
            "block_w": 16,
            "num_warps": 2,
            "num_stages": 3,
            "program_mapping": "one_program_per_shard",
            "search_step": 2,
        },
    },
    {
        "operator_id": "triton_local_reduce_pack_one_program_per_shard",
        "operator_params": {
            "block_b": 4,
            "block_w": 16,
            "num_warps": 1,
            "num_stages": 2,
            "program_mapping": "one_program_per_shard",
            "search_step": 3,
        },
    },
    {
        "operator_id": "triton_local_reduce_pack_one_program_per_shard",
        "operator_params": {
            "block_b": 4,
            "block_w": 16,
            "num_warps": 2,
            "num_stages": 2,
            "program_mapping": "one_program_per_shard",
            "search_step": 4,
        },
    },
    {
        "operator_id": "triton_local_reduce_pack_single_program",
        "operator_params": {
            "block_b": 4,
            "block_s": 8,
            "block_w": 16,
            "num_warps": 2,
            "num_stages": 3,
            "program_mapping": "single_program_full_tensor",
            "search_step": 5,
        },
    },
    {
        "operator_id": "triton_local_reduce_pack_tiny_static_shape",
        "operator_params": {
            "block_b": 4,
            "block_s": 8,
            "block_w": 16,
            "num_warps": 1,
            "num_stages": 2,
            "program_mapping": "tiny_static_shape_specialized",
            "specialize_static_shape": True,
            "precompute_output_offsets": True,
            "search_step": 6,
        },
    },
]
_VARIATION_OPERATOR_REGISTRY: dict[str, dict[str, Any]] = {
    "generate_initial_candidate": {
        "schema_version": VARIATION_OPERATOR_SCHEMA_VERSION,
        "operator_id": "generate_initial_candidate",
        "operator_type": "bootstrap",
        "display_name": "Generate Initial Candidate",
        "purpose": "Create the first kernel candidate from the task contract and baseline context.",
        "summary": "Bootstrap a candidate from task semantics and manifest constraints.",
        "compatible_actions": ["generate"],
        "task_families": ["all"],
        "language_scopes": ["cuda", "triton", "all"],
        "required_inputs": ["task_context", "evidence_packet"],
        "default_params": {},
        "operator_params_schema": {},
        "expected_effect": "produce a compilable starting point",
        "risk_level": "low",
        "failure_modes": ["missed contract", "underfit baseline"],
    },
    "repair_compile_native_cuda": {
        "schema_version": VARIATION_OPERATOR_SCHEMA_VERSION,
        "operator_id": "repair_compile_native_cuda",
        "operator_type": "repair",
        "display_name": "Repair Native CUDA Compile Error",
        "purpose": "Fix compile failures in native CUDA kernels.",
        "summary": "Apply a targeted repair to restore CUDA compilation.",
        "compatible_actions": ["repair"],
        "task_families": ["all"],
        "language_scopes": ["cuda"],
        "required_inputs": ["critic_feedback", "evidence_packet"],
        "default_params": {"repair_scope": "compile"},
        "operator_params_schema": {"repair_scope": "compile"},
        "expected_effect": "restore compilation without broad code churn",
        "risk_level": "medium",
        "failure_modes": ["introduced syntax error", "overbroad rewrite"],
    },
    "repair_correctness_native_cuda": {
        "schema_version": VARIATION_OPERATOR_SCHEMA_VERSION,
        "operator_id": "repair_correctness_native_cuda",
        "operator_type": "repair",
        "display_name": "Repair Native CUDA Correctness Error",
        "purpose": "Fix correctness regressions in native CUDA kernels.",
        "summary": "Apply a targeted repair to restore correctness.",
        "compatible_actions": ["repair"],
        "task_families": ["all"],
        "language_scopes": ["cuda"],
        "required_inputs": ["critic_feedback", "evidence_packet"],
        "default_params": {"repair_scope": "correctness"},
        "operator_params_schema": {"repair_scope": "correctness"},
        "expected_effect": "restore correctness while preserving the benchmark path",
        "risk_level": "medium",
        "failure_modes": ["semantic drift", "overfitted patch"],
    },
    "repair_compile_triton_comm": {
        "schema_version": VARIATION_OPERATOR_SCHEMA_VERSION,
        "operator_id": "repair_compile_triton_comm",
        "operator_type": "repair",
        "display_name": "Repair Triton Communication Compile Error",
        "purpose": "Fix Triton communication kernels that fail to compile.",
        "summary": "Apply a communication-specific Triton compile repair.",
        "compatible_actions": ["repair"],
        "task_families": ["communication"],
        "language_scopes": ["triton"],
        "required_inputs": ["critic_feedback", "evidence_packet"],
        "default_params": {"repair_scope": "compile", "task_family": "communication"},
        "operator_params_schema": {"repair_scope": "compile", "task_family": "communication"},
        "expected_effect": "restore Triton compilation with communication layout preserved",
        "risk_level": "medium",
        "failure_modes": ["wrong warp mapping", "bad layout rewrite"],
    },
    "repair_correctness_triton_comm": {
        "schema_version": VARIATION_OPERATOR_SCHEMA_VERSION,
        "operator_id": "repair_correctness_triton_comm",
        "operator_type": "repair",
        "display_name": "Repair Triton Communication Correctness Error",
        "purpose": "Fix correctness regressions in Triton communication kernels.",
        "summary": "Apply a communication-specific Triton correctness repair.",
        "compatible_actions": ["repair"],
        "task_families": ["communication"],
        "language_scopes": ["triton"],
        "required_inputs": ["critic_feedback", "evidence_packet"],
        "default_params": {"repair_scope": "correctness", "task_family": "communication"},
        "operator_params_schema": {"repair_scope": "correctness", "task_family": "communication"},
        "expected_effect": "restore correctness while keeping Triton structure intact",
        "risk_level": "medium",
        "failure_modes": ["incorrect masking", "layout mismatch"],
    },
    "vectorized_load_store": {
        "schema_version": VARIATION_OPERATOR_SCHEMA_VERSION,
        "operator_id": "vectorized_load_store",
        "operator_type": "optimize",
        "display_name": "Vectorized Load/Store",
        "purpose": "Increase memory throughput by using vectorized accesses.",
        "summary": "Mutate memory access width and local staging to improve throughput.",
        "compatible_actions": ["optimize", "rewrite"],
        "task_families": ["activation", "attention", "all"],
        "language_scopes": ["cuda", "all"],
        "required_inputs": ["optimization_plan", "evidence_packet"],
        "default_params": {"vector_width": 4},
        "operator_params_schema": {"vector_width": 4},
        "expected_effect": "reduce memory transaction count and latency",
        "risk_level": "medium",
        "failure_modes": ["unaligned access", "register pressure"],
    },
    "memory_coalescing_rewrite": {
        "schema_version": VARIATION_OPERATOR_SCHEMA_VERSION,
        "operator_id": "memory_coalescing_rewrite",
        "operator_type": "optimize",
        "display_name": "Memory Coalescing Rewrite",
        "purpose": "Improve global memory coalescing and reduce redundant loads.",
        "summary": "Rewrite access patterns to coalesce memory traffic.",
        "compatible_actions": ["optimize", "rewrite"],
        "task_families": ["all"],
        "language_scopes": ["cuda", "triton", "all"],
        "required_inputs": ["optimization_plan", "evidence_packet"],
        "default_params": {},
        "operator_params_schema": {},
        "expected_effect": "reduce latency and bandwidth waste",
        "risk_level": "medium",
        "failure_modes": ["layout mismatch", "indexing bug"],
    },
    "shared_memory_tiling": {
        "schema_version": VARIATION_OPERATOR_SCHEMA_VERSION,
        "operator_id": "shared_memory_tiling",
        "operator_type": "optimize",
        "display_name": "Shared Memory Tiling",
        "purpose": "Stage reuse-heavy data in shared memory before compute.",
        "summary": "Introduce shared-memory staging to increase reuse.",
        "compatible_actions": ["optimize", "rewrite"],
        "task_families": ["activation", "attention", "communication", "all"],
        "language_scopes": ["cuda", "all"],
        "required_inputs": ["optimization_plan", "evidence_packet"],
        "default_params": {"tile_reuse": True},
        "operator_params_schema": {"tile_reuse": True},
        "expected_effect": "improve reuse and lower effective latency",
        "risk_level": "high",
        "failure_modes": ["bank conflict", "occupancy regression"],
    },
    "loop_unroll": {
        "schema_version": VARIATION_OPERATOR_SCHEMA_VERSION,
        "operator_id": "loop_unroll",
        "operator_type": "optimize",
        "display_name": "Loop Unroll",
        "purpose": "Reduce loop overhead when the kernel shape is stable.",
        "summary": "Unroll hot loops and simplify repeated arithmetic.",
        "compatible_actions": ["optimize", "rewrite"],
        "task_families": ["all"],
        "language_scopes": ["cuda", "triton", "all"],
        "required_inputs": ["optimization_plan", "evidence_packet"],
        "default_params": {"unroll_factor": 2},
        "operator_params_schema": {"unroll_factor": 2},
        "expected_effect": "lower control overhead and improve instruction throughput",
        "risk_level": "medium",
        "failure_modes": ["code size growth", "register pressure"],
    },
    "triton_block_shape_mutation": {
        "schema_version": VARIATION_OPERATOR_SCHEMA_VERSION,
        "operator_id": "triton_block_shape_mutation",
        "operator_type": "optimize",
        "display_name": "Triton Block Shape Mutation",
        "purpose": "Change Triton block/tile shape for communication-heavy kernels.",
        "summary": "Mutate block dimensions and related launch parameters for Triton communication kernels.",
        "compatible_actions": ["optimize", "rewrite"],
        "task_families": ["communication"],
        "language_scopes": ["triton"],
        "required_inputs": ["optimization_plan", "evidence_packet"],
        "default_params": {"block_m": 32, "block_n": 64, "num_warps": 4},
        "operator_params_schema": {"block_m": 32, "block_n": 64, "num_warps": 4},
        "expected_effect": "improve layout efficiency and latency",
        "risk_level": "medium",
        "failure_modes": ["shape mismatch", "underutilized warps"],
    },
    "triton_local_reduce_pack_single_program": {
        "schema_version": VARIATION_OPERATOR_SCHEMA_VERSION,
        "operator_id": "triton_local_reduce_pack_single_program",
        "operator_type": "optimize",
        "display_name": "Triton Local Reduce Pack Single Program",
        "purpose": "Specialize tiny local sum+pack workloads into one compact Triton program shape.",
        "summary": "Use one Triton program to reduce width and store the [shards, batch] packed output for static tiny shapes.",
        "compatible_actions": ["optimize", "rewrite"],
        "task_families": ["communication"],
        "language_scopes": ["triton"],
        "required_inputs": ["optimization_plan", "target_contract", "parent_candidate_code"],
        "default_params": {
            "block_b": 4,
            "block_s": 8,
            "block_w": 16,
            "num_warps": 1,
            "num_stages": 3,
            "program_mapping": "single_program_full_tensor",
        },
        "operator_params_schema": {
            "block_b": 4,
            "block_s": 8,
            "block_w": 16,
            "num_warps": [1, 2, 4],
            "num_stages": [2, 3, 4],
            "program_mapping": "single_program_full_tensor",
        },
        "expected_effect": "reduce launch-body complexity and avoid over-parallelizing a tiny local reduction",
        "risk_level": "medium",
        "failure_modes": ["underutilization", "mask overhead", "register pressure"],
    },
    "triton_local_reduce_pack_one_program_per_shard": {
        "schema_version": VARIATION_OPERATOR_SCHEMA_VERSION,
        "operator_id": "triton_local_reduce_pack_one_program_per_shard",
        "operator_type": "optimize",
        "display_name": "Triton Local Reduce Pack Per Shard",
        "purpose": "Split tiny local sum+pack work into one Triton program per shard.",
        "summary": "Map each program to one shard, reduce width across all batches, and store contiguous out[shard, batch].",
        "compatible_actions": ["optimize", "rewrite"],
        "task_families": ["communication"],
        "language_scopes": ["triton"],
        "required_inputs": ["optimization_plan", "target_contract", "parent_candidate_code"],
        "default_params": {
            "block_b": 4,
            "block_w": 16,
            "num_warps": 1,
            "num_stages": 3,
            "program_mapping": "one_program_per_shard",
        },
        "operator_params_schema": {
            "block_b": 4,
            "block_w": 16,
            "num_warps": [1, 2, 4],
            "num_stages": [2, 3, 4],
            "program_mapping": "one_program_per_shard",
        },
        "expected_effect": "reduce per-program register pressure while preserving coalesced packed stores",
        "risk_level": "medium",
        "failure_modes": ["too many tiny programs", "mask overhead", "layout mismatch"],
    },
    "triton_local_reduce_pack_tiny_static_shape": {
        "schema_version": VARIATION_OPERATOR_SCHEMA_VERSION,
        "operator_id": "triton_local_reduce_pack_tiny_static_shape",
        "operator_type": "optimize",
        "display_name": "Triton Local Reduce Pack Tiny Static Shape",
        "purpose": "Specialize local_sum_shard_pack for the fixed tiny [batch, shards, width] smoke shape.",
        "summary": "Use static shape constants, simple offsets, and a minimal Triton launch pattern for tiny reduce+pack workloads.",
        "compatible_actions": ["optimize", "rewrite"],
        "task_families": ["communication"],
        "language_scopes": ["triton"],
        "required_inputs": ["optimization_plan", "target_contract", "parent_candidate_code", "performance_profile"],
        "default_params": {
            "block_b": 4,
            "block_s": 8,
            "block_w": 16,
            "num_warps": 1,
            "num_stages": 2,
            "program_mapping": "tiny_static_shape_specialized",
            "specialize_static_shape": True,
            "precompute_output_offsets": True,
        },
        "operator_params_schema": {
            "block_b": 4,
            "block_s": 8,
            "block_w": 16,
            "num_warps": [1, 2],
            "num_stages": [2, 3],
            "program_mapping": "tiny_static_shape_specialized",
            "specialize_static_shape": True,
            "precompute_output_offsets": True,
        },
        "expected_effect": "reduce index arithmetic and tiny-shape launch-body overhead after generic mappings fail to improve",
        "risk_level": "medium",
        "failure_modes": ["overfit static smoke shape", "underutilization", "incorrect output offset"],
    },
    "triton_transpose_layout_aware_mapping": {
        "schema_version": VARIATION_OPERATOR_SCHEMA_VERSION,
        "operator_id": "triton_transpose_layout_aware_mapping",
        "operator_type": "optimize",
        "display_name": "Triton Transpose Layout-Aware Mapping",
        "purpose": "Optimize transpose_last_two_dims with an output-tile mapping that preserves layout semantics.",
        "summary": "Map programs to output tiles, use coalesced tile loads/stores where possible, and keep boundary masks explicit.",
        "compatible_actions": ["optimize", "rewrite"],
        "task_families": ["communication"],
        "language_scopes": ["triton"],
        "required_inputs": ["optimization_plan", "target_contract", "parent_candidate_code", "performance_profile"],
        "default_params": {
            "tile_m": 16,
            "tile_n": 16,
            "num_warps": 4,
            "num_stages": 3,
            "program_mapping": "one_program_per_output_tile",
            "boundary_check": "mask_output_tile",
            "vectorized_load": True,
        },
        "operator_params_schema": {
            "tile_m": [8, 16, 32],
            "tile_n": [8, 16, 32],
            "num_warps": [1, 2, 4],
            "num_stages": [2, 3, 4],
            "program_mapping": "one_program_per_output_tile",
            "boundary_check": "mask_output_tile",
            "vectorized_load": True,
        },
        "expected_effect": "improve coalesced access and reduce layout-index overhead for transpose kernels",
        "risk_level": "medium",
        "failure_modes": ["layout mismatch", "wrong boundary mask", "non-coalesced tile mapping"],
    },
    "triton_num_warps_mutation": {
        "schema_version": VARIATION_OPERATOR_SCHEMA_VERSION,
        "operator_id": "triton_num_warps_mutation",
        "operator_type": "optimize",
        "display_name": "Triton Num Warps Mutation",
        "purpose": "Adjust Triton warp count for the current communication shape.",
        "summary": "Mutate num_warps and small launch shape parameters.",
        "compatible_actions": ["optimize", "rewrite"],
        "task_families": ["communication"],
        "language_scopes": ["triton"],
        "required_inputs": ["optimization_plan", "evidence_packet"],
        "default_params": {"num_warps": 4},
        "operator_params_schema": {"num_warps": 4},
        "expected_effect": "tune occupancy and scheduling for Triton kernels",
        "risk_level": "medium",
        "failure_modes": ["occupancy regression", "kernel launch mismatch"],
    },
    "rollback_and_mutate": {
        "schema_version": VARIATION_OPERATOR_SCHEMA_VERSION,
        "operator_id": "rollback_and_mutate",
        "operator_type": "rollback",
        "display_name": "Rollback and Mutate",
        "purpose": "Restore the last correct checkpoint and mutate from it.",
        "summary": "Rollback to a correct checkpoint before applying a new mutation.",
        "compatible_actions": ["rollback_to_last_correct"],
        "task_families": ["all"],
        "language_scopes": ["cuda", "triton", "all"],
        "required_inputs": ["optimization_plan", "evidence_packet"],
        "default_params": {},
        "operator_params_schema": {},
        "expected_effect": "restart mutation from a safe correct baseline",
        "risk_level": "low",
        "failure_modes": ["stale baseline", "wrong checkpoint"],
    },
}


def _normalize_str(value: Any) -> str:
    return str(value or "").strip()


def _clone_spec(spec: dict[str, Any]) -> dict[str, Any]:
    cloned = deepcopy(spec)
    if "allowed_actions" not in cloned and "compatible_actions" in cloned:
        cloned["allowed_actions"] = list(cloned["compatible_actions"])
    if "compatible_actions" not in cloned and "allowed_actions" in cloned:
        cloned["compatible_actions"] = list(cloned["allowed_actions"])
    return cloned


def _local_reduce_pack_search_index(operator_id: str | None, operator_params: dict[str, Any] | None) -> int | None:
    operator_key = _normalize_str(operator_id)
    params = operator_params if isinstance(operator_params, dict) else {}
    explicit_step = params.get("search_step")
    if isinstance(explicit_step, int) and 0 <= explicit_step < len(LOCAL_REDUCE_PACK_SEARCH_SPACE):
        step = LOCAL_REDUCE_PACK_SEARCH_SPACE[explicit_step]
        if step["operator_id"] == operator_key:
            return explicit_step
    for index, step in enumerate(LOCAL_REDUCE_PACK_SEARCH_SPACE):
        expected = step["operator_params"]
        if step["operator_id"] != operator_key:
            continue
        if expected.get("program_mapping") != params.get("program_mapping"):
            continue
        if expected.get("num_warps") != params.get("num_warps"):
            continue
        if expected.get("num_stages") != params.get("num_stages"):
            continue
        return index
    return None


def _compact_benchmark_summary(summary: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(summary, dict):
        return {}
    keys = (
        "candidate_id",
        "claim_readiness",
        "stable_measurement_ready",
        "performance_claim_ready",
        "performance_claim_reasons",
        "speedup_mean",
        "speedup_median",
        "latency_mean",
        "latency_median",
        "coefficient_of_variation",
        "latency_spread_ratio",
        "stability_reasons",
    )
    return {key: deepcopy(summary[key]) for key in keys if key in summary}


def _local_reduce_pack_search_reason(
    *,
    previous_index: int | None,
    next_index: int,
    repeated_benchmark_summary: dict[str, Any] | None,
    previous_operator_id: str | None,
    avoid_repeating: list[str] | None = None,
    workload_signal: dict[str, Any] | None = None,
) -> str:
    avoid_set = {str(item) for item in (avoid_repeating or [])}
    signal = workload_signal if isinstance(workload_signal, dict) else {}
    if (
        signal.get("workload_scale") == "tiny"
        and signal.get("launch_overhead_sensitive") is True
        and next_index == len(LOCAL_REDUCE_PACK_SEARCH_SPACE) - 1
        and previous_index is not None
        and previous_index < next_index
    ):
        return "tiny_workload_jump_to_static_shape"
    if previous_index is not None and next_index > previous_index and (
        previous_operator_id in avoid_set or "performance_not_improved" in avoid_set
    ):
        return "lesson_avoid_repeat_advance_search"
    if not isinstance(repeated_benchmark_summary, dict) or not repeated_benchmark_summary:
        return "missing_benchmark_start_search"
    if repeated_benchmark_summary.get("performance_claim_ready") is True:
        return "performance_claim_ready_hold_operator"
    if repeated_benchmark_summary.get("stable_measurement_ready") is not True:
        return "measurement_not_stable_retry_same_operator"
    if previous_index is not None and next_index <= previous_index:
        return "stable_not_improved_search_space_exhausted"
    next_operator_id = LOCAL_REDUCE_PACK_SEARCH_SPACE[next_index]["operator_id"]
    if next_operator_id == "triton_local_reduce_pack_tiny_static_shape":
        return "stable_not_improved_try_tiny_static_shape"
    if previous_operator_id == "triton_local_reduce_pack_single_program" and next_operator_id == "triton_local_reduce_pack_one_program_per_shard":
        return "stable_not_improved_switch_program_mapping"
    return "stable_not_improved_sweep_params"


def _next_local_reduce_pack_search_index(
    *,
    previous_index: int | None,
    repeated_benchmark_summary: dict[str, Any] | None,
    avoid_repeating: list[str] | None = None,
    workload_signal: dict[str, Any] | None = None,
) -> int:
    if previous_index is None:
        return 0
    signal = workload_signal if isinstance(workload_signal, dict) else {}
    if (
        previous_index >= 3
        and previous_index < len(LOCAL_REDUCE_PACK_SEARCH_SPACE) - 1
        and signal.get("workload_scale") == "tiny"
        and signal.get("launch_overhead_sensitive") is True
        and (
            not isinstance(repeated_benchmark_summary, dict)
            or repeated_benchmark_summary.get("performance_claim_ready") is not True
        )
    ):
        return len(LOCAL_REDUCE_PACK_SEARCH_SPACE) - 1
    avoid_set = {str(item) for item in (avoid_repeating or [])}
    if "performance_not_improved" in avoid_set or any(
        LOCAL_REDUCE_PACK_SEARCH_SPACE[previous_index]["operator_id"] == item for item in avoid_set
    ):
        return min(previous_index + 1, len(LOCAL_REDUCE_PACK_SEARCH_SPACE) - 1)
    if not isinstance(repeated_benchmark_summary, dict) or not repeated_benchmark_summary:
        return previous_index
    if repeated_benchmark_summary.get("performance_claim_ready") is True:
        return previous_index
    if repeated_benchmark_summary.get("stable_measurement_ready") is not True:
        return previous_index
    return min(previous_index + 1, len(LOCAL_REDUCE_PACK_SEARCH_SPACE) - 1)


def list_variation_operator_specs() -> list[dict[str, Any]]:
    return [_clone_spec(_VARIATION_OPERATOR_REGISTRY[key]) for key in sorted(_VARIATION_OPERATOR_REGISTRY)]


def get_variation_operator(operator_id: str) -> dict[str, Any]:
    key = _normalize_str(operator_id)
    try:
        return _clone_spec(_VARIATION_OPERATOR_REGISTRY[key])
    except KeyError as exc:
        raise ValueError(f"Unknown variation operator: {operator_id}") from exc


def select_default_variation_operator_id(
    *,
    next_action: str | None,
    task_name: str | None = None,
    task_family: str | None = None,
    language: str | None = None,
    strategy: str | None = None,
    error_type: str | None = None,
) -> str:
    action = _normalize_str(next_action).lower()
    family = _normalize_str(task_family).lower()
    lang = _normalize_str(language).lower()
    strategy_name = _normalize_str(strategy).lower()
    error_name = _normalize_str(error_type).lower()

    if action == "repair":
        if lang == "triton" and family == "communication":
            if error_name == "compile_error" or "compile" in strategy_name:
                return "repair_compile_triton_comm"
            return "repair_correctness_triton_comm"
        if error_name == "compile_error" or "compile" in strategy_name:
            return "repair_compile_native_cuda"
        return "repair_correctness_native_cuda"

    if action == "rollback_to_last_correct":
        return "rollback_and_mutate"

    if action in {"optimize", "rewrite"}:
        task_operator_id = task_specific_default_operator_id(
            next_action=next_action,
            task_name=task_name,
            task_family=task_family,
            language=language,
            strategy=strategy,
        )
        if task_operator_id:
            return task_operator_id
        if lang == "triton" and family == "communication":
            return "triton_block_shape_mutation" if any(token in strategy_name for token in ("layout", "pack", "block")) else "triton_num_warps_mutation"
        if any(token in strategy_name for token in ("vector", "load", "store", "memory", "elementwise")):
            return "vectorized_load_store"
        if family in {"activation", "attention"}:
            return "shared_memory_tiling"
        return "memory_coalescing_rewrite"

    if action == "generate":
        return "generate_initial_candidate"

    return "memory_coalescing_rewrite"


def coerce_task_specific_operator_id(
    operator_id: str | None,
    *,
    next_action: str | None,
    task_name: str | None = None,
    task_family: str | None = None,
    language: str | None = None,
    strategy: str | None = None,
) -> str | None:
    action = _normalize_str(next_action).lower()
    if action not in {"optimize", "rewrite"}:
        return operator_id
    resolved = coerce_task_operator_id(
        operator_id,
        next_action=next_action,
        task_name=task_name,
        task_family=task_family,
        language=language,
        strategy=strategy,
    )
    return resolved


def normalize_operator_application(
    application: dict[str, Any] | None = None,
    *,
    operator_id: str | None = None,
    next_action: str | None = None,
    task_name: str | None = None,
    task_family: str | None = None,
    language: str | None = None,
    strategy: str | None = None,
    error_type: str | None = None,
    target_candidate_ids: list[str] | None = None,
    parent_candidate_id: str | None = None,
    baseline_candidate_id: str | None = None,
    operator_params: dict[str, Any] | None = None,
    expected_effect: str | None = None,
    risk_level: str | None = None,
) -> dict[str, Any]:
    payload = deepcopy(application) if isinstance(application, dict) else {}
    resolved_operator_id = _normalize_str(
        operator_id
        or payload.get("operator_id")
        or payload.get("variation_operator_id")
        or select_default_variation_operator_id(
            next_action=next_action or payload.get("next_action"),
            task_name=task_name or payload.get("task_name"),
            task_family=task_family or payload.get("task_family"),
            language=language or payload.get("language"),
            strategy=strategy or payload.get("strategy"),
            error_type=error_type or payload.get("error_type"),
        )
    )
    resolved_operator_id = _normalize_str(
        coerce_task_specific_operator_id(
            resolved_operator_id,
            next_action=next_action or payload.get("next_action"),
            task_name=task_name or payload.get("task_name"),
            task_family=task_family or payload.get("task_family"),
            language=language or payload.get("language"),
            strategy=strategy or payload.get("strategy"),
        )
    )
    variation_operator = get_variation_operator(resolved_operator_id)
    resolved_operator_params = deepcopy(operator_params) if isinstance(operator_params, dict) else {}
    if not resolved_operator_params and isinstance(payload.get("operator_params"), dict):
        resolved_operator_params = deepcopy(payload["operator_params"])
    if not resolved_operator_params:
        resolved_operator_params = deepcopy(variation_operator.get("default_params") or {})

    resolved_target_candidate_ids = list(target_candidate_ids or payload.get("target_candidate_ids") or payload.get("seed_candidate_ids") or [])
    if not resolved_target_candidate_ids and baseline_candidate_id:
        resolved_target_candidate_ids = [str(baseline_candidate_id)]

    application_payload = {
        "schema_version": VARIATION_OPERATOR_APPLICATION_SCHEMA_VERSION,
        "operator_id": resolved_operator_id,
        "operator_type": variation_operator.get("operator_type"),
        "variation_operator": variation_operator,
        "allowed_actions": list(variation_operator.get("allowed_actions") or variation_operator.get("compatible_actions") or []),
        "operator_params": resolved_operator_params,
        "target_candidate_ids": resolved_target_candidate_ids,
        "parent_candidate_id": parent_candidate_id or payload.get("parent_candidate_id"),
        "baseline_candidate_id": baseline_candidate_id or payload.get("baseline_candidate_id"),
        "next_action": next_action or payload.get("next_action"),
        "task_name": task_name or payload.get("task_name"),
        "task_family": task_family or payload.get("task_family"),
        "language": language or payload.get("language"),
        "strategy": strategy or payload.get("strategy"),
        "expected_effect": expected_effect or payload.get("expected_effect") or variation_operator.get("expected_effect"),
        "risk_level": risk_level or payload.get("risk_level") or variation_operator.get("risk_level"),
        "status": payload.get("status") or "planned",
    }
    if isinstance(payload.get("notes"), list):
        application_payload["notes"] = deepcopy(payload["notes"])
    if isinstance(payload.get("operator_lineage"), dict):
        application_payload["operator_lineage"] = deepcopy(payload["operator_lineage"])
    return application_payload


def suggest_local_reduce_pack_operator_application(
    *,
    previous_operator_application: dict[str, Any] | None,
    repeated_benchmark_summary: dict[str, Any] | None,
    task_name: str,
    task_family: str,
    language: str,
    strategy: str,
    target_candidate_ids: list[str] | None = None,
    parent_candidate_id: str | None = None,
    baseline_candidate_id: str | None = None,
    avoid_repeating: list[str] | None = None,
    workload_signal: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Choose the next bounded search step for local_sum_shard_pack Triton optimization."""

    previous_payload = previous_operator_application if isinstance(previous_operator_application, dict) else {}
    previous_operator_id = _normalize_str(previous_payload.get("operator_id") or previous_payload.get("variation_operator_id"))
    previous_params = previous_payload.get("operator_params") if isinstance(previous_payload.get("operator_params"), dict) else {}
    previous_index = _local_reduce_pack_search_index(previous_operator_id, previous_params)
    next_index = _next_local_reduce_pack_search_index(
        previous_index=previous_index,
        repeated_benchmark_summary=repeated_benchmark_summary,
        avoid_repeating=avoid_repeating,
        workload_signal=workload_signal,
    )
    search_step = LOCAL_REDUCE_PACK_SEARCH_SPACE[next_index]
    operator_id = search_step["operator_id"]
    operator_params = deepcopy(search_step["operator_params"])
    compact_benchmark = _compact_benchmark_summary(repeated_benchmark_summary)
    search_reason = _local_reduce_pack_search_reason(
        previous_index=previous_index,
        next_index=next_index,
        repeated_benchmark_summary=repeated_benchmark_summary,
        previous_operator_id=previous_operator_id,
        avoid_repeating=avoid_repeating,
        workload_signal=workload_signal,
    )
    application = normalize_operator_application(
        None,
        operator_id=operator_id,
        next_action="optimize",
        task_name=task_name,
        task_family=task_family,
        language=language,
        strategy=strategy,
        target_candidate_ids=target_candidate_ids,
        parent_candidate_id=parent_candidate_id,
        baseline_candidate_id=baseline_candidate_id,
        operator_params=operator_params,
    )
    application["operator_lineage"] = {
        "previous_operator_id": previous_operator_id or None,
        "previous_operator_params": deepcopy(previous_params),
        "previous_search_step": previous_index,
        "search_step": next_index,
        "search_reason": search_reason,
        "previous_candidate_id": compact_benchmark.get("candidate_id"),
        "previous_speedup_mean": compact_benchmark.get("speedup_mean"),
        "previous_latency_mean": compact_benchmark.get("latency_mean"),
        "benchmark_summary": compact_benchmark,
        "avoid_repeating": list(avoid_repeating or []),
        "workload_signal": deepcopy(workload_signal) if isinstance(workload_signal, dict) else None,
    }
    application["notes"] = list(application.get("notes") or []) + [search_reason]
    return application
