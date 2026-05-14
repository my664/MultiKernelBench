from __future__ import annotations

from typing import Any


LOCAL_REDUCE_PACK_OPERATOR_IDS = {
    "triton_local_reduce_pack_single_program",
    "triton_local_reduce_pack_one_program_per_shard",
    "triton_local_reduce_pack_tiny_static_shape",
}
TRANSPOSE_OPERATOR_IDS = {
    "triton_transpose_layout_aware_mapping",
}
GENERIC_TRITON_OPTIMIZE_OPERATOR_IDS = {
    "memory_coalescing_rewrite",
    "triton_block_shape_mutation",
    "triton_num_warps_mutation",
    "shared_memory_tiling",
    "loop_unroll",
}
LOCAL_REDUCE_PACK_ALLOWED_OPERATOR_IDS = LOCAL_REDUCE_PACK_OPERATOR_IDS | {
    "triton_block_shape_mutation",
    "triton_num_warps_mutation",
    "rollback_and_mutate",
    "repair_compile_triton_comm",
    "repair_correctness_triton_comm",
}


def _normalize_str(value: Any) -> str:
    return str(value or "").strip()


def _strategy_contains(strategy: str | None, tokens: tuple[str, ...]) -> bool:
    strategy_key = _normalize_str(strategy).lower()
    return any(token in strategy_key for token in tokens)


def is_local_reduce_pack_task(
    *,
    task_name: str | None,
    task_family: str | None,
    language: str | None,
    strategy: str | None = None,
) -> bool:
    task_key = _normalize_str(task_name).lower()
    family = _normalize_str(task_family).lower()
    lang = _normalize_str(language).lower()
    return (
        lang == "triton"
        and family == "communication"
        and (
            task_key == "local_sum_shard_pack"
            or _strategy_contains(strategy, ("local_reduce_pack", "local_sum_shard_pack", "local reduce", "sum_shard"))
        )
    )


def is_transpose_task(
    *,
    task_name: str | None,
    task_family: str | None,
    language: str | None,
    strategy: str | None = None,
) -> bool:
    task_key = _normalize_str(task_name).lower()
    family = _normalize_str(task_family).lower()
    lang = _normalize_str(language).lower()
    return lang == "triton" and family == "communication" and (
        task_key == "transpose_last_two_dims" or _strategy_contains(strategy, ("transpose_last_two_dims",))
    )


def allowed_operator_ids_for_task(
    *,
    task_name: str | None,
    task_family: str | None = None,
    language: str | None = None,
    strategy: str | None = None,
) -> set[str] | None:
    if is_local_reduce_pack_task(task_name=task_name, task_family=task_family, language=language, strategy=strategy):
        return set(LOCAL_REDUCE_PACK_ALLOWED_OPERATOR_IDS)
    return None


def task_specific_default_operator_id(
    *,
    next_action: str | None,
    task_name: str | None = None,
    task_family: str | None = None,
    language: str | None = None,
    strategy: str | None = None,
) -> str | None:
    action = _normalize_str(next_action).lower()
    if action not in {"optimize", "rewrite"}:
        return None
    if is_transpose_task(task_name=task_name, task_family=task_family, language=language, strategy=strategy):
        return "triton_transpose_layout_aware_mapping"
    if is_local_reduce_pack_task(task_name=task_name, task_family=task_family, language=language, strategy=strategy):
        if _strategy_contains(strategy, ("one_program_per_shard", "per_shard")):
            return "triton_local_reduce_pack_one_program_per_shard"
        return "triton_local_reduce_pack_single_program"
    return None


def coerce_task_operator_id(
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
    normalized_operator_id = _normalize_str(operator_id)
    if is_transpose_task(task_name=task_name, task_family=task_family, language=language, strategy=strategy):
        if normalized_operator_id in TRANSPOSE_OPERATOR_IDS:
            return normalized_operator_id
        if normalized_operator_id and normalized_operator_id not in GENERIC_TRITON_OPTIMIZE_OPERATOR_IDS:
            return normalized_operator_id
        return task_specific_default_operator_id(
            next_action=next_action,
            task_name=task_name,
            task_family=task_family,
            language=language,
            strategy=strategy,
        )
    if is_local_reduce_pack_task(task_name=task_name, task_family=task_family, language=language, strategy=strategy):
        if normalized_operator_id in LOCAL_REDUCE_PACK_OPERATOR_IDS:
            return normalized_operator_id
        if normalized_operator_id and normalized_operator_id not in GENERIC_TRITON_OPTIMIZE_OPERATOR_IDS:
            return normalized_operator_id
        return task_specific_default_operator_id(
            next_action=next_action,
            task_name=task_name,
            task_family=task_family,
            language=language,
            strategy=strategy,
        )
    return operator_id
