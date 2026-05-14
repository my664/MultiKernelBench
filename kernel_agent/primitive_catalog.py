from __future__ import annotations

from copy import deepcopy
from typing import Any


FUSION_GOAL: dict[str, Any] = {
    "final_target": "distributed_multi_operator_fusion",
    "description": (
        "Generate and optimize distributed fused operators by progressing from "
        "primitive kernels to primitive patterns, single fused operators, "
        "multi-operator fusion, and finally tile-level distributed fusion."
    ),
    "stage_ladder": [
        "primitive_correctness",
        "primitive_performance",
        "pattern_correctness",
        "single_fused_operator",
        "multi_operator_fusion",
        "distributed_fused_operator",
    ],
}


PRIMITIVES: list[dict[str, Any]] = [
    {
        "primitive_id": "tile_load",
        "kind": "memory",
        "description": "Load one tile or shard chunk from global memory.",
        "optimization_knobs": ["tile_shape", "vector_width", "coalescing"],
        "communication": "none",
        "stages": ["primitive_correctness", "primitive_performance", "pattern_correctness", "single_fused_operator"],
    },
    {
        "primitive_id": "tile_store",
        "kind": "memory",
        "description": "Store one produced tile or packed shard chunk.",
        "optimization_knobs": ["tile_shape", "vector_width", "write_order"],
        "communication": "none",
        "stages": ["primitive_correctness", "primitive_performance", "pattern_correctness", "single_fused_operator"],
    },
    {
        "primitive_id": "layout_transform",
        "kind": "data_movement",
        "description": "Reindex or transpose local data before later compute or communication.",
        "optimization_knobs": ["axis_order", "tile_shape", "program_id_mapping"],
        "communication": "pre_communication_layout",
        "stages": ["primitive_correctness", "primitive_performance", "pattern_correctness"],
    },
    {
        "primitive_id": "layout_pack",
        "kind": "data_movement",
        "description": "Pack local data into shard-major or communication-friendly layout.",
        "optimization_knobs": ["pack_order", "shard_width", "vector_width"],
        "communication": "pre_communication_pack",
        "stages": ["pattern_correctness", "single_fused_operator", "multi_operator_fusion"],
    },
    {
        "primitive_id": "elementwise_compute",
        "kind": "compute",
        "description": "Apply local elementwise math such as scale, bias, activation, or clamp.",
        "optimization_knobs": ["fusion_position", "vector_width", "dtype"],
        "communication": "none",
        "stages": ["primitive_correctness", "pattern_correctness", "single_fused_operator", "multi_operator_fusion"],
    },
    {
        "primitive_id": "local_reduce",
        "kind": "compute",
        "description": "Reduce within a local tile or shard before packing or communication.",
        "optimization_knobs": ["reduction_axis", "tile_shape", "accumulator_dtype"],
        "communication": "pre_communication_reduce",
        "stages": ["primitive_correctness", "pattern_correctness", "single_fused_operator", "multi_operator_fusion"],
    },
    {
        "primitive_id": "dependency_barrier",
        "kind": "schedule",
        "description": "Represent an ordering edge between producer and consumer primitives.",
        "optimization_knobs": ["dependency_scope", "pipeline_stage"],
        "communication": "overlap_control",
        "stages": ["pattern_correctness", "single_fused_operator", "multi_operator_fusion", "distributed_fused_operator"],
    },
    {
        "primitive_id": "collective_exchange",
        "kind": "communication",
        "description": "Placeholder for future NCCL, NVSHMEM, or TileCCL communication primitive.",
        "optimization_knobs": ["chunk_shape", "ring_or_tree", "overlap_position"],
        "communication": "inter_gpu",
        "stages": ["multi_operator_fusion", "distributed_fused_operator"],
    },
]


TASK_FUSION_PROFILES: dict[str, dict[str, Any]] = {
    "transpose_last_two_dims": {
        "fusion_stage": "primitive_correctness",
        "primitive_ids": ["tile_load", "layout_transform", "tile_store"],
        "optimization_objective": "write a correct local layout primitive before optimizing performance",
    },
    "interleaved_shard_pack": {
        "fusion_stage": "pattern_correctness",
        "primitive_ids": ["tile_load", "layout_pack", "tile_store"],
        "optimization_objective": "validate a local pack pattern used before communication",
    },
    "scaled_interleaved_shard_pack": {
        "fusion_stage": "single_fused_operator",
        "primitive_ids": ["tile_load", "elementwise_compute", "layout_pack", "tile_store"],
        "optimization_objective": "fuse local compute with shard packing",
    },
    "relu_interleaved_shard_pack": {
        "fusion_stage": "single_fused_operator",
        "primitive_ids": ["tile_load", "layout_pack", "elementwise_compute", "tile_store"],
        "optimization_objective": "fuse packing with local activation",
    },
    "local_sum_shard_pack": {
        "fusion_stage": "single_fused_operator",
        "primitive_ids": ["tile_load", "local_reduce", "layout_pack", "tile_store"],
        "optimization_objective": "fuse local reduction with shard packing",
    },
}


def _default_profile(task_name: str, language: str) -> dict[str, Any]:
    language_key = str(language or "").lower()
    if language_key == "triton":
        return {
            "task_name": task_name,
            "language": language,
            "fusion_stage": "primitive_correctness",
            "primitive_ids": ["tile_load", "elementwise_compute", "tile_store"],
            "optimization_objective": "establish a correct primitive-level Triton kernel",
        }
    return {
        "task_name": task_name,
        "language": language,
        "fusion_stage": "primitive_correctness",
        "primitive_ids": ["elementwise_compute"],
        "optimization_objective": "establish a correct local compute primitive",
    }


def get_fusion_task_profile(task_name: str, language: str = "cuda") -> dict[str, Any]:
    profile = deepcopy(TASK_FUSION_PROFILES.get(task_name) or _default_profile(task_name, language))
    profile["task_name"] = task_name
    profile["language"] = language
    profile["final_target"] = FUSION_GOAL["final_target"]
    return profile


def get_primitive(primitive_id: str) -> dict[str, Any] | None:
    for primitive in PRIMITIVES:
        if primitive["primitive_id"] == primitive_id:
            return deepcopy(primitive)
    return None


def list_primitives_for_stage(stage: str) -> list[dict[str, Any]]:
    return [deepcopy(primitive) for primitive in PRIMITIVES if stage in primitive.get("stages", [])]


def build_primitive_catalog_view(task_name: str, language: str = "cuda") -> dict[str, Any]:
    profile = get_fusion_task_profile(task_name, language=language)
    stage_primitives = list_primitives_for_stage(profile["fusion_stage"])
    task_primitives = [
        primitive
        for primitive_id in profile["primitive_ids"]
        for primitive in [get_primitive(primitive_id)]
        if primitive is not None
    ]
    return {
        "fusion_stage": profile["fusion_stage"],
        "task_primitive_ids": list(profile["primitive_ids"]),
        "task_primitives": task_primitives,
        "available_primitives": stage_primitives,
    }


def build_context_resources(task_name: str, language: str = "cuda") -> dict[str, Any]:
    profile = get_fusion_task_profile(task_name, language=language)
    return {
        "schema_version": "context_resources_v1",
        "contracts": {
            "manifest": {
                "tool_name": "read_manifest",
                "role": "evaluation_contract",
                "description": "Evaluation contract. A compact smoke manifest is always-on; query to refresh full contract.",
                "arguments_schema": {
                    "task_name": "required task name",
                    "tier": "optional tier, defaults to smoke",
                },
            },
        },
        "knowledge": {
            "task_reference": {
                "tool_name": "read_reference",
                "role": "task_semantic_knowledge",
                "description": "Task semantic knowledge. Query when behavior or correctness is unclear.",
                "arguments_schema": {
                    "task_name": "required task name",
                    "language": "optional language, defaults to current task language",
                },
            },
            "public_knowledge": {
                "tool_name": "query_knowledge",
                "role": "public_prior_knowledge",
                "description": "Public prior knowledge only.",
            },
            "primitive_catalog": {
                "tool_name": "query_primitive_catalog",
                "role": "structural_fusion_knowledge",
                "description": "Structural primitive knowledge for the fusion ladder. Query only when details are needed.",
                "current_stage": profile["fusion_stage"],
                "recommended_primitive_ids": list(profile["primitive_ids"]),
                "arguments_schema": {
                    "task_name": "optional task name for task-specific primitive profile",
                    "language": "optional language, defaults to current task language",
                    "fusion_stage": "optional stage filter",
                    "primitive_ids": "optional list of primitive ids to fetch exactly",
                },
            },
        },
        "experience": {
            "experience_store": {
                "tool_name": "query_experience",
                "role": "project_experience",
                "description": "Project-native past successes, failures, and lessons.",
            },
        },
        "state": {
            "candidate_store": {
                "tool_name": "candidate_store_summary",
                "role": "candidate_state",
                "description": "Candidate lineage, active population, correct checkpoints, and rollback-safe baseline.",
            },
        },
    }


def build_resource_manifest(task_name: str, language: str = "cuda") -> dict[str, Any]:
    return build_context_resources(task_name, language=language)
