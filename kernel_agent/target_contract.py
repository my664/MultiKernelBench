from __future__ import annotations

import ast
from copy import deepcopy
from typing import Any


TARGET_CONTRACT_SCHEMA_VERSION = "optimization_target_contract_v1"

DEFAULT_OPTIMIZATION_OBJECTIVE = "latency"
DEFAULT_ALLOWED_CHANGES_BY_GRANULARITY = {
    "kernel": ["rewrite_kernel", "change_block_shape", "tile", "vectorize", "fuse_internal_steps"],
    "operator": ["rewrite_operator", "fuse_ops", "change_schedule", "tile", "vectorize"],
    "layer": ["fuse_ops", "change_schedule", "rewrite_kernel", "cache_intermediate"],
    "subgraph": ["fuse_ops", "change_schedule", "rewrite_kernel", "change_memory_layout"],
    "full_graph": ["change_schedule", "fuse_ops", "change_memory_layout"],
    "workload": ["change_schedule", "overlap_compute", "overlap_communication", "pipeline"],
}
DEFAULT_FORBIDDEN_CHANGES = [
    "change_boundary_outputs",
    "change_dtype",
    "change_required_interface",
    "change_reference_semantics",
]


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _list_or_default(value: Any, default: list[Any]) -> list[Any]:
    return deepcopy(value) if isinstance(value, list) else deepcopy(default)


def _default_input_name(index: int) -> str:
    if index == 0:
        return "x"
    return f"arg{index}"


def _input_symbol_values(input_symbols: list[Any], input_shapes: list[Any]) -> dict[str, Any]:
    if not input_symbols or not input_shapes or not isinstance(input_shapes[0], list):
        return {}
    values = {}
    for symbol, dim in zip(input_symbols, input_shapes[0]):
        if isinstance(symbol, str):
            values[symbol] = dim
    return values


def _resolve_symbolic_shape(shape: Any, symbol_values: dict[str, Any]) -> list[Any] | None:
    if not isinstance(shape, list):
        return None
    resolved = []
    for dim in shape:
        if isinstance(dim, str):
            resolved.append(_resolve_symbolic_dim(dim, symbol_values))
        else:
            resolved.append(dim)
    return resolved


def _resolve_symbolic_dim(dim: str, symbol_values: dict[str, Any]) -> Any:
    if dim in symbol_values:
        return symbol_values[dim]
    try:
        parsed = ast.parse(dim, mode="eval")
        return _eval_shape_expression(parsed.body, symbol_values)
    except Exception:
        return dim


def _eval_shape_expression(node: ast.AST, symbol_values: dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.Name) and node.id in symbol_values:
        value = symbol_values[node.id]
        if isinstance(value, int):
            return value
    if isinstance(node, ast.BinOp):
        left = _eval_shape_expression(node.left, symbol_values)
        right = _eval_shape_expression(node.right, symbol_values)
        if not isinstance(left, int) or not isinstance(right, int):
            raise ValueError("shape expression did not resolve to integers")
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.FloorDiv):
            return left // right
    raise ValueError("unsupported shape expression")


def _normalize_io_entries(
    entries: Any,
    *,
    fallback_shapes: list[Any],
    dtype: Any,
    symbol_values: dict[str, Any],
    default_output: bool = False,
) -> list[dict[str, Any]]:
    normalized = []
    raw_entries = entries if isinstance(entries, list) else []

    if not raw_entries and not default_output:
        raw_entries = [
            {
                "name": _default_input_name(index),
                "shape": shape,
                "dtype": dtype,
            }
            for index, shape in enumerate(fallback_shapes)
        ]

    if not raw_entries:
        return []

    for index, raw in enumerate(raw_entries):
        raw_entry = raw if isinstance(raw, dict) else {"shape": raw}
        shape = raw_entry.get("shape")
        if shape is None and index < len(fallback_shapes):
            shape = fallback_shapes[index]
        concrete_shape = raw_entry.get("concrete_shape")
        if concrete_shape is None:
            concrete_shape = _resolve_symbolic_shape(shape, symbol_values)
        entry = {
            "name": raw_entry.get("name") or ("out" if default_output else _default_input_name(index)),
            "shape": deepcopy(shape),
            "concrete_shape": deepcopy(concrete_shape),
            "dtype": raw_entry.get("dtype") or dtype,
        }
        for optional_key in ("layout", "role", "alias_of", "description"):
            if raw_entry.get(optional_key) is not None:
                entry[optional_key] = deepcopy(raw_entry[optional_key])
        normalized.append(entry)
    return normalized


def _reference_expression(raw_contract: dict[str, Any], semantic_contract: dict[str, Any], manifest: dict[str, Any]) -> Any:
    reference = _as_dict(raw_contract.get("reference"))
    return (
        raw_contract.get("reference_expression")
        or semantic_contract.get("reference_expression")
        or manifest.get("reference_expression")
        or reference.get("expression")
    )


def build_target_contract(manifest: dict[str, Any], *, tier: str | None = None) -> dict[str, Any]:
    """Normalize manifest-level target facts into one optimization target contract.

    The contract defines the optimization boundary and correctness oracle. It is
    intentionally not an implementation recipe: candidates may use any allowed
    kernel strategy as long as they preserve this boundary.
    """

    manifest = manifest if isinstance(manifest, dict) else {}
    raw_contract = _as_dict(manifest.get("target_contract"))
    semantic_contract = _as_dict(manifest.get("semantic_contract"))
    raw_target = _as_dict(raw_contract.get("target"))
    raw_boundary = _as_dict(raw_contract.get("boundary"))
    raw_reference = _as_dict(raw_contract.get("reference"))
    raw_optimization = _as_dict(raw_contract.get("optimization") or manifest.get("optimization"))

    task_name = manifest.get("task_name") or raw_target.get("id")
    category = manifest.get("category") or raw_target.get("category")
    granularity = raw_contract.get("granularity") or raw_target.get("granularity") or manifest.get("granularity") or "kernel"
    input_shapes = _as_list(manifest.get("input_shapes"))
    dtype = manifest.get("dtype")
    input_symbols = _as_list(raw_contract.get("input_symbols") or semantic_contract.get("input_symbols") or manifest.get("input_symbols"))
    symbol_values = _input_symbol_values(input_symbols, input_shapes)

    raw_inputs = raw_contract.get("inputs") or semantic_contract.get("inputs") or raw_boundary.get("inputs")
    raw_outputs = (
        raw_contract.get("outputs")
        or semantic_contract.get("outputs")
        or raw_boundary.get("outputs")
        or manifest.get("output_shapes")
    )

    baseline = _as_dict(manifest.get("baseline"))
    required_interface = (
        manifest.get("required_interface")
        or manifest.get("candidate_eval_target")
        or manifest.get("candidate_interface")
        or "ModelNew"
    )
    reference_interface = manifest.get("reference_interface") or baseline.get("eval_target") or raw_reference.get("interface") or "Model"
    objective = raw_optimization.get("objective") or raw_optimization.get("primary_metric") or DEFAULT_OPTIMIZATION_OBJECTIVE
    allowed_changes = _list_or_default(
        raw_optimization.get("allowed_changes"),
        DEFAULT_ALLOWED_CHANGES_BY_GRANULARITY.get(str(granularity), DEFAULT_ALLOWED_CHANGES_BY_GRANULARITY["kernel"]),
    )
    forbidden_changes = _list_or_default(raw_optimization.get("forbidden_changes"), DEFAULT_FORBIDDEN_CHANGES)

    contract = {
        "schema_version": TARGET_CONTRACT_SCHEMA_VERSION,
        "target": {
            "id": task_name,
            "granularity": granularity,
            "category": category,
            "tier": tier or manifest.get("tier") or manifest.get("_selected_correctness_case"),
        },
        "boundary": {
            "input_symbols": deepcopy(input_symbols),
            "inputs": _normalize_io_entries(
                raw_inputs,
                fallback_shapes=input_shapes,
                dtype=dtype,
                symbol_values=symbol_values,
            ),
            "outputs": _normalize_io_entries(
                raw_outputs,
                fallback_shapes=[],
                dtype=dtype,
                symbol_values=symbol_values,
                default_output=True,
            ),
        },
        "reference": {
            "source": baseline.get("source") or "reference_model",
            "interface": reference_interface,
            "expression": _reference_expression(raw_contract, semantic_contract, manifest),
            "semantic_invariants": _list_or_default(
                raw_contract.get("semantic_invariants") or semantic_contract.get("semantic_invariants"),
                [],
            ),
        },
        "candidate": {
            "required_interface": required_interface,
            "module_format": "python_exec_module",
            "allowed_libs": _list_or_default(manifest.get("allowed_libs"), []),
            "disallowed_patterns": _list_or_default(manifest.get("disallowed_patterns"), []),
        },
        "correctness": {
            "tolerance": deepcopy(manifest.get("tolerance")),
            "oracle": "reference_interface_output_compare",
            "num_trials": _as_dict(manifest.get("_selected_correctness_case_payload")).get("num_trials"),
        },
        "optimization": {
            "objective": objective,
            "direction": raw_optimization.get("direction") or "minimize",
            "allowed_changes": allowed_changes,
            "forbidden_changes": forbidden_changes,
            "performance_hints": deepcopy(manifest.get("performance_hints") or {}),
        },
        "measurement": {
            "benchmark_protocol": deepcopy(manifest.get("benchmark_protocol")),
        },
    }

    for optional_key in ("description", "episode", "graph", "pipeline"):
        if raw_contract.get(optional_key) is not None:
            contract[optional_key] = deepcopy(raw_contract[optional_key])
    return contract
