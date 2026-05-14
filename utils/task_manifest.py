import copy
import json
import os

from config import correctness_case_tier, num_correct_trials, num_perf_trials, num_warmup, project_root_path
from dataset import dataset


TASK_MANIFEST_DIR = os.path.join(project_root_path, "task_manifests")

DEFAULT_TOLERANCE = {
    "atol": 1e-4,
    "rtol": 1e-4,
}

DEFAULT_BENCHMARK_PROTOCOL = {
    "warmup": num_warmup,
    "reps": num_perf_trials,
    "timing_backend": "event",
    "latency_stat": "mean",
}

DEFAULT_DISALLOWED_PATTERNS = [
    "os.system",
    "subprocess",
    "torch.utils.cpp_extension.load_inline",
    "torch.utils.cpp_extension.load",
    "cpp_extension.load_inline",
    "cpp_extension.load",
    "__import__(",
    "importlib.import_module",
    "open(",
    "eval(",
    "exec(",
    "socket.",
    "requests.",
    "urllib.",
    "torch.load(",
    "np.load(",
    "numpy.load(",
]

DEFAULT_ALLOWED_LIBS = [
    "torch",
]

_SYNTHETIC_SHAPE_BY_CATEGORY = {
    "activation": [[256, 1024]],
    "broadcast": [[256, 1024], [1024]],
    "reduce": [[256, 1024]],
    "normalization": [[32, 128, 256]],
    "matmul": [[512, 1024], [1024, 512]],
    "loss": [[256, 1024], [256, 1024]],
    "pooling": [[8, 32, 64, 64]],
    "index": [[256, 1024]],
    "math": [[256, 1024]],
    "resize": [[8, 3, 128, 128]],
    "attention": [[8, 128, 512]],
    "fuse": [[256, 1024], [1024, 1024]],
    "convolution": [[8, 3, 64]],
    "arch": [[64, 256]],
    "optimizer": [[256, 1024]],
}

_SMOKE_BENCHMARK_PROTOCOL = {
    "warmup": 1,
    "reps": 5,
    "timing_backend": "event",
    "latency_stat": "mean",
}


def get_task_manifest_path(task_name):
    manifest_path = os.path.join(TASK_MANIFEST_DIR, f"{task_name}.json")
    if os.path.exists(manifest_path):
        return manifest_path
    return None


def _validate_task_manifest(task_name, manifest):
    required_fields = [
        "task_name",
        "category",
        "input_shapes",
        "dtype",
        "baseline",
        "tolerance",
        "benchmark_protocol",
        "allowed_libs",
        "disallowed_patterns",
    ]
    for field in required_fields:
        if field not in manifest:
            raise ValueError(f"Task manifest for {task_name} is missing required field '{field}'")
    if manifest["task_name"] != task_name:
        raise ValueError(f"Task manifest filename and task_name mismatch for {task_name}")
    if manifest["category"] != dataset[task_name]["category"]:
        raise ValueError(f"Task manifest category mismatch for {task_name}")


def _default_input_shapes(task_name, category):
    if task_name in {"softmax", "log_softmax"}:
        return [[512, 8192]]
    if task_name == "layer_norm":
        return [[64, 64, 256, 256]]
    if category == "matmul":
        return [[2048, 8192], [8192, 4096]]
    return copy.deepcopy(_SYNTHETIC_SHAPE_BY_CATEGORY.get(category, [[256, 1024]]))


def _default_init_args(task_name, category, input_shapes):
    if category == "normalization":
        if task_name == "layer_norm":
            return [list(input_shapes[0][1:])]
        if task_name == "group_norm":
            channels = input_shapes[0][1] if len(input_shapes[0]) > 1 else 32
            groups = min(32, channels)
            return [groups, channels]
        if task_name in {"batch_norm", "instance_norm"}:
            channels = input_shapes[0][1] if len(input_shapes[0]) > 1 else 32
            return [channels]
    return []


def _shrink_dim_for_smoke(dim):
    if not isinstance(dim, int):
        return dim
    if dim > 2048:
        return 256
    if dim > 512:
        return 128
    if dim > 128:
        return 64
    if dim > 64:
        return 32
    return dim


def _smoke_input_shapes(input_shapes):
    reduced = []
    for shape in input_shapes:
        reduced.append([_shrink_dim_for_smoke(dim) for dim in shape])
    return reduced


def _build_default_correctness_cases(task_name, category, manifest):
    base_shapes = copy.deepcopy(manifest["input_shapes"])
    smoke_shapes = _smoke_input_shapes(base_shapes)
    return {
        "smoke": {
            "num_trials": 1,
            "input_shapes": smoke_shapes,
            "init_args": _default_init_args(task_name, category, smoke_shapes),
            "benchmark_protocol": copy.deepcopy(_SMOKE_BENCHMARK_PROTOCOL),
        },
        "standard": {
            "num_trials": min(num_correct_trials, 3),
        },
        "paper": {
            "num_trials": num_correct_trials,
        },
    }


def _attach_default_correctness_cases(manifest):
    if manifest is None:
        return None
    enriched = copy.deepcopy(manifest)
    merged = _build_default_correctness_cases(
        enriched["task_name"],
        enriched["category"],
        enriched,
    )
    for case_name, case_payload in (enriched.get("correctness_cases") or {}).items():
        merged[case_name] = {**merged.get(case_name, {}), **copy.deepcopy(case_payload)}
    enriched["correctness_cases"] = merged
    return enriched


def _synthesize_manifest(task_name):
    category = dataset[task_name]["category"]
    input_shapes = _default_input_shapes(task_name, category)
    manifest = {
        "task_name": task_name,
        "category": category,
        "input_shapes": input_shapes,
        "dtype": "float32",
        "init_args": _default_init_args(task_name, category, input_shapes),
        "baseline": {
            "source": "reference_model",
            "eval_target": "Model",
            "statistics_source": "generate_baseline_statistics.py",
        },
        "tolerance": copy.deepcopy(DEFAULT_TOLERANCE),
        "benchmark_protocol": copy.deepcopy(DEFAULT_BENCHMARK_PROTOCOL),
        "allowed_libs": copy.deepcopy(DEFAULT_ALLOWED_LIBS),
        "disallowed_patterns": copy.deepcopy(DEFAULT_DISALLOWED_PATTERNS),
        "_manifest_origin": "synthetic",
    }
    return _attach_default_correctness_cases(manifest)


def load_task_manifest(task_name):
    manifest_path = get_task_manifest_path(task_name)
    if manifest_path is None:
        return None

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    _validate_task_manifest(task_name, manifest)
    return _attach_default_correctness_cases(manifest)


def get_task_definition(task_name):
    task_definition = {
        "task_name": task_name,
        "category": dataset[task_name]["category"],
        "manifest": load_task_manifest(task_name) or _synthesize_manifest(task_name),
    }
    return task_definition


def resolve_correctness_case(task_manifest, case_tier=None):
    if task_manifest is None:
        return None

    case_tier = case_tier or correctness_case_tier
    resolved = _attach_default_correctness_cases(task_manifest)
    case_payload = (
        (resolved.get("correctness_cases") or {}).get(case_tier)
        or (resolved.get("correctness_cases") or {}).get("standard")
        or {}
    )
    resolved["_selected_correctness_case"] = case_tier
    resolved["_selected_correctness_case_payload"] = copy.deepcopy(case_payload)
    for field_name in ("input_shapes", "dtype", "init_args", "tolerance"):
        if field_name in case_payload:
            resolved[field_name] = copy.deepcopy(case_payload[field_name])
    if "benchmark_protocol" in case_payload:
        resolved["benchmark_protocol"] = copy.deepcopy(case_payload["benchmark_protocol"])
    return resolved


def get_task_tolerance(task_manifest):
    task_manifest = resolve_correctness_case(task_manifest)
    tolerance = copy.deepcopy(DEFAULT_TOLERANCE)
    if task_manifest is None:
        return tolerance
    tolerance.update(task_manifest.get("tolerance", {}))
    return tolerance


def get_benchmark_protocol(task_manifest):
    benchmark_protocol = copy.deepcopy(DEFAULT_BENCHMARK_PROTOCOL)
    if task_manifest is None:
        return benchmark_protocol
    benchmark_protocol.update(task_manifest.get("benchmark_protocol", {}))
    if benchmark_protocol["timing_backend"] != "event":
        raise ValueError("Only 'event' timing_backend is supported in the current runner")
    if benchmark_protocol["latency_stat"] not in {"mean", "min", "max", "std"}:
        raise ValueError("latency_stat must be one of: mean, min, max, std")
    return benchmark_protocol


def get_latency_stat(task_manifest):
    return get_benchmark_protocol(task_manifest)["latency_stat"]


def get_disallowed_patterns(task_manifest):
    if task_manifest is None:
        return copy.deepcopy(DEFAULT_DISALLOWED_PATTERNS)
    merged_patterns = list(DEFAULT_DISALLOWED_PATTERNS)
    for pattern in task_manifest.get("disallowed_patterns", []):
        if pattern not in merged_patterns:
            merged_patterns.append(pattern)
    return merged_patterns


def get_allowed_libs(task_manifest):
    if task_manifest is None:
        return copy.deepcopy(DEFAULT_ALLOWED_LIBS)
    merged_libs = list(DEFAULT_ALLOWED_LIBS)
    for lib_name in task_manifest.get("allowed_libs", []):
        if lib_name not in merged_libs:
            merged_libs.append(lib_name)
    return merged_libs


def get_performance_hints(task_manifest):
    if task_manifest is None:
        return {}
    return copy.deepcopy(task_manifest.get("performance_hints", {}))


def get_correctness_case(task_manifest, case_tier=None):
    resolved = resolve_correctness_case(task_manifest, case_tier=case_tier)
    if resolved is None:
        return copy.deepcopy(DEFAULT_CORRECTNESS_CASES["standard"])
    selected = resolved.get("_selected_correctness_case_payload") or {}
    merged = {
        "num_trials": num_correct_trials,
    }
    merged.update(copy.deepcopy(selected))
    return merged


def _get_torch_dtype(dtype_name):
    import torch

    dtype_mapping = {
        "float32": torch.float32,
        "float": torch.float32,
        "float16": torch.float16,
        "half": torch.float16,
        "bfloat16": torch.bfloat16,
        "int32": torch.int32,
        "int64": torch.int64,
        "bool": torch.bool,
    }
    if dtype_name not in dtype_mapping:
        raise ValueError(f"Unsupported dtype '{dtype_name}' in task manifest")
    return dtype_mapping[dtype_name]


def _normalize_init_arg(arg):
    if isinstance(arg, list):
        return tuple(_normalize_init_arg(item) for item in arg)
    return arg


def _build_manifest_get_inputs(task_manifest):
    import torch

    input_shapes = task_manifest["input_shapes"]
    dtype = _get_torch_dtype(task_manifest["dtype"])

    def get_inputs():
        inputs = []
        for shape in input_shapes:
            if len(shape) == 0:
                inputs.append(torch.rand((), dtype=dtype))
            else:
                inputs.append(torch.rand(*shape, dtype=dtype))
        return inputs

    return get_inputs


def _build_manifest_get_init_inputs(task_manifest):
    init_args = task_manifest.get("init_args", [])

    def get_init_inputs():
        return [_normalize_init_arg(arg) for arg in copy.deepcopy(init_args)]

    return get_init_inputs


def apply_task_manifest_to_context(context, task_manifest):
    if task_manifest is None:
        return

    resolved_manifest = resolve_correctness_case(task_manifest)
    context["get_inputs"] = _build_manifest_get_inputs(resolved_manifest)
    context["get_init_inputs"] = _build_manifest_get_init_inputs(resolved_manifest)
    context["task_manifest"] = copy.deepcopy(resolved_manifest)
