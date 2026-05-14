import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import project_root_path
from utils.experience_store import ExperienceStore


STORE_PATH = os.path.join(project_root_path, "artifacts", "experience", "experience_store.json")

COMMON_LESSONS = [
    {
        "task_family": "cuda-common",
        "lesson": "Do not use torch.utils.cpp_extension.load_inline/load, pybind11, embedded C++/CUDA source strings, or runtime native compilation.",
        "note": "These patterns repeatedly turn into compile or environment failures under the current bench policy.",
        "triggers": ["compile_error", "environment_error"],
    },
    {
        "task_family": "cuda-common",
        "lesson": "Do not import os, tempfile, pathlib, subprocess, or ctypes for code generation, file staging, or extension loading.",
        "note": "These imports are outside allowed_libs for most tasks and are rejected at precheck.",
        "triggers": ["compile_error"],
    },
    {
        "task_family": "cuda-common",
        "lesson": "Prefer the safest legal torch implementation first; do not redefine benchmark helpers such as get_inputs/get_init_inputs or shape globals unless strictly necessary.",
        "note": "We care more about compile/correctness pass rate than speculative runtime codegen.",
        "triggers": ["compile_error", "timeout", "environment_error"],
    },
]

FAMILY_LESSONS = [
    {
        "task_family": "softmax_like",
        "lesson": "Use pure torch softmax/log_softmax style tensor expressions only, with max-subtraction and last-dimension semantics.",
        "note": "Recent failures came from pybind11/runtime-extension generation rather than from the math itself.",
        "triggers": ["environment_error"],
    },
    {
        "task_family": "gemm_fused",
        "lesson": "Use torch.matmul/mm/bmm plus legal fused epilogue ops; never stage temporary .cu files or call runtime extension loaders.",
        "note": "Current allowed_libs and precheck policy reject os/tempfile driven code generation.",
        "triggers": ["compile_error"],
    },
    {
        "task_family": "normalization",
        "lesson": "Prefer torch.nn.functional or stable tensor formulas for normalization and avoid manual long-running Python loops.",
        "note": "Timeouts are more common than semantic mistakes for this family.",
        "triggers": ["timeout"],
    },
    {
        "task_family": "reduction",
        "lesson": "Prefer built-in torch reductions over manual loops and preserve reduction axis semantics exactly.",
        "note": "Reduction tasks should optimize for correctness and vectorization first.",
        "triggers": ["correctness_error", "timeout"],
    },
    {
        "task_family": "elementwise",
        "lesson": "Keep elementwise kernels interface-preserving and avoid changing layout, reduction axes, or helper scaffolding.",
        "note": "This family usually fails on syntax or small interface mistakes, not algorithmic complexity.",
        "triggers": ["compile_error"],
    },
]


def _existing_lesson_keys(store):
    keys = set()
    for record in store.iter_records(kind="lesson"):
        key = (record.get("task_family"), record.get("lesson"))
        keys.add(key)
    return keys


def _format_counts(counts):
    if not counts:
        return "none"
    return ", ".join(f"{key}={value}" for key, value in sorted(counts.items()))


def _build_failure_observations(store):
    summary = store.summarize(kind="failure")
    family_breakdown = summary.get("task_family_breakdown", {})
    return {
        "global_error_counts": summary.get("error_type_breakdown", {}),
        "global_failure_count": summary.get("failure_count", 0),
        "family_breakdown": family_breakdown,
    }


def _with_observation_note(base_note, observations, task_family):
    if task_family == "cuda-common":
        count_text = _format_counts(observations.get("global_error_counts"))
        observed = f"Observed failures so far: total={observations.get('global_failure_count', 0)}; {count_text}."
        return f"{base_note} {observed}".strip()

    family_entry = observations.get("family_breakdown", {}).get(task_family, {})
    family_total = family_entry.get("failure", 0)
    count_text = _format_counts(family_entry.get("error_type_breakdown", {}))
    observed = f"Observed family failures so far: total={family_total}; {count_text}."
    return f"{base_note} {observed}".strip()


def main():
    store = ExperienceStore(path=STORE_PATH)
    existing_keys = _existing_lesson_keys(store)
    observations = _build_failure_observations(store)
    inserted = 0

    for item in COMMON_LESSONS + FAMILY_LESSONS:
        key = (item["task_family"], item["lesson"])
        if key in existing_keys:
            continue
        note = _with_observation_note(item.get("note", ""), observations, item["task_family"])
        store.record_prompt_lesson(
            task_family=item["task_family"],
            lesson=item["lesson"],
            note=note,
            metadata={
                "triggers": item.get("triggers", []),
                "observed_failure_counts": observations.get("global_error_counts", {})
                if item["task_family"] == "cuda-common"
                else observations.get("family_breakdown", {}).get(item["task_family"], {}).get("error_type_breakdown", {}),
            },
            source="manual_prompt_policy",
        )
        existing_keys.add(key)
        inserted += 1

    store.save()
    print({"store_path": STORE_PATH, "inserted": inserted, "lesson_count": len(list(store.iter_records(kind='lesson')))})


if __name__ == "__main__":
    main()
