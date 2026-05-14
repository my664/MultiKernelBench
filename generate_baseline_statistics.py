import importlib
import argparse
import json
import multiprocessing as mp
import os
from datetime import datetime, timezone

import numpy as np

from backends.backend_registry import BACKEND_REGISTRY
from config import project_root_path
from dataset import dataset
from utils.task_manifest import load_task_manifest
from utils.utils import get_ref_src_path

language = "cuda"


def _utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def _classify_baseline_error(exc):
    message = str(exc)
    lowered = message.lower()
    unsupported_markers = [
        "not support",
        "unsupported",
        "not implemented",
        "module not found",
    ]
    if isinstance(exc, (ImportError, NotImplementedError)):
        return "unsupported", message
    if any(marker in lowered for marker in unsupported_markers):
        return "unsupported", message
    return "runtime_error", message


def run_op(op, return_dict):
    try:
        backend = BACKEND_REGISTRY.get(language)
        if backend is None:
            try:
                importlib.import_module(f"backends.{language}_backend")
            except ImportError as e:
                raise ValueError(f"Unsupported language/platform: {language} (module not found)") from e
            backend = BACKEND_REGISTRY.get(language)
            if backend is None:
                raise ValueError(f"Unsupported language/platform: {language}")
        backend.context = {}
        task_manifest = load_task_manifest(op)
        with open(get_ref_src_path(op), 'r') as f:
            ref_src = f.read()
            exec(ref_src, backend.context)
        elapsed_times = backend.time_execution('Model', task_manifest=task_manifest)
        return_dict[op] = {
            "status": "success",
            "stats": {
                "mean": float(f"{np.mean(elapsed_times):.3g}"),
                "std": float(f"{np.std(elapsed_times):.3g}"),
                "min": float(f"{np.min(elapsed_times):.3g}"),
                "max": float(f"{np.max(elapsed_times):.3g}"),
                "num_trials": len(elapsed_times),
                "device": backend.get_hardware_name(),
            },
        }

    except Exception as e:
        print(f"[ERROR] {op}: {e}")
        error_type, error_message = _classify_baseline_error(e)
        return_dict[op] = {
            "status": error_type,
            "error_message": error_message,
        }


def _build_baseline_payload(result, language, hardware):
    tasks = {}
    failures = {}
    summary = {
        "total_tasks": len(result),
        "successful_tasks": 0,
        "timeout_tasks": 0,
        "unsupported_tasks": 0,
        "runtime_error_tasks": 0,
    }

    for op in sorted(result.keys()):
        entry = result[op]
        if isinstance(entry, dict) and entry.get("status") == "success":
            tasks[op] = entry["stats"]
            summary["successful_tasks"] += 1
            continue

        status = "runtime_error"
        error_message = None
        if isinstance(entry, dict):
            status = entry.get("status", status)
            error_message = entry.get("error_message")
        elif entry == "timeout":
            status = "timeout"
        elif entry == "not supported":
            status = "unsupported"

        if status == "timeout":
            summary["timeout_tasks"] += 1
        elif status == "unsupported":
            summary["unsupported_tasks"] += 1
        else:
            summary["runtime_error_tasks"] += 1

        failures[op] = {
            "status": status,
            "error_message": error_message,
        }

    return {
        "language": language,
        "hardware": hardware,
        "generated_at": _utc_now_iso(),
        "source": "reference_model",
        "tasks": tasks,
        "failures": failures,
        "summary": summary,
    }

def main():
    global language

    parser = argparse.ArgumentParser(description="Run baseline evaluation with specified parameters.")
    parser.add_argument('--language', type=str, default='cuda', help='Language to use.')
    parser.add_argument('--tasks', nargs='*', default=None, help='Optional subset of tasks to run.')
    args = parser.parse_args()
    language = args.language
    op_tests = list(dataset.keys()) if not args.tasks else args.tasks

    result = {}
    device_name = 'unknown_device'
    for op in op_tests:
        if op not in dataset:
            raise ValueError(f"Unknown task: {op}")
        print('[INFO]', op)
        manager = mp.Manager()
        return_dict = manager.dict()

        p = mp.Process(target=run_op, args=(op, return_dict))
        p.start()
        p.join(timeout=120)  # Timeout in seconds; adjust if needed

        if p.is_alive():
            p.terminate()
            print(f"[TIMEOUT] {op}")
            result[op] = {
                "status": "timeout",
                "error_message": "Process exceeded 120 seconds timeout",
            }
        else:
            result[op] = return_dict.get(
                op,
                {
                    "status": "unsupported",
                    "error_message": "Baseline process returned no result",
                },
            )
        if (
            isinstance(result[op], dict)
            and result[op].get("status") == "success"
            and "device" in result[op].get("stats", {})
        ):
            device_name = result[op]["stats"]["device"]

    os.makedirs(os.path.join(project_root_path, 'baselines'), exist_ok=True)

    print(f'[INFO] Write to baselines/{language}_{device_name}.json')
    with open(os.path.join(project_root_path, 'baselines', f'{language}_{device_name}.json'), 'w') as f:
        json.dump(_build_baseline_payload(result, language, device_name), f, indent=2)


if __name__ == "__main__":
    main()
