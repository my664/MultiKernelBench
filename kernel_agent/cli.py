from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Sequence

from kernel_agent.benchmark_protocol import build_candidate_specs_from_run_state, run_benchmark_protocol
from kernel_agent.agent_runtime.doctor import diagnose_runtime
from kernel_agent.campaign.orchestrator import run_campaign
from kernel_agent.campaign.queue import create_campaign, load_queue
from kernel_agent.campaign.report import build_campaign_report
from kernel_agent.evidence_packet import build_evidence_packet
from kernel_agent.memory_evaluation import (
    analyze_memory_ablation_pair,
    analyze_memory_ablation_set_from_paths,
    analyze_memory_effect,
)
from kernel_agent.planner import choose_initial_plan
from kernel_agent.runner import run_task
from kernel_agent.task_context import build_initial_context
from kernel_agent.task_optimizer import optimize_task_session
from kernel_agent.tools import evaluate_candidate, generate_candidate
from dataset import dataset


DEFAULT_AGENT_MODEL = "llm"
DEFAULT_ARTIFACTS_ROOT = Path("artifacts") / "runs"


def _task_family_for_op(task_name: str) -> str:
    category = dataset.get(task_name, {}).get("category")
    if category:
        return category
    if not task_name:
        return "unknown"
    return str(task_name).split("_", 1)[0] or "unknown"


def _emit_json(payload: dict) -> int:
    print(json.dumps(payload, ensure_ascii=False))
    return 0


def _emit_tool_result(result) -> int:
    if hasattr(result, "to_dict"):
        return _emit_json(result.to_dict())
    return _emit_json(result)


def _load_code_argument(inline_code: str | None, code_file: str | None) -> str:
    if inline_code:
        return inline_code
    if code_file:
        return Path(code_file).read_text(encoding="utf-8")
    raise ValueError("Either --code or --code-file is required")


def _load_rebenchmark_candidates(args) -> list[dict]:
    candidates = []
    if args.run_state_path:
        candidates.extend(
            build_candidate_specs_from_run_state(
                args.run_state_path,
                candidate_ids=args.candidate_id or None,
            )
        )
    for index, code_file in enumerate(args.code_file or []):
        candidate_id = None
        if args.candidate_id and index < len(args.candidate_id):
            candidate_id = args.candidate_id[index]
        candidates.append(
            {
                "candidate_id": candidate_id or Path(code_file).stem,
                "code": Path(code_file).read_text(encoding="utf-8"),
                "source": str(code_file),
            }
        )
    if not candidates:
        raise ValueError("rebenchmark requires --run-state-path or at least one --code-file")
    return candidates


def _parse_ablation_pair(value: str) -> tuple[str, str]:
    if ":" not in value:
        raise argparse.ArgumentTypeError("--pair must be formatted as off_run_state:on_run_state")
    off_path, on_path = value.split(":", 1)
    if not off_path or not on_path:
        raise argparse.ArgumentTypeError("--pair must include both off and on run_state paths")
    return off_path, on_path


def _load_campaign_run_states(campaign_dir: str | Path, queue: dict) -> dict[str, dict]:
    run_states: dict[str, dict] = {}
    for item in queue.get("items") or []:
        if not isinstance(item, dict) or not item.get("run_state_path"):
            continue
        run_state_path = Path(item["run_state_path"])
        if not run_state_path.is_absolute():
            run_state_path = Path(campaign_dir) / run_state_path
        if not run_state_path.exists():
            continue
        payload = json.loads(run_state_path.read_text(encoding="utf-8"))
        run_states[str(item.get("item_id"))] = payload if isinstance(payload, dict) else {}
    return run_states


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kernel-agent")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("ping", help="health check")

    runtime_doctor = subparsers.add_parser("runtime-doctor", help="check direct LLM runtime connectivity")
    runtime_doctor.add_argument("--timeout-sec", type=int, default=30)

    read_task = subparsers.add_parser("read-task", help="load task context for local LLM workflows")
    read_task.add_argument("--task", default="relu")
    read_task.add_argument("--language", default="cuda")
    read_task.add_argument("--tier", default="smoke")
    read_task.add_argument("--experience-limit", type=int, default=5)
    read_task.add_argument("--error-type")

    generate = subparsers.add_parser("generate", help="generate a candidate through the project LLM agent runtime")
    generate.add_argument("--task", default="relu")
    generate.add_argument("--strategy")
    generate.add_argument("--model", help="model name; current route supports LLM only")
    generate.add_argument("--language", default="cuda")
    generate.add_argument("--feedback-json", help="JSON string for repair feedback")

    evaluate = subparsers.add_parser("evaluate", help="evaluate a candidate implementation")
    evaluate.add_argument("--task", default="relu")
    evaluate.add_argument("--language", default="cuda")
    evaluate.add_argument("--tier", default="smoke")
    evaluate_code = evaluate.add_mutually_exclusive_group(required=True)
    evaluate_code.add_argument("--code")
    evaluate_code.add_argument("--code-file")

    rebenchmark = subparsers.add_parser("rebenchmark", help="run repeated benchmark protocol for existing candidates")
    rebenchmark.add_argument("--task", required=True)
    rebenchmark.add_argument("--language", default="cuda")
    rebenchmark.add_argument("--tier", default="smoke")
    rebenchmark.add_argument("--run-state-path")
    rebenchmark.add_argument("--candidate-id", action="append")
    rebenchmark.add_argument("--code-file", action="append")
    rebenchmark.add_argument("--repeats", type=int, default=10)
    rebenchmark.add_argument("--warmup-repeats", type=int, default=3)
    rebenchmark.add_argument("--min-repeats", type=int, default=5)
    rebenchmark.add_argument("--max-cv", type=float, default=0.25)
    rebenchmark.add_argument("--max-spread-ratio", type=float, default=2.0)
    rebenchmark.add_argument("--trim-fraction", type=float, default=0.1)
    rebenchmark.add_argument("--paired-parent-candidate-id")
    rebenchmark.add_argument("--paired-candidate-id")
    rebenchmark.add_argument("--min-relative-speedup", type=float, default=1.0)
    rebenchmark.add_argument("--min-pairwise-win-rate", type=float, default=0.7)
    rebenchmark.add_argument("--min-pairwise-relative-speedup", type=float, default=0.95)
    rebenchmark.add_argument("--output-dir")

    analyze_memory = subparsers.add_parser("analyze-memory", help="summarize memory guidance effects in a run_state")
    analyze_memory.add_argument("--run-state-path", required=True)

    analyze_memory_ablation = subparsers.add_parser("analyze-memory-ablation", help="compare memory-off and memory-on run_states")
    analyze_memory_ablation.add_argument("--off-run-state-path", required=True)
    analyze_memory_ablation.add_argument("--on-run-state-path", required=True)

    analyze_memory_ablation_set = subparsers.add_parser(
        "analyze-memory-ablation-set",
        help="aggregate multiple memory-off/memory-on ablation pairs",
    )
    analyze_memory_ablation_set.add_argument("--pair", action="append", type=_parse_ablation_pair, required=True)

    run_task_parser = subparsers.add_parser("run-task", help="run the local LLM-first task loop")
    run_task_parser.add_argument("--task", default="relu")
    run_task_parser.add_argument("--model", help="model name; current route supports LLM only")
    run_task_parser.add_argument("--max-rounds", type=int, default=2)
    run_task_parser.add_argument("--language", default="cuda")
    run_task_parser.add_argument("--evolution-mode", default="auto")
    run_task_parser.add_argument("--objective", default="train_until_correct")
    run_task_parser.add_argument("--run-state-path")
    run_task_parser.add_argument("--resume", action="store_true")

    optimize_task = subparsers.add_parser("optimize-task", help="autonomously optimize one task until budget or stop condition")
    optimize_task.add_argument("--task", required=True)
    optimize_task.add_argument("--model", default=DEFAULT_AGENT_MODEL)
    optimize_task.add_argument("--language", default="cuda")
    optimize_task.add_argument("--objective", default="optimize_latency")
    optimize_task.add_argument("--tier", default="smoke")
    optimize_task.add_argument("--max-iterations", type=int, default=5)
    optimize_task.add_argument("--rounds-per-iteration", type=int, default=3)
    optimize_task.add_argument("--artifacts-root", default=str(DEFAULT_ARTIFACTS_ROOT))
    optimize_task.add_argument("--run-state-path")
    optimize_task.add_argument("--benchmark-repeats", type=int, default=10)
    optimize_task.add_argument("--benchmark-warmup-repeats", type=int, default=3)
    optimize_task.add_argument("--benchmark-min-repeats", type=int, default=5)
    optimize_task.add_argument("--benchmark-max-cv", type=float, default=0.25)
    optimize_task.add_argument("--benchmark-max-spread-ratio", type=float, default=2.0)
    optimize_task.add_argument("--benchmark-trim-fraction", type=float, default=0.1)
    optimize_task.add_argument("--benchmark-min-pairwise-win-rate", type=float, default=0.7)
    optimize_task.add_argument("--benchmark-min-pairwise-relative-speedup", type=float, default=0.95)
    optimize_task.add_argument("--min-claim-speedup", type=float, default=1.0)
    optimize_task.add_argument("--external-failure-limit", type=int, default=2)
    optimize_task.add_argument("--runtime-timeout-sec", type=int)
    optimize_task.add_argument("--agent-call-timeout-sec", type=int)
    optimize_task.add_argument("--llm-max-attempts", type=int)
    optimize_task.add_argument("--disable-memory-guidance", action="store_true")

    campaign_init = subparsers.add_parser("campaign-init", help="create an autonomous optimization campaign queue")
    campaign_init.add_argument("--campaign-dir", required=True)
    campaign_init.add_argument("--task", action="append", required=True)
    campaign_init.add_argument("--model", default=DEFAULT_AGENT_MODEL)
    campaign_init.add_argument("--language", default="cuda")
    campaign_init.add_argument("--objective", default="optimize_latency")
    campaign_init.add_argument("--tier", default="smoke")
    campaign_init.add_argument("--max-iterations", type=int, default=5)
    campaign_init.add_argument("--rounds-per-iteration", type=int, default=3)
    campaign_init.add_argument("--name")

    campaign_run = subparsers.add_parser("campaign-run", help="run pending items from a campaign queue")
    campaign_run.add_argument("--campaign-dir", required=True)
    campaign_run.add_argument("--max-items", type=int)

    campaign_report = subparsers.add_parser("campaign-report", help="rebuild a campaign report from queue and run_state files")
    campaign_report.add_argument("--campaign-dir", required=True)

    smoke = subparsers.add_parser("smoke", help="run the minimal smoke loop")
    smoke.add_argument("--task", default="relu")
    smoke.add_argument("--model", help="model name; current route supports LLM only")
    smoke.add_argument("--max-rounds", type=int, default=2)
    smoke.add_argument("--language", default="cuda")
    smoke.add_argument("--evolution-mode", default="auto")
    smoke.add_argument("--objective", default="train_until_correct")
    smoke.add_argument("--run-state-path")
    smoke.add_argument("--resume", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        if args.command == "ping":
            return _emit_json({"ok": True, "service": "kernel-agent"})

        if args.command == "runtime-doctor":
            return _emit_json(diagnose_runtime(timeout_sec=args.timeout_sec))

        if args.command == "read-task":
            payload = build_initial_context(
                task_name=args.task,
                language=args.language,
                tier=args.tier,
                experience_limit=args.experience_limit,
                error_type=args.error_type,
            )
            payload["route"] = "local-cli"
            payload["stage"] = "read_task"
            return _emit_json(payload)

        if args.command == "generate":
            if args.feedback_json:
                feedback = json.loads(args.feedback_json)
            else:
                task_context = build_initial_context(
                    task_name=args.task,
                    language=args.language,
                    tier="smoke",
                )
                feedback = {"evidence_packet": build_evidence_packet(task_context=task_context)}
            strategy = args.strategy or choose_initial_plan(
                args.task,
                _task_family_for_op(args.task),
                language=args.language,
            ).strategy
            model = args.model or DEFAULT_AGENT_MODEL
            result = generate_candidate(
                args.task,
                strategy,
                model,
                feedback=feedback,
                language=args.language,
            )
            return _emit_tool_result(result)

        if args.command == "evaluate":
            code = _load_code_argument(args.code, args.code_file)
            result = evaluate_candidate(
                args.task,
                code,
                tier=args.tier,
                language=args.language,
            )
            return _emit_tool_result(result)

        if args.command == "rebenchmark":
            result = run_benchmark_protocol(
                task_name=args.task,
                candidates=_load_rebenchmark_candidates(args),
                language=args.language,
                tier=args.tier,
                repeats=args.repeats,
                warmup_repeats=args.warmup_repeats,
                output_dir=args.output_dir,
                min_repeats=args.min_repeats,
                max_cv=args.max_cv,
                max_spread_ratio=args.max_spread_ratio,
                trim_fraction=args.trim_fraction,
                paired_parent_candidate_id=args.paired_parent_candidate_id,
                paired_candidate_id=args.paired_candidate_id,
                min_relative_speedup=args.min_relative_speedup,
                min_pairwise_win_rate=args.min_pairwise_win_rate,
                min_pairwise_relative_speedup=args.min_pairwise_relative_speedup,
            )
            return _emit_json(result)

        if args.command == "analyze-memory":
            return _emit_json(analyze_memory_effect(args.run_state_path))

        if args.command == "analyze-memory-ablation":
            return _emit_json(
                analyze_memory_ablation_pair(
                    off_run_state_path=args.off_run_state_path,
                    on_run_state_path=args.on_run_state_path,
                )
            )

        if args.command == "analyze-memory-ablation-set":
            return _emit_json(analyze_memory_ablation_set_from_paths(args.pair))

        if args.command in {"run-task", "smoke"}:
            model = args.model or DEFAULT_AGENT_MODEL
            if args.language == "cuda":
                result = run_task(
                    args.task,
                    model,
                    max_rounds=args.max_rounds,
                    tier="smoke",
                    evolution_mode=args.evolution_mode,
                    objective=args.objective,
                    run_state_path=args.run_state_path,
                    resume=args.resume,
                )
            else:
                result = run_task(
                    args.task,
                    model,
                    max_rounds=args.max_rounds,
                    tier="smoke",
                    language=args.language,
                    evolution_mode=args.evolution_mode,
                    objective=args.objective,
                    run_state_path=args.run_state_path,
                    resume=args.resume,
                )
            return _emit_tool_result(result)

        if args.command == "optimize-task":
            if args.runtime_timeout_sec:
                os.environ["KERNEL_AGENT_RUNTIME_TIMEOUT_SEC"] = str(args.runtime_timeout_sec)
            if args.agent_call_timeout_sec:
                os.environ["KERNEL_AGENT_AGENT_CALL_TIMEOUT_SEC"] = str(args.agent_call_timeout_sec)
            if args.llm_max_attempts:
                os.environ["KERNEL_AGENT_LLM_MAX_ATTEMPTS"] = str(args.llm_max_attempts)
            result = optimize_task_session(
                task_name=args.task,
                model=args.model or DEFAULT_AGENT_MODEL,
                language=args.language,
                objective=args.objective,
                tier=args.tier,
                max_iterations=args.max_iterations,
                rounds_per_iteration=args.rounds_per_iteration,
                artifacts_root=Path(args.artifacts_root),
                run_state_path=Path(args.run_state_path) if args.run_state_path else None,
                benchmark_repeats=args.benchmark_repeats,
                benchmark_warmup_repeats=args.benchmark_warmup_repeats,
                benchmark_min_repeats=args.benchmark_min_repeats,
                benchmark_max_cv=args.benchmark_max_cv,
                benchmark_max_spread_ratio=args.benchmark_max_spread_ratio,
                benchmark_trim_fraction=args.benchmark_trim_fraction,
                benchmark_min_pairwise_win_rate=args.benchmark_min_pairwise_win_rate,
                benchmark_min_pairwise_relative_speedup=args.benchmark_min_pairwise_relative_speedup,
                min_claim_speedup=args.min_claim_speedup,
                external_failure_limit=args.external_failure_limit,
                memory_guidance=not args.disable_memory_guidance,
            )
            return _emit_json(result)

        if args.command == "campaign-init":
            result = create_campaign(
                args.campaign_dir,
                tasks=args.task,
                model=args.model or DEFAULT_AGENT_MODEL,
                language=args.language,
                objective=args.objective,
                tier=args.tier,
                max_iterations=args.max_iterations,
                rounds_per_iteration=args.rounds_per_iteration,
                name=args.name,
            )
            return _emit_json(result)

        if args.command == "campaign-run":
            result = run_campaign(campaign_dir=args.campaign_dir, max_items=args.max_items)
            return _emit_json(result)

        if args.command == "campaign-report":
            campaign_dir = Path(args.campaign_dir)
            queue = load_queue(campaign_dir / "campaign_queue.json")
            state_path = campaign_dir / "campaign_state.json"
            state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
            result = build_campaign_report(state, queue, _load_campaign_run_states(campaign_dir, queue))
            report_path = campaign_dir / "campaign_report.json"
            report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            result["report_path"] = str(report_path)
            return _emit_json(result)

        return 1
    except Exception as exc:
        return _emit_json({"ok": False, "stage": args.command, "error": str(exc)})


if __name__ == "__main__":
    raise SystemExit(main())
