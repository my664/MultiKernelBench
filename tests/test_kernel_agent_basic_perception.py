from kernel_agent.basic_perception import BASIC_PERCEPTION_SCHEMA_VERSION, build_basic_perception


def test_basic_perception_compares_candidate_with_parent_latency():
    perception = build_basic_perception(
        task_name="local_sum_shard_pack",
        task_family="communication",
        language="triton",
        candidate_id="local_sum_shard_pack-c003",
        parent_candidate_id="local_sum_shard_pack-c000",
        baseline_candidate_id="local_sum_shard_pack-c000",
        status="success",
        evaluation_payload={
            "status": "success",
            "correctness": {"passed": True},
            "benchmark": {"latency": 0.052, "effective_bandwidth_gbps": 21.0},
        },
        parent_evaluation_summary={"latency": 0.044},
        baseline_metrics={"latency": 0.044},
    )

    assert perception["schema_version"] == BASIC_PERCEPTION_SCHEMA_VERSION
    assert perception["metrics"]["candidate_latency"] == 0.052
    assert perception["metrics"]["parent_latency"] == 0.044
    assert perception["relative_to_parent"]["result"] == "slower"
    assert perception["hypothesis_result"] == "not_supported"
    assert perception["next_hint"] == "avoid_repeating_same_direction_without_new_evidence"


def test_basic_perception_marks_correctness_failure_before_performance_reasoning():
    perception = build_basic_perception(
        task_name="relu",
        task_family="activation",
        language="cuda",
        candidate_id="relu-c001",
        parent_candidate_id="relu-c000",
        baseline_candidate_id="relu-c000",
        status="correctness_failed",
        evaluation_payload={
            "status": "correctness_failed",
            "correctness": {"passed": False},
            "failure_summary": {"error_type": "correctness_error"},
        },
        parent_evaluation_summary={"latency": 1.0},
        baseline_metrics={"latency": 1.0},
    )

    assert perception["correctness_passed"] is False
    assert perception["hypothesis_result"] == "invalid_correctness"
    assert perception["bottleneck_guess"] == "not_applicable_until_correct"
    assert perception["next_hint"] == "repair_correctness_before_performance_reasoning"
