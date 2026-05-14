from kernel_agent.memory_reader import run_memory_reading_session
from kernel_agent.resource_search_session import run_resource_search_session
from kernel_agent.schemas import ToolResult


def test_memory_reader_agent_decides_query_then_reads_result():
    calls = []

    def fake_agent(prompt_payload, schema, *, role, cwd=None):
        calls.append((role, prompt_payload))
        if len(calls) == 1:
            return {
                "action": "search_experience",
                "reason": "Need to check repeated correct-but-slower tiling failures.",
                "memory_question": "What tiling lessons apply to local reductions?",
                "query_intent": "avoid_repeated_failure",
                "query_text": "Find local reduction tiling attempts that were correct but slower.",
                "target_record_kinds": ["optimization_lessons", "optimizations", "performance_records"],
                "current_observation": "Current candidate is correct but slower after a tiling change.",
                "expected_signal": "A lesson that says which tiling knob caused slowdown and when to avoid it.",
                "how_result_will_be_used": "Constrain planner away from repeated tile widening.",
                "follow_up_if_insufficient": "Search broader optimization records for local reduction failures.",
                "query": {
                    "task_name": "local_sum_shard_pack",
                    "task_family": "communication",
                    "error_type": "correct_but_slower",
                    "operator_id": "tile_width_sweep",
                    "outcome": "correct_but_slower",
                    "record_kinds": ["optimization_lessons", "optimizations"],
                    "metric_context": {"speedup_delta": -0.12},
                    "limit": 2,
                },
            }
        return {
            "action": "finish_memory_read",
            "reason": "The first search returned a relevant tiling lesson.",
            "memory_question": "What tiling lessons apply to local reductions?",
            "query": {},
            "finish_report": {
                "memory_question": "What tiling lessons apply to local reductions?",
                "accepted_lessons": [
                    {
                        "lesson_id": "lesson-0",
                        "claim": "Avoid blindly increasing tile width.",
                        "why_relevant": "Current action is also a local reduction tiling change.",
                        "constraint_for_next_action": "Try indexing simplification before larger tiles.",
                    }
                ],
                "rejected_lessons": [],
                "recommended_direction": "Reduce indexing overhead.",
                "avoid_repeating": ["tile_width_sweep/BLOCK_SIZE=256"],
                "open_questions": ["num_warps evidence is still weak"],
                "next_action_hint": {
                    "action": "optimize",
                    "operator_preference": "indexing_simplification",
                },
            },
        }

    def fake_query_experience(task_family, error_type=None, limit=5, **kwargs):
        assert kwargs["operator_id"] == "tile_width_sweep"
        assert kwargs["outcome"] == "correct_but_slower"
        assert kwargs["record_kinds"] == ["optimization_lessons", "optimizations"]
        assert kwargs["metric_context"] == {"speedup_delta": -0.12}
        return ToolResult(
            ok=True,
            stage="query_experience",
            payload={
                "task_family": task_family,
                "error_type": error_type,
                "limit": limit,
                "optimization_lessons": [
                    {
                        "lesson": "Avoid blindly increasing tile width.",
                        "operator_id": "tile_width_sweep",
                        "confidence": "medium",
                    }
                ],
            },
        )

    result = run_memory_reading_session(
        task_name="local_sum_shard_pack",
        task_family="communication",
        language="triton",
        stage="before_planner",
        critic_feedback={"error_type": "correct_but_slower"},
        memory_agent_backend=fake_agent,
        query_backend=fake_query_experience,
    )

    assert result.ok is True
    assert [call[0] for call in calls] == ["memory_reader_action", "memory_reader_action"]
    assert result.payload["action_decision"]["action"] == "search_resource"
    assert result.payload["action_decision"]["input_action"] == "search_experience"
    assert result.payload["action_decision"]["action_was_normalized"] is True
    assert result.payload["action_decision"]["query_intent"] == "avoid_repeated_failure"
    assert result.payload["action_decision"]["target_record_kinds"] == [
        "optimization_lessons",
        "optimizations",
        "performance_records",
    ]
    assert result.payload["tool_observations"][0]["expected_signal"].startswith("A lesson")
    assert result.payload["tool_observations"][0]["query"]["operator_id"] == "tile_width_sweep"
    assert result.payload["memory_actions"][1]["action"] == "finish_search"
    assert result.payload["memory_actions"][1]["input_action"] == "finish_memory_read"
    assert result.payload["memory_actions"][1]["action_was_normalized"] is True
    assert result.payload["retrieved_experience"]["optimization_lessons"][0]["operator_id"] == "tile_width_sweep"
    assert result.payload["memory_reading_report"]["avoid_repeating"] == ["tile_width_sweep/BLOCK_SIZE=256"]
    assert result.payload["agent_thought"]["created_by"] == "memory_reader_agent"
    assert result.payload["agent_thought"]["role"] == "memory_reader"
    assert "tiling" in result.payload["agent_thought"]["observation"]


def test_resource_search_session_can_continue_search_then_handoff_to_generator():
    calls = []

    def fake_agent(prompt_payload, schema, *, role, cwd=None):
        calls.append(prompt_payload)
        if len(calls) == 1:
            return {
                "action": "search_resource",
                "reason": "Need the task-local lesson first.",
                "resource_question": "What local lessons apply?",
                "tool_name": "query_experience",
                "query_intent": "task_local_first",
                "query_text": "Find same-task optimization lessons.",
                "target_record_kinds": ["optimization_lesson"],
                "current_observation": "No observation yet.",
                "expected_signal": "A same-task accepted lesson.",
                "how_result_will_be_used": "Constrain the next query or stop.",
                "follow_up_if_insufficient": "Search by bottleneck.",
                "query": {"task_family": "communication", "record_kinds": ["optimization_lesson"], "limit": 1},
            }
        if len(calls) == 2:
            assert calls[-1]["resource_state"]["observations"][0]["payload"]["optimization_lessons"][0]["lesson"] == "local lesson"
            return {
                "action": "search_resource",
                "reason": "Need one bottleneck-specific check before handoff.",
                "resource_question": "Which bottleneck applies?",
                "tool_name": "query_experience",
                "query_intent": "bottleneck_check",
                "query_text": "Find indexing overhead lessons.",
                "target_record_kinds": ["optimization_lesson"],
                "current_observation": "Task-local lesson exists but bottleneck is underspecified.",
                "expected_signal": "A lesson mentioning indexing overhead.",
                "how_result_will_be_used": "Decide whether generator can start.",
                "follow_up_if_insufficient": "Finish with open question.",
                "query": {"task_family": "communication", "bottleneck_type": "indexing_overhead", "limit": 1},
            }
        return {
            "action": "finish_search",
            "reason": "Enough evidence for generation.",
            "resource_question": "Which lessons should guide generation?",
            "tool_name": "query_experience",
            "query": {},
            "finish_report": {
                "resource_question": "Which lessons should guide generation?",
                "accepted_lessons": [
                    {
                        "lesson_id": "lesson-local",
                        "claim": "Use tiny static-shape local reduce pack.",
                        "why_relevant": "The current task has the same shape and semantics.",
                        "constraint_for_next_action": "Preserve out[shard,batch] and reduce index arithmetic.",
                    }
                ],
                "rejected_lessons": [],
                "recommended_direction": "Generate a tiny static-shape candidate.",
                "avoid_repeating": ["wrong output shape"],
                "open_questions": [],
                "next_action_hint": {"action": "optimize", "operator_preference": "tiny_static_shape"},
                "handoff": {
                    "next_stage": "generator",
                    "ready_for_generation": True,
                    "reason": "The generator has a concrete operator constraint.",
                    "required_context": ["accepted_lessons", "avoid_repeating"],
                },
            },
        }

    def execute_search(action):
        payload = {
            "optimization_lessons": [
                {
                    "lesson": "local lesson" if len(calls) == 1 else "indexing lesson",
                    "bottleneck_type": action["query"].get("bottleneck_type"),
                }
            ]
        }
        return {
            "tool": action["tool_name"],
            "ok": True,
            "query": action["query"],
            "payload": payload,
            "raw_payload": payload,
        }

    result = run_resource_search_session(
        resource_kind="experience",
        task_name="local_sum_shard_pack",
        task_family="communication",
        language="triton",
        stage="before_generator",
        role_context={"critic_feedback": {"error_type": "correct_but_slower"}},
        tool_contract={"query_experience": {"tool": "query_experience"}},
        execute_search_action=execute_search,
        action_backend=fake_agent,
        default_tool_name="query_experience",
    )

    assert result.ok is True
    assert [action["action"] for action in result.payload["resource_actions"]] == [
        "search_resource",
        "search_resource",
        "finish_search",
    ]
    assert result.payload["handoff"]["next_stage"] == "generator"
    assert result.payload["handoff"]["ready_for_generation"] is True
    assert len(result.payload["retrieved_resources"]["optimization_lessons"]) == 2
