import io
import json
import socket
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError

from kernel_agent import llm_executor, tools
from kernel_agent.planner import plan_next_round
from kernel_agent.agent_runtime import (
    AgentRuntimeError,
    AgentRuntimeParseError,
    AgentRuntimeTimeoutError,
    OpenAICompatibleRuntime,
)
from kernel_agent.agent_runtime.doctor import diagnose_runtime


class _FakeHTTPResponse:
    def __init__(self, payload):
        self._payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self):
        return self._payload


class OpenAICompatibleRuntimeTests(unittest.TestCase):
    def test_from_env_loads_connection_without_exposing_api_key_in_repr(self):
        with patch.dict(
            "os.environ",
            {
                "KERNEL_AGENT_LLM_BASE_URL": "https://example.test/v1",
                "KERNEL_AGENT_LLM_MODEL": "gpt-5.5",
                "KERNEL_AGENT_LLM_API_KEY": "SECRET_KEY_SHOULD_NOT_APPEAR",
            },
            clear=True,
        ):
            runtime = OpenAICompatibleRuntime.from_env()

        self.assertEqual(runtime.config.base_url, "https://example.test/v1")
        self.assertEqual(runtime.config.model, "gpt-5.5")
        self.assertNotIn("SECRET_KEY_SHOULD_NOT_APPEAR", repr(runtime.config))

    def test_from_env_loads_user_env_file_without_overriding_process_environment(self):
        with TemporaryDirectory() as temp_dir:
            env_path = Path(temp_dir) / "kernel_agent.env"
            env_path.write_text(
                "\n".join(
                    [
                        "KERNEL_AGENT_RUNTIME=direct_llm",
                        "KERNEL_AGENT_LLM_BASE_URL=https://file.example.test/v1",
                        "KERNEL_AGENT_LLM_MODEL=file-model",
                        "KERNEL_AGENT_LLM_API_KEY='FILE_SECRET_SHOULD_NOT_APPEAR'",
                    ]
                ),
                encoding="utf-8",
            )

            with patch.dict(
                "os.environ",
                {
                    "KERNEL_AGENT_ENV_FILE": str(env_path),
                    "KERNEL_AGENT_LLM_MODEL": "env-model",
                },
                clear=True,
            ):
                runtime = OpenAICompatibleRuntime.from_env()

        self.assertEqual(runtime.config.base_url, "https://file.example.test/v1")
        self.assertEqual(runtime.config.model, "env-model")
        self.assertEqual(runtime.config.api_key, "FILE_SECRET_SHOULD_NOT_APPEAR")
        self.assertNotIn("FILE_SECRET_SHOULD_NOT_APPEAR", repr(runtime.config))

    def test_runtime_doctor_reports_auth_failure_without_leaking_key(self):
        with TemporaryDirectory() as temp_dir:
            env_path = Path(temp_dir) / "kernel_agent.env"
            env_path.write_text(
                "\n".join(
                    [
                        "KERNEL_AGENT_RUNTIME=direct_llm",
                        "KERNEL_AGENT_LLM_BASE_URL=https://example.test/v1",
                        "KERNEL_AGENT_LLM_MODEL=gpt-5.5",
                        "KERNEL_AGENT_LLM_API_KEY=SECRET_TOKEN_SHOULD_NOT_APPEAR",
                    ]
                ),
                encoding="utf-8",
            )

            def fake_urlopen(request, timeout):
                raise HTTPError(
                    url=request.full_url,
                    code=401,
                    msg="Unauthorized",
                    hdrs={},
                    fp=io.BytesIO(b'{"error":{"message":"Invalid token for SECRET_TOKEN_SHOULD_NOT_APPEAR"}}'),
                )

            with patch.dict("os.environ", {"KERNEL_AGENT_ENV_FILE": str(env_path)}, clear=True):
                report = diagnose_runtime(urlopen=fake_urlopen, timeout_sec=1)

        self.assertFalse(report["ok"])
        self.assertEqual(report["status"], "auth_failed")
        self.assertEqual(report["http_status_code"], 401)
        self.assertEqual(report["config"]["api_key"]["length"], len("SECRET_TOKEN_SHOULD_NOT_APPEAR"))
        self.assertNotIn("SECRET_TOKEN_SHOULD_NOT_APPEAR", json.dumps(report))

    def test_runtime_doctor_reports_success_for_compatible_response(self):
        with TemporaryDirectory() as temp_dir:
            env_path = Path(temp_dir) / "kernel_agent.env"
            env_path.write_text(
                "\n".join(
                    [
                        "KERNEL_AGENT_RUNTIME=direct_llm",
                        "KERNEL_AGENT_LLM_BASE_URL=https://example.test/v1",
                        "KERNEL_AGENT_LLM_MODEL=gpt-5.5",
                        "KERNEL_AGENT_LLM_API_KEY=SECRET",
                    ]
                ),
                encoding="utf-8",
            )

            with patch.dict("os.environ", {"KERNEL_AGENT_ENV_FILE": str(env_path)}, clear=True):
                report = diagnose_runtime(
                    urlopen=lambda request, timeout: _FakeHTTPResponse({"output_text": "{\"ok\":true}"}),
                    timeout_sec=1,
                )

        self.assertTrue(report["ok"])
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["runtime"]["status"], "success")

    def test_run_json_posts_responses_request_and_parses_output_text(self):
        captured = {}

        def fake_urlopen(request, timeout):
            captured["url"] = request.full_url
            captured["timeout"] = timeout
            captured["headers"] = dict(request.header_items())
            captured["body"] = json.loads(request.data.decode("utf-8"))
            return _FakeHTTPResponse({"output_text": "{\"code\":\"print('ok')\"}"})

        runtime = OpenAICompatibleRuntime(
            base_url="https://example.test/v1",
            model="gpt-5.5",
            api_key="SECRET",
            urlopen=fake_urlopen,
        )

        payload = runtime.run_json(
            "Return JSON",
            {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
            role="generator",
            timeout_sec=12,
        )

        self.assertEqual(payload, {"code": "print('ok')"})
        self.assertEqual(captured["url"], "https://example.test/v1/responses")
        self.assertEqual(captured["timeout"], 12)
        self.assertEqual(captured["headers"]["Authorization"], "Bearer SECRET")
        self.assertIn("KernelPilot", captured["headers"]["User-agent"])
        self.assertEqual(captured["headers"]["Accept"], "application/json")
        self.assertEqual(captured["body"]["model"], "gpt-5.5")
        self.assertEqual(captured["body"]["input"], "Return JSON")
        self.assertEqual(captured["body"]["text"]["format"]["type"], "json_schema")
        self.assertEqual(captured["body"]["text"]["format"]["name"], "generator_output")

    def test_run_json_sends_strict_object_schema_with_nested_additional_properties_false(self):
        captured = {}

        def fake_urlopen(request, timeout):
            captured["body"] = json.loads(request.data.decode("utf-8"))
            return _FakeHTTPResponse({"output_text": "{\"next_action\":\"optimize\"}"})

        schema = {
            "type": "object",
            "properties": {
                "next_action": {"type": "string"},
                "operator_application": {
                    "type": "object",
                    "properties": {
                        "operator_id": {"type": "string"},
                        "operator_params": {
                            "type": "object",
                            "properties": {"block_size": {"type": "integer"}},
                        },
                    },
                },
                "resource_requests": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "tool_name": {"type": "string"},
                            "arguments": {"type": "object", "additionalProperties": True},
                        },
                    },
                },
                "freeform_params": {"type": "object"},
            },
            "required": ["next_action"],
        }

        runtime = OpenAICompatibleRuntime(
            base_url="https://example.test/v1",
            model="gpt-5.5",
            api_key="SECRET",
            urlopen=fake_urlopen,
        )

        runtime.run_json("Return JSON", schema, role="planner")

        sent_schema = captured["body"]["text"]["format"]["schema"]
        operator_schema = sent_schema["properties"]["operator_application"]
        params_schema = operator_schema["properties"]["operator_params"]
        request_item_schema = sent_schema["properties"]["resource_requests"]["items"]
        arguments_schema = request_item_schema["properties"]["arguments"]
        freeform_schema = sent_schema["properties"]["freeform_params"]
        self.assertIsNone(schema.get("additionalProperties"))
        self.assertFalse(sent_schema["additionalProperties"])
        self.assertFalse(operator_schema["additionalProperties"])
        self.assertFalse(params_schema["additionalProperties"])
        self.assertFalse(request_item_schema["additionalProperties"])
        self.assertFalse(arguments_schema["additionalProperties"])
        self.assertFalse(freeform_schema["additionalProperties"])
        self.assertEqual(sent_schema["required"], list(sent_schema["properties"].keys()))
        self.assertEqual(operator_schema["required"], list(operator_schema["properties"].keys()))
        self.assertEqual(request_item_schema["required"], list(request_item_schema["properties"].keys()))
        self.assertEqual(arguments_schema["properties"], {})
        self.assertEqual(arguments_schema["required"], [])
        self.assertEqual(freeform_schema["properties"], {})
        self.assertEqual(freeform_schema["required"], [])

    def test_run_json_parses_chat_completion_content_for_compatible_servers(self):
        runtime = OpenAICompatibleRuntime(
            base_url="https://example.test/v1",
            model="gpt-5.5",
            api_key="SECRET",
            urlopen=lambda request, timeout: _FakeHTTPResponse(
                {"choices": [{"message": {"content": "{\"tool_calls\":[]}"}}]}
            ),
        )

        payload = runtime.run_json(
            "Return JSON",
            {"type": "object", "properties": {"tool_calls": {"type": "array"}}, "required": ["tool_calls"]},
        )

        self.assertEqual(payload, {"tool_calls": []})

    def test_http_403_is_external_service_error_and_redacts_api_key(self):
        def fake_urlopen(request, timeout):
            raise HTTPError(
                url=request.full_url,
                code=403,
                msg="Forbidden",
                hdrs={},
                fp=io.BytesIO(b"provider rejected SECRET_TOKEN"),
            )

        runtime = OpenAICompatibleRuntime(
            base_url="https://example.test/v1",
            model="gpt-5.5",
            api_key="SECRET_TOKEN",
            urlopen=fake_urlopen,
        )

        with self.assertRaises(AgentRuntimeError) as caught:
            runtime.run_json("Return JSON", {"type": "object"})

        self.assertEqual(caught.exception.category, "external_service")
        self.assertEqual(caught.exception.status_code, 403)
        self.assertFalse(caught.exception.retryable)
        self.assertNotIn("SECRET_TOKEN", str(caught.exception))

    def test_http_error_metadata_includes_redacted_schema_and_response_diagnostics(self):
        def fake_urlopen(request, timeout):
            raise HTTPError(
                url=request.full_url,
                code=400,
                msg="Bad Request",
                hdrs={},
                fp=io.BytesIO(b'{"error":{"message":"bad schema for SECRET_TOKEN"}}'),
            )

        runtime = OpenAICompatibleRuntime(
            base_url="https://example.test/v1",
            model="gpt-5.5",
            api_key="SECRET_TOKEN",
            urlopen=fake_urlopen,
            max_attempts=1,
        )

        with self.assertRaises(AgentRuntimeError) as caught:
            runtime.run_json(
                "Return JSON",
                {"type": "object", "properties": {"next_action": {"type": "string"}}},
                role="planner",
            )

        metadata = caught.exception.metadata
        self.assertEqual(metadata["role"], "planner")
        self.assertEqual(metadata["schema_name"], "planner_output")
        self.assertTrue(metadata["strict_schema"])
        self.assertEqual(metadata["status_code"], 400)
        self.assertFalse(metadata["retryable"])
        self.assertIn("bad schema", metadata["response_body_excerpt"])
        self.assertNotIn("SECRET_TOKEN", metadata["response_body_excerpt"])
        self.assertIn("request_body_bytes", metadata)
        self.assertIn("request_body_sha256", metadata)
        self.assertIn("response_body_sha256", metadata)

    def test_timeout_is_typed_runtime_timeout(self):
        def fake_urlopen(request, timeout):
            raise socket.timeout("timed out")

        runtime = OpenAICompatibleRuntime(
            base_url="https://example.test/v1",
            model="gpt-5.5",
            api_key="SECRET",
            urlopen=fake_urlopen,
        )

        with self.assertRaises(AgentRuntimeTimeoutError) as caught:
            runtime.run_json("Return JSON", {"type": "object"}, timeout_sec=1)

        self.assertEqual(caught.exception.category, "external_service")
        self.assertTrue(caught.exception.retryable)
        self.assertEqual(caught.exception.metadata["failure_reason"], "runtime_timeout")
        self.assertEqual(caught.exception.metadata["timeout_sec"], 1)

    def test_invalid_json_text_is_typed_parse_error(self):
        runtime = OpenAICompatibleRuntime(
            base_url="https://example.test/v1",
            model="gpt-5.5",
            api_key="SECRET",
            urlopen=lambda request, timeout: _FakeHTTPResponse({"output_text": "not json"}),
        )

        with self.assertRaises(AgentRuntimeParseError):
            runtime.run_json("Return JSON", {"type": "object"})

    def test_schema_invalid_output_is_retried_and_metadata_records_attempts(self):
        calls = []

        def fake_urlopen(request, timeout):
            calls.append(json.loads(request.data.decode("utf-8"))["input"])
            if len(calls) == 1:
                return _FakeHTTPResponse({"output_text": "{\"summary\":\"missing code\"}"})
            return _FakeHTTPResponse({"output_text": "{\"code\":\"print('ok')\"}"})

        runtime = OpenAICompatibleRuntime(
            base_url="https://example.test/v1",
            model="gpt-5.5",
            api_key="SECRET",
            urlopen=fake_urlopen,
            max_attempts=2,
            sleep_fn=lambda seconds: None,
        )

        payload = runtime.run_json(
            "Return JSON",
            {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
            role="generator",
        )

        self.assertEqual(payload, {"code": "print('ok')"})
        self.assertEqual(len(calls), 2)
        self.assertIn("Previous attempt failed", calls[1])
        self.assertEqual(runtime.last_call_metadata["attempt_count"], 2)
        self.assertEqual(runtime.last_call_metadata["status"], "success")
        self.assertEqual(runtime.last_call_metadata["runtime_backend"], "direct_llm")

    def test_retryable_http_error_is_retried_before_success(self):
        call_count = 0

        def fake_urlopen(request, timeout):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise HTTPError(url=request.full_url, code=429, msg="Too Many Requests", hdrs={}, fp=io.BytesIO(b"busy"))
            return _FakeHTTPResponse({"output_text": "{\"code\":\"print('ok')\"}"})

        runtime = OpenAICompatibleRuntime(
            base_url="https://example.test/v1",
            model="gpt-5.5",
            api_key="SECRET",
            urlopen=fake_urlopen,
            max_attempts=2,
            sleep_fn=lambda seconds: None,
        )

        payload = runtime.run_json("Return JSON", {"type": "object", "required": ["code"]})

        self.assertEqual(payload["code"], "print('ok')")
        self.assertEqual(call_count, 2)
        self.assertEqual(runtime.last_call_metadata["attempt_count"], 2)
        self.assertEqual(runtime.last_call_metadata["status"], "success")
        self.assertNotIn("error_category", runtime.last_call_metadata)
        self.assertNotIn("status_code", runtime.last_call_metadata)
        self.assertNotIn("retryable", runtime.last_call_metadata)
        self.assertEqual(runtime.last_call_metadata["recovered_error_category"], "external_service")


class RuntimeToolResultTests(unittest.TestCase):
    def test_generate_candidate_preserves_external_service_runtime_metadata(self):
        with patch.object(
            tools,
            "generate_candidate_with_llm",
            side_effect=AgentRuntimeError("provider rejected", category="external_service", status_code=403),
        ):
            result = tools.generate_candidate("relu", "inline_cuda_elementwise_kernel", "llm")

        self.assertFalse(result.ok)
        self.assertEqual(result.stage, "generate_candidate")
        self.assertEqual(result.payload["status"], "external_service_failed")
        self.assertEqual(result.payload["error_category"], "external_service")
        self.assertEqual(result.payload["status_code"], 403)
        self.assertFalse(result.payload["retryable"])

    def test_generate_candidate_preserves_success_runtime_metadata_in_tool_payload_and_agent_role(self):
        runtime_metadata = {
            "runtime_backend": "direct_llm",
            "provider": "openai_compatible",
            "attempt_count": 2,
            "elapsed_ms": 123,
            "status": "success",
        }

        with patch.object(
            tools,
            "generate_candidate_with_llm",
            return_value={
                "code": "print('ok')",
                "response_content": "print('ok')",
                "reasoning_content": "generated",
                "agent_runtime": runtime_metadata,
            },
        ):
            result = tools.generate_candidate("relu", "inline_cuda_elementwise_kernel", "llm")

        self.assertTrue(result.ok)
        self.assertEqual(result.payload["agent_runtime"], runtime_metadata)
        self.assertEqual(result.payload["agent_role"]["runtime"], runtime_metadata)


class RoleRuntimeMetadataPropagationTests(unittest.TestCase):
    def test_planner_agent_role_preserves_llm_runtime_metadata(self):
        runtime_metadata = {
            "runtime_backend": "direct_llm",
            "provider": "openai_compatible",
            "attempt_count": 1,
            "status": "success",
        }

        with patch(
            "kernel_agent.planner.plan_next_round_with_llm",
            return_value={
                "next_action": "stop",
                "strategy": "",
                "seed_candidate_ids": [],
                "rollback_candidate_id": None,
                "retrieve_experience": False,
                "retrieve_knowledge": False,
                "resource_requests": [],
                "notes": [],
                "agent_runtime": runtime_metadata,
            },
        ):
            decision = plan_next_round(
                task_name="relu",
                task_family="activation",
                round_id=1,
                model="llm",
                critic_feedback={"next_action": "stop"},
                selection_summary={},
                population_summary={},
            )

        self.assertEqual(decision["agent_role"]["runtime"], runtime_metadata)

    def test_planner_fallback_after_error_preserves_last_runtime_metadata(self):
        runtime_metadata = {
            "runtime_backend": "direct_llm",
            "provider": "openai_compatible",
            "status": "failed",
            "error_category": "external_service",
            "status_code": 500,
        }

        with patch(
            "kernel_agent.planner.plan_next_round_with_llm",
            side_effect=AgentRuntimeError("provider failed", category="external_service", status_code=500),
        ), patch(
            "kernel_agent.planner.get_last_runtime_metadata",
            return_value=runtime_metadata,
        ):
            decision = plan_next_round(
                task_name="relu",
                task_family="activation",
                round_id=1,
                model="llm",
                critic_feedback={"next_action": "repair", "error_type": "correctness_error"},
                selection_summary={"seed_candidate_ids": ["relu-c000"]},
                population_summary={},
            )

        self.assertEqual(decision["agent_role"]["status"], "fallback_after_error")
        self.assertEqual(decision["agent_role"]["runtime"], runtime_metadata)


if __name__ == "__main__":
    unittest.main()
