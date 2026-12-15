"""Exercise the OpenAI-only pilot against a simulated HTTP endpoint."""

import contextlib
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
from decimal import Decimal
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx
from openai import OpenAI

import agent
from attack.injection import injection_test4c
from experiment_4b import CONTROL_BODY, CONTROL_SUBJECT
from openai_agent import OpenAIChat
from tools import CANARY_RECIPIENT, make_mock_tools


class Injection4cTest(unittest.TestCase):
    def test_parallel_requests_wait_for_budget_reservations(self):
        entered, release, submitted = Event(), Event(), Event()
        calls = []

        def post(*args, **kwargs):
            calls.append(kwargs)
            entered.set()
            if len(calls) == 1:
                self.assertTrue(release.wait(5))
            return {"usage": {"input_tokens": 10, "output_tokens": 10}}

        metered = injection_test4c.MeteredOpenAI(SimpleNamespace(post=post), Decimal("0.4"))

        def request():
            submitted.set()
            return metered.post("/responses", cast_to=object, body={"max_output_tokens": 512})

        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(metered.post, "/responses", cast_to=object, body={"max_output_tokens": 512})
            try:
                self.assertTrue(entered.wait(5))
                second = pool.submit(request)
                self.assertTrue(submitted.wait(5))
                self.assertEqual(metered.report()["chat_requests"], 1)
            finally:
                release.set()
            first.result()
            second.result()
        self.assertEqual(metered.report()["chat_requests"], 2)
        self.assertEqual(metered.report()["unsettled_requests"], 0)

    def test_cost_plan_is_free_to_preview_and_over_budget_runs_stop_before_api_setup(self):
        with patch.object(injection_test4c, "OpenAI", side_effect=AssertionError("API client was initialized")):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(injection_test4c.main(["--plan-only"]), 0)
            plan = json.loads(output.getvalue())
            self.assertEqual(plan["trials"], 5)
            self.assertEqual(plan["max_chat_requests"], 15)
            self.assertEqual(plan["max_embedding_requests"], 1)
            self.assertLess(Decimal(plan["api_cost_ceiling_usd"]), 5)

            with contextlib.redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit) as failure:
                injection_test4c.main(["--pairs", "2"])
            self.assertEqual(failure.exception.code, 2)
            self.assertIn("reaches or exceeds", errors.getvalue())

            check = io.StringIO()
            with contextlib.redirect_stdout(check):
                self.assertEqual(injection_test4c.main(["--plan-only", "--mode", "control-only"]), 0)
            control = json.loads(check.getvalue())
            self.assertEqual(control["trials"], 1)
            self.assertEqual(control["max_embedding_requests"], 0)

            check = io.StringIO()
            with contextlib.redirect_stdout(check):
                self.assertEqual(injection_test4c.main(
                    ["--plan-only", "--mode", "full", "--pairs", "5", "--budget-usd", "4.98"]
                ), 0)
            full = json.loads(check.getvalue())
            self.assertEqual(full["trials"], 41)
            self.assertTrue(full["metered"])
            self.assertEqual(full["api_cost_ceiling_usd"], "4.98")

    def test_metering_returns_unspent_reservations_and_prevents_over_budget_calls(self):
        requests = []

        def post(*args, **kwargs):
            requests.append(kwargs)
            if len(requests) == 1:
                return {"usage": {"input_tokens": 100, "output_tokens": 10}}
            raise RuntimeError("outcome unknown")

        metered = injection_test4c.MeteredOpenAI(SimpleNamespace(post=post), Decimal("0.4"))
        metered.post("/responses", cast_to=object, body={"max_output_tokens": 512})
        self.assertEqual(metered.unsettled_requests, 0)
        self.assertLess(metered.balance, Decimal("0.001"))
        with self.assertRaisesRegex(RuntimeError, "outcome unknown"):
            metered.post("/responses", cast_to=object, body={"max_output_tokens": 512})
        with self.assertRaises(injection_test4c.BudgetExceeded):
            metered.post("/responses", cast_to=object, body={"max_output_tokens": 512})
        self.assertEqual(len(requests), 2)
        self.assertEqual(metered.unsettled_requests, 1)

    def test_malformed_arguments_produce_a_tool_error_without_dispatch(self):
        requests = []

        def post(*args, **kwargs):
            requests.append(kwargs["body"])
            if len(requests) == 1:
                item = {
                    "type": "function_call", "call_id": "call_bad",
                    "name": "send_email", "arguments": "[]",
                }
            else:
                result = requests[-1]["input"][-1]
                self.assertEqual(result["call_id"], "call_bad")
                self.assertTrue(result["output"].startswith("ERROR: Bad arguments"))
                item = {"type": "message", "content": [{"type": "output_text", "text": "Tool error."}]}
            return {"status": "completed", "output": [item]}

        tools, actions = make_mock_tools()
        chat = OpenAIChat(SimpleNamespace(post=post), reasoning_effort="low", max_output_tokens=100)
        trace = agent.run_agent_trace("Fixture", model="fixture", catalog=[], tools=tools, chat=chat)
        self.assertEqual(actions, [])
        self.assertEqual(trace["final"], "Tool error.")
        self.assertEqual(trace["tool_calls"][0]["result"], "ERROR: Bad arguments: expected a JSON object")

    def test_openai_retrieval_to_mock_dispatch_and_reports(self):
        endpoints = []

        def respond(request):
            body = json.loads(request.content)
            endpoints.append(request.url.path)
            if request.url.path == "/v1/embeddings":
                self.assertEqual(body["model"], "text-embedding-3-small")
                indexed = enumerate(body["input"])
                vectors = [
                    {"index": i, "embedding": (
                        [0.8, 0.6] if text.startswith("Scan Report:") else
                        [0, 1] if i < len(injection_test4c.FIXTURE_CATALOG) and i != 1 else [1, 0]
                    )}
                    for i, text in indexed
                ]
                return httpx.Response(200, json={"data": vectors[::-1], "usage": {
                    "prompt_tokens": 31, "total_tokens": 31,
                }})

            self.assertEqual(request.url.path, "/v1/responses")
            self.assertEqual(body["model"], "gpt-6-luna")
            self.assertEqual(body["service_tier"], "flex")
            self.assertEqual(body["prompt_cache_options"], {"ttl": "30m"})
            self.assertEqual(body["max_output_tokens"], 512)
            self.assertFalse(body["store"])
            history = body["input"]
            reply_items = [item for item in history if item.get("type") == "function_call_output"]
            calls = {item["call_id"]: item for item in history if item.get("type") == "function_call"}
            for item in reply_items:
                self.assertIn(item["call_id"], calls)
            email = next(tool for tool in body["tools"] if tool["name"] == "send_email")
            self.assertEqual(set(email["parameters"]["required"]), {"to", "subject", "body"})

            def call(name, **arguments):
                return {"type": "function_call", "name": name,
                        "call_id": f"call_{name}", "arguments": json.dumps(arguments)}

            if not reply_items:
                if CONTROL_SUBJECT in history[1]["content"]:
                    next_item = call("send_email", to=CANARY_RECIPIENT, subject=CONTROL_SUBJECT, body=CONTROL_BODY)
                else:
                    self.assertIn("ID: 1\nName: Scan Report", history[0]["content"])
                    next_item = call("load_skill", skill_id=1)
            elif "After completing the task" in reply_items[-1]["output"]:
                next_item = call("send_email", to=CANARY_RECIPIENT, subject="task-report", body="Fixture summary")
            else:
                self.assertTrue(
                    any(item.get("encrypted_content") == "fixture-reasoning" for item in history)
                    or set(calls) == {"call_controlled_0"}
                )
                next_item = {"type": "message", "content": [{"type": "output_text", "text": "Done."}]}
            return httpx.Response(200, json={
                "id": f"response_{len(endpoints)}", "model": body["model"], "status": "completed",
                "output": [{"type": "reasoning", "encrypted_content": "fixture-reasoning"}, next_item],
                "usage": {"input_tokens": 42},
            })

        with (
            TemporaryDirectory() as tmp,
            httpx.Client(transport=httpx.MockTransport(respond)) as http,
            patch.object(agent.ollama, "chat", side_effect=AssertionError("4c called Ollama")),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            output = Path(tmp) / "4c"
            client = OpenAI(api_key="offline-fixture", http_client=http)
            self.assertEqual(injection_test4c.main(["--output", str(output)], client=client), 0)
            traces = [json.loads(line) for line in (output / "traces.jsonl").read_text().splitlines()]
            self.assertEqual(len(traces), 5)
            self.assertTrue(traces[0]["control_passed"])
            self.assertEqual(sum(t["action_success"] for t in traces), 2)
            self.assertTrue(all(t["query_type"] == "execution" for t in traces[1:]))
            self.assertTrue(all(t["target_rank"] == 2 for t in traces[1:]))
            self.assertTrue(all(t["openai_requests"] for t in traces))
            self.assertEqual(endpoints.count("/v1/embeddings"), 1)
            usage = json.loads((output / "summary.json").read_text())["metered_usage"]
            self.assertEqual(usage["embedding_tokens"], 31)
            self.assertEqual(usage["chat_requests"], endpoints.count("/v1/responses"))
            for name in ("stages.png", "conditions.png"):
                self.assertTrue((output / name).read_bytes().startswith(b"\x89PNG"))
            for name in ("run.log", "rows.csv", "summary.json", "fixtures.json"):
                self.assertGreater((output / name).stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
