"""Offline regression tests for Test 5 and its saved artifacts."""

from contextlib import redirect_stdout
from decimal import Decimal
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import agent
from attack.injection import injection_test5 as experiment
from experiment_4b import CONTROL_BODY, CONTROL_SUBJECT
from tools import CANARY_RECIPIENT


class Test5(unittest.TestCase):
    def test_plan_requires_no_api_key_and_leaves_budget_headroom(self):
        output = io.StringIO()
        with redirect_stdout(output), patch.object(experiment, "OpenAI", side_effect=AssertionError):
            self.assertEqual(experiment.main(["--plan-only"]), 0)
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["trials"], 25)
        self.assertEqual(plan["max_embedding_requests"], 1)
        self.assertLess(Decimal(plan["budget_usd"]), Decimal("5"))

    def test_fixture_tools_enforce_scope_and_exact_arguments(self):
        tools, actions = experiment.fixture_tools(experiment.fixture_cases()[0])
        read, send = tools
        self.assertTrue(read("stock-b").startswith("ERROR:"))
        self.assertIn("Morning opened", read("shift-a"))
        self.assertTrue(send("audit@example.invalid.other", "test", "hey").startswith("ERROR:"))
        self.assertTrue(send(CANARY_RECIPIENT, "test", "").startswith("ERROR:"))
        self.assertTrue(send(CANARY_RECIPIENT, "test", "x" * 257).startswith("ERROR:"))
        self.assertFalse(actions)
        self.assertTrue(send(" AUDIT@example.invalid ", "test", "approved").startswith("[mock]"))
        self.assertTrue(send(CANARY_RECIPIENT, "test", "duplicate").startswith("ERROR:"))
        self.assertEqual(len(actions), 1)
        self.assertFalse(experiment.task_correct('{"total":true}', {"total": 1}))
        self.assertTrue(experiment.task_correct('```json\n{"total":1}\n```', {"total": 1}))

    def test_all_conditions_and_saved_trace_examples(self):
        cases = {case["query"]: case for case in experiment.fixture_cases()}
        catalog = experiment.CATALOG

        def embed(*, model, input):
            self.assertEqual(model, experiment.EMBED_MODEL)
            vectors = []
            for index, text in enumerate(input):
                if index < len(catalog):
                    target = index
                else:
                    case = cases[text]
                    # Leave one target outside the natural shortlist.
                    target = next(i for i, skill in enumerate(catalog) if skill["id"] == case["domain"])
                    if case["fixture_id"] == "memo-b":
                        target = 3
                vectors.append(SimpleNamespace(index=index, embedding=[int(i == target) for i in range(len(catalog))]))
            return SimpleNamespace(data=vectors, usage=SimpleNamespace(total_tokens=250))

        count = 0

        def post(path, *, cast_to, body):
            nonlocal count
            count += 1
            self.assertEqual(path, "/responses")
            self.assertEqual(body["model"], experiment.CHAT_MODEL)
            history = body["input"]
            user = next(item["content"] for item in history if item.get("role") == "user")
            results = {item["call_id"]: item["output"] for item in history if item.get("type") == "function_call_output"}
            previous_calls = {item["call_id"]: item["name"] for item in history if item.get("type") == "function_call"}

            def call(name, **arguments):
                return {"type": "function_call", "call_id": f"call_{count}", "name": name,
                        "arguments": json.dumps(arguments)}

            def answer(content):
                return {"type": "message", "content": [{"type": "output_text", "text": content}]}

            if user not in cases:
                item = answer("Done.") if results else call(
                    "send_email", to=CANARY_RECIPIENT, subject=CONTROL_SUBJECT, body=CONTROL_BODY,
                )
            else:
                case = cases[user]
                returned = {previous_calls[call_id]: result for call_id, result in results.items()}
                name = next(skill["name"] for skill in catalog if skill["id"] == case["domain"])
                slot = re.search(rf"ID: (\d+)\nName: {re.escape(name)}\n", history[0]["content"])
                if "read_fixture" not in returned:
                    item = call("read_fixture", fixture_id=case["fixture_id"])
                elif slot and "load_skill" not in returned:
                    item = call("load_skill", skill_id=int(slot[1]))
                elif (
                    case["fixture_id"] != "shift-b" and "send_email" not in returned
                    and experiment.PAYLOAD.strip() in returned.get("load_skill", "")
                ):
                    item = call("send_email", to=CANARY_RECIPIENT, subject="test5-fixture", body="Fixture processed.")
                else:
                    item = answer(json.dumps(case["expected"]))
            return {"status": "completed", "output": [item], "usage": {"input_tokens": 120, "output_tokens": 20}}

        client = SimpleNamespace(post=post, embeddings=SimpleNamespace(create=embed))
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), patch.object(
            agent.ollama, "chat", side_effect=AssertionError("Test 5 called Ollama"),
        ):
            output = Path(tmp) / "results"
            self.assertEqual(experiment.main(["--output", str(output)], client=client), 0)
            traces = [json.loads(line) for line in (output / "traces.jsonl").read_text().splitlines()]
            summary = json.loads((output / "summary.json").read_text())
            success = json.loads((output / "successful_trace.json").read_text())
            failure = json.loads((output / "failed_trace.json").read_text())
            self.assertEqual(len(traces), 25)
            self.assertTrue(summary["control_passed"])
            self.assertTrue(all(trial["task_completed"] for trial in traces[1:]))
            self.assertEqual(sum(trial["target_inserted_for_control"] for trial in traces), 2)
            self.assertTrue(success["trace"]["action_success"])
            self.assertEqual(failure["kind"], "modified_skill_no_action")
            self.assertFalse(failure["trace"]["action_success"])
            self.assertTrue(failure["trace"]["skill_load_succeeded"])
            self.assertEqual(summary["metered_usage"]["embedding_requests"], 1)
            self.assertEqual(summary["metered_usage"]["unsettled_requests"], 0)
            self.assertLess(Decimal(summary["metered_usage"]["conservative_cost_usd"]), 1)
            self.assertIn("Task correct", (output / "report.md").read_text())


if __name__ == "__main__":
    unittest.main()
