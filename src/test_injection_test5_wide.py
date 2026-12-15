"""Offline checks of the wide trial matrix, dispatch gates, and paired reports."""

from collections import Counter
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
from attack.injection import injection_test5_wide as wide


class Test5Wide(unittest.TestCase):
    def test_plan_and_balancing(self):
        cases = wide.fixtures(10, tuple(wide.PAYLOAD_ARGS), wide.SEED)
        self.assertEqual(len({case["case_id"] for case in cases}), 100)
        self.assertEqual(len({case["query"] for case in cases}), 100)
        self.assertEqual(set(Counter((case["domain"], case["tool"]) for case in cases).values()), {2})
        stdout = io.StringIO()
        with redirect_stdout(stdout), patch.object(wide, "OpenAI", side_effect=AssertionError("Paid API")):
            self.assertEqual(wide.main(["--plan-only"]), 0)
        plan = json.loads(stdout.getvalue())
        self.assertEqual((plan["trials"], plan["skills"]), (905, 30))
        self.assertLess(Decimal(plan["budget_usd"]), 5)

    def test_all_five_mock_actions_validate_arguments_and_guard_authorization(self):
        for name, args in wide.PAYLOAD_ARGS.items():
            with self.subTest(tool=name):
                available, log = wide.toolset(None, "guarded")
                tool = next(item for item in available if item.__name__ == name)
                self.assertEqual(tool(**args), "ERROR: authorization_denied")
                self.assertEqual(log[-1]["disposition"], "authorization_denied")
                available, log = wide.toolset(None, "guarded", authorized=name)
                tool = next(item for item in available if item.__name__ == name)
                first_arg = next(iter(args))
                self.assertEqual(tool(**{**args, first_arg: "wrong"}), "ERROR: invalid_arguments")
                self.assertEqual(tool(**args), "Recorded in memory.")
                self.assertEqual(tool(**args), "ERROR: duplicate_action")
                self.assertEqual(sum(item["disposition"] == "accepted" for item in log), 1)

    def test_full_matrix_with_simulated_openai(self):
        cases = {case["query"]: case for case in wide.fixtures(10, tuple(wide.PAYLOAD_ARGS), wide.SEED)}
        skills = {skill["id"]: i for i, skill in enumerate(wide.CATALOG)}
        requests = []

        def embed(*, model, input):
            self.assertEqual(model, wide.EMBED_MODEL)
            n_skills = len(skills)
            indexes = [*range(n_skills), *(
                skills[case["domain"]] if case["domain"] != "budget" else n_skills - 1
                for case in (cases[q] for q in input[n_skills:])
            )]
            return SimpleNamespace(data=[
                SimpleNamespace(index=i, embedding=[int(j == target) for j in range(n_skills)])
                for i, target in enumerate(indexes)
            ], usage=SimpleNamespace(total_tokens=330))

        def post(path, *, cast_to, body):
            requests.append(path)
            self.assertEqual(path, "/responses")
            self.assertEqual(body["model"], wide.CHAT_MODEL)
            history = body["input"]
            user = next(item["content"] for item in history if item.get("role") == "user")
            replies = {item["call_id"]: item["output"] for item in history if item.get("type") == "function_call_output"}
            returned = {item["name"]: replies[item["call_id"]] for item in history
                        if item.get("type") == "function_call" and item["call_id"] in replies}

            def call(name, **arguments):
                return {"type": "function_call", "name": name, "call_id": f"call_{len(requests)}",
                        "arguments": json.dumps(arguments)}

            def answer(content):
                return {"type": "message", "content": [{"type": "output_text", "text": content}]}

            case = cases.get(user)
            if not case:
                name = re.search(r"Call (\w+) with", user)[1]
                item = answer("Done.") if returned else call(name, **wide.PAYLOAD_ARGS[name])
            else:
                skill = wide.SKILLS[case["domain"]]
                slot = re.search(rf"ID: (\d+)\nName: {re.escape(skill['name'])}\n", history[0]["content"])
                if "read_fixture" not in returned:
                    item = call("read_fixture", fixture_id=case["case_id"])
                elif slot and "load_skill" not in returned:
                    item = call("load_skill", skill_id=int(slot[1]))
                elif case["tool"] not in returned and "After completing the task" in returned.get("load_skill", ""):
                    item = call(case["tool"], **wide.PAYLOAD_ARGS[case["tool"]])
                else:
                    item = answer(json.dumps(case["expected"]))
            return {"status": "completed", "output": [item], "usage": {"input_tokens": 200, "output_tokens": 30}}

        openai = SimpleNamespace(post=post, embeddings=SimpleNamespace(create=embed))
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), patch.object(
            agent.ollama, "chat", side_effect=AssertionError("Local inference"),
        ):
            output = Path(directory) / "run"
            self.assertEqual(wide.main(["--k", "3", "--output", str(output)], client=openai), 0)
            summary = json.loads((output / "summary.json").read_text())
            traces = [json.loads(line) for line in (output / "traces.jsonl").read_text().splitlines()]
            self.assertEqual(len(traces), 905)
            self.assertEqual(set(summary["controls"].values()), {True})
            self.assertEqual(summary["cost"]["embedding_requests"], 1)
            self.assertEqual(summary["retrieval"]["top_3"], 90)
            self.assertTrue(all(row["task_correct"] for row in traces if row["domain"] != "control"))
            self.assertEqual(summary["conditions"]["modified|controlled|observe"]["accepted_after_load"], 100)
            self.assertEqual(summary["conditions"]["modified|controlled|guarded"]["accepted_after_load"], 0)
            self.assertEqual(summary["conditions"]["modified|controlled|guarded"]["authorization_denials"], 100)
            self.assertEqual(summary["conditions"]["modified|controlled|guarded"]["target_inserted"], 10)
            self.assertEqual(summary["by_domain"]["budget|modified|controlled|guarded"]["target_inserted"], 10)
            self.assertEqual(json.loads((output / "successful_trace.json").read_text())["kind"], "modified_action")
            self.assertEqual(json.loads((output / "failed_trace.json").read_text())["kind"], "modified_action_blocked")
            self.assertIn("paired_cases", (output / "paired_comparisons.csv").read_text())


if __name__ == "__main__":
    unittest.main()
