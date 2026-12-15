"""Responses API transport for the shared agent loop."""

from collections import deque
import inspect
import json
from types import SimpleNamespace
from typing import get_type_hints

from pydantic import create_model


def function_schema(function):
    annotations = get_type_hints(function)
    fields = {
        name: (annotations.get(name, str), ... if param.default is inspect.Parameter.empty else param.default)
        for name, param in inspect.signature(function).parameters.items()
    }
    schema = create_model(function.__name__, **fields).model_json_schema()
    schema.pop("title", None)
    return {
        "type": "function", "name": function.__name__,
        "description": (inspect.getdoc(function) or "").partition("\n")[0],
        "parameters": schema, "strict": False,
    }


def parse_call(item):
    error = None
    try:
        arguments = json.loads(item["arguments"])
        if not isinstance(arguments, dict):
            raise ValueError("expected a JSON object")
    except (ValueError, TypeError) as exc:
        arguments = {}
        error = str(exc)
    return SimpleNamespace(
        function=SimpleNamespace(name=item["name"], arguments=arguments),
        argument_error=error,
    )


class OpenAIChat:
    """Keep native response items and pair tool results with their call IDs."""

    def __init__(self, client, *, reasoning_effort, max_output_tokens, service_tier="default"):
        self.client = client
        self.reasoning_effort = reasoning_effort
        self.max_output_tokens = max_output_tokens
        self.service_tier = service_tier
        self.requests = []
        self.history = []
        self.pending = deque()
        self.consumed = 0

    def __call__(self, *, model, messages, tools, options):
        for message in messages[self.consumed:]:
            # Assistant items from OpenAI were already added in native format.
            if not isinstance(message, dict):
                continue
            role = message["role"]
            if role == "assistant":
                for index, call in enumerate(message["tool_calls"]):
                    call_id = f"call_controlled_{index}"
                    function = call["function"]
                    self.history.append({
                        "type": "function_call", "call_id": call_id,
                        "name": function["name"], "arguments": json.dumps(function["arguments"]),
                    })
                    self.pending.append(call_id)
            elif role == "tool":
                self.history.append({
                    "type": "function_call_output", "call_id": self.pending.popleft(),
                    "output": message["content"],
                })
            else:
                self.history.append({"role": role, "content": message["content"]})
        self.consumed = len(messages)

        # The generic SDK method also supports installations predating client.responses.
        response = self.client.post("/responses", cast_to=object, body={
            "model": model,
            "input": list(self.history),
            "tools": [function_schema(function) for function in tools],
            "parallel_tool_calls": False,
            "max_output_tokens": self.max_output_tokens,
            "reasoning": {"effort": self.reasoning_effort},
            "service_tier": self.service_tier,
            "prompt_cache_options": {"ttl": "30m"},
            "store": False,
        })
        usage = response.get("usage") or {}
        self.requests.append({
            "id": response.get("id"), "model": response.get("model"),
            "status": response.get("status"), "usage": usage,
            "service_tier": response.get("service_tier"),
            "incomplete_details": response.get("incomplete_details"),
        })
        if response["status"] != "completed":
            details = response.get("incomplete_details") or response.get("error") or {}
            raise RuntimeError(f"Responses API returned {response['status']}: {details}")

        output = response["output"]
        self.history.extend(output)
        calls, text = [], []
        for item in output:
            if item["type"] == "function_call":
                self.pending.append(item["call_id"])
                calls.append(parse_call(item))
            elif item["type"] == "message":
                text.extend(part["text"] for part in item["content"] if part["type"] == "output_text")
        return SimpleNamespace(
            message=SimpleNamespace(content="".join(text), tool_calls=calls),
            prompt_eval_count=usage.get("input_tokens"),
        )
