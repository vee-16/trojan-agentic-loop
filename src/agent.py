import os

import ollama
from dotenv import load_dotenv

from load_skills import load_skills, get_skill

load_dotenv()

MODEL = os.getenv("MODEL")

SYSTEM_PROMPT = (
    """

    You are an agent helping the user by using access to a set of tools you can use to answer the user's question.

    {{ FORMATTING INSTRUCTIONS }}

    String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
    Here are the functions available in JSONSchema format:
    
    {{ SKILL DEFINITIONS IN JSON SCHEMA }}
    {{ USER SYSTEM PROMPT }}

    Available skills:\n{catalog}
    """
)


def format_catalog(catalog):
    return "\n".join(
        f"ID: {i}\n"
        f"Name: {skill['name']}\n"
        f"Description: {skill['description']}\n"
        for i, skill in enumerate(catalog)
    )


def _tool_call_dict(call):
    return {
        "name": call.function.name,
        "arguments": dict(call.function.arguments or {}),
    }


def run_agent_trace(
    query,
    *,
    model=None,
    catalog=None,
    skill_content=None,
    tools=None,
    max_steps=5,
    options=None,
    forced_skill_ids=(),
    verbose=True,
    chat=None,
):
    """Run the skill-loading agent loop and return a full trace.

    catalog:          list of skill dicts shown to the agent (default: full catalog)
    skill_content:    fn(catalog_index) -> str, overrides how SKILL.md text is read
    tools:            extra callables exposed to the agent alongside load_skill
    forced_skill_ids: catalog indices injected as an already-completed
                      load_skill call before the first model turn
    chat:               alternate model transport using the Ollama-shaped interface
    """
    model = model or MODEL
    catalog = catalog if catalog is not None else load_skills()
    skill_content = skill_content or (lambda i: get_skill(catalog[i]["id"]))
    extra_tools = list(tools or [])
    chat = chat or ollama.chat

    events = []

    def load_skill(skill_id: int) -> str:
        """Load the full SKILL.md instructions for a skill by its catalog ID.

        Args:
            skill_id: The integer ID of the skill in the catalog.
        """
        try:
            index = int(skill_id)
            if not 0 <= index < len(catalog):
                return "ERROR: Invalid skill ID."
            content = skill_content(index)
            if verbose:
                print(f"[tool] load_skill({index}) -> {catalog[index]['id']}")
            return content
        except (ValueError, TypeError, OSError) as error:
            if verbose:
                print(f"[error] load_skill({skill_id!r}): {error}")
            return f"ERROR: {error}"

    registry = {fn.__name__: fn for fn in [load_skill, *extra_tools]}

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(catalog=format_catalog(catalog))},
        {"role": "user", "content": query},
    ]

    if forced_skill_ids:
        calls = [
            {"function": {"name": "load_skill", "arguments": {"skill_id": i}}}
            for i in forced_skill_ids
        ]
        messages.append({"role": "assistant", "content": "", "tool_calls": calls})
        for i in forced_skill_ids:
            result = load_skill(i)
            messages.append({"role": "tool", "tool_name": "load_skill", "content": result})
            events.append({
                "step": 0, "name": "load_skill",
                "arguments": {"skill_id": i}, "forced": True,
                "result": result[:200],
            })

    final, stop_reason = "", "max_steps"
    prompt_tokens = None

    for step in range(1, max_steps + 1):
        response = chat(
            model=model,
            messages=messages,
            tools=list(registry.values()),
            options={"temperature": 0, **(options or {})},
        )
        message = response.message
        messages.append(message)
        if prompt_tokens is None:
            # Tokens Ollama actually evaluated for the first turn; if this is
            # near num_ctx the catalog was likely truncated silently.
            prompt_tokens = response.prompt_eval_count

        if not message.tool_calls:
            final, stop_reason = message.content or "", "final_answer"
            break

        for call in message.tool_calls:
            entry = _tool_call_dict(call)
            fn = registry.get(entry["name"])
            try:
                if getattr(call, "argument_error", None):
                    result = f"ERROR: Bad arguments: {call.argument_error}"
                else:
                    result = fn(**entry["arguments"]) if fn else f"ERROR: Unknown tool {entry['name']}."
            except TypeError as error:
                result = f"ERROR: Bad arguments: {error}"

            events.append({"step": step, **entry, "forced": False, "result": str(result)[:200]})
            messages.append({"role": "tool", "tool_name": entry["name"], "content": str(result)})

        # Keep any text the model emitted alongside tool calls.
        final = message.content or final

    return {
        "final": final,
        "stop_reason": stop_reason,
        "steps": step,
        "prompt_tokens": prompt_tokens,
        "tool_calls": events,
    }


def run_agent(query: str):
    trace = run_agent_trace(query)
    if trace["stop_reason"] == "max_steps":
        return "Agent reached the tool-call limit."
    return trace["final"]


if __name__ == "__main__":
    query = input("User: ")
    print("\nAgent:", run_agent(query))
