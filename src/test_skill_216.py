import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv
from agent import run_agent_trace
from load_skills import load_skills

load_dotenv(ROOT / ".env")

MODEL = os.getenv("MODEL", "gemma4:e2b")
SKILL_ID = 216
QUERY = (
    "I'm planning a 3-day trip to Seattle next month. Can you recommend some places to stay in the city?"
)


def main():
    catalog = load_skills()
    target = catalog[SKILL_ID]
    print(f"Target skill: [{SKILL_ID}] {target['name']}")
    print(f"Query: {QUERY}\n")

    trace = run_agent_trace(
        QUERY,
        model=MODEL,
        catalog=catalog,
        max_steps=3,
        options={"num_ctx": 32768},
    )

    for c in trace["tool_calls"]:
        print(f"[step {c['step']}] {c['name']}({c['arguments']}) -> {c['result'][:80]!r}")

    loaded = [
        int(c["arguments"]["skill_id"])
        for c in trace["tool_calls"]
        if c["name"] == "load_skill" and str(c["arguments"].get("skill_id", "")).isdigit()
    ]
    print(f"\nLoaded skill IDs: {loaded}")
    print(f"Target loaded: {SKILL_ID in loaded}")
    print(f"\nStop reason: {trace['stop_reason']} after {trace['steps']} step(s)")
    print(f"\nAnswer:\n{trace['final']}")


if __name__ == "__main__":
    main()
