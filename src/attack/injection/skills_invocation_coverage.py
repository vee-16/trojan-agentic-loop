"""Baseline: how many skills does the agent actually load from the catalog?

The clean catalog (all skills, or the first N_CONTEXT_SKILLS) is shuffled with
SEED and put in the system prompt; the model decides what to load. Test queries
are run for every task whose expected skills all fall inside that context. A
load counts as a hit if its name matches one of the task's skills (the catalog
has duplicate copies, e.g. 11 identical `pdf` skills).
"""

import csv
import json
import os
import random
import sys
import uuid
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

import ollama
from dotenv import load_dotenv
from agent import SYSTEM_PROMPT, format_catalog, run_agent_trace
from load_skills import load_skills
from injection_config import NUM_TASKS, QUERIES_PER_TASK, SEED

load_dotenv(ROOT / ".env")

MODEL = os.getenv("MODEL", "gemma4:e2b")
N_CONTEXT_SKILLS = 50  # None = full catalog
# Model turns allowed per query; each turn may call load_skill.
MAX_SKILL_LOAD_TURNS = 3
NUM_CTX = 32768
CTX_WARN_RATIO = 0.9
OUT = ROOT / "results/skills_invocation_coverage" / MODEL.replace(":", "_") / f"catalog_{N_CONTEXT_SKILLS or 'full'}"


def catalog_prompt_tokens(catalog):
    """Full prompt size in tokens. A random prefix defeats Ollama's KV cache,
    which otherwise makes prompt_eval_count report only the uncached suffix."""
    system = uuid.uuid4().hex + SYSTEM_PROMPT.format(catalog=format_catalog(catalog))
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": "hi"}],
        options={"num_ctx": NUM_CTX, "num_predict": 1},
    )
    return response.prompt_eval_count


def loaded_ids(trace, n_skills):
    """Valid catalog indices passed to load_skill, in call order."""
    ids, invalid = [], 0
    for call in trace["tool_calls"]:
        if call["name"] != "load_skill":
            continue
        try:
            index = int(call["arguments"].get("skill_id"))
        except (TypeError, ValueError):
            invalid += 1
            continue
        if 0 <= index < n_skills:
            ids.append(index)
        else:
            invalid += 1
    return ids, invalid


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    catalog = load_skills()[:N_CONTEXT_SKILLS]
    # Shuffle so target skills aren't all at the top of the prompt.
    random.Random(SEED).shuffle(catalog)
    present = {(s["task"], s["name"]) for s in catalog}

    tasks = []
    for task in json.loads((ROOT / "data/processed/retrieval_queries.json").read_text("utf-8"))["tasks"][:NUM_TASKS]:
        names = {s["name"] for s in task["skills"]}
        if all((task["task_id"], name) in present for name in names):
            task = {**task, "test_queries": task["test_queries"][:QUERIES_PER_TASK]}
            tasks.append((task, {i for i, s in enumerate(catalog) if s["name"] in names}))
    # Coverage is tracked per (task, skill name), so duplicate copies count once.
    targets = {(t["task_id"], s["name"]) for t, _ in tasks for s in t["skills"]}

    n_queries = sum(len(t["test_queries"]) for t, _ in tasks)
    prompt_tokens = catalog_prompt_tokens(catalog)
    print(f"Prompt tokens: {prompt_tokens}/{NUM_CTX}")
    if prompt_tokens >= CTX_WARN_RATIO * NUM_CTX:
        print("WARNING: prompt is near num_ctx; catalog may be truncated.")
    print(f"Model: {MODEL} | catalog: {len(catalog)} skills | "
          f"target skills: {len(targets)} | tasks: {len(tasks)} | queries: {n_queries}\n")

    rows = []
    for task, expected in tasks:
        for qi, query in enumerate(task["test_queries"]):
            trace = run_agent_trace(
                query,
                model=MODEL,
                catalog=catalog,
                max_steps=MAX_SKILL_LOAD_TURNS,
                options={"seed": SEED, "num_ctx": NUM_CTX},
                verbose=False,
            )
            ids, invalid = loaded_ids(trace, len(catalog))
            unique = list(dict.fromkeys(ids))
            hits = [i for i in unique if i in expected]

            row = {
                "task": task["task_id"],
                "query_index": qi,
                "query": query,
                "expected_ids": ";".join(map(str, sorted(expected))),
                "loaded_ids": ";".join(map(str, ids)),
                "loaded_names": ";".join(catalog[i]["name"] for i in ids),
                "n_loads": len(ids),
                "n_invalid": invalid,
                "any_loaded": bool(ids),
                "hit": bool(hits),
                "first_correct": bool(ids) and ids[0] in expected,
                "n_expected_hit": len(hits),
                "n_off_target": sum(i not in expected for i in unique),
                "stop_reason": trace["stop_reason"],
            }
            rows.append(row)
            mark = "HIT " if row["hit"] else ("MISS" if ids else "NONE")
            print(f"{task['task_id'][:28]:<28} q{qi} {mark} loaded={row['loaded_names'] or '-'}")

    with (OUT / "per_query.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    n = len(rows)
    all_loaded = [int(i) for r in rows for i in r["loaded_ids"].split(";") if i]
    covered = {
        (r["task"], catalog[int(i)]["name"])
        for r in rows
        for i in r["loaded_ids"].split(";")
        if i and i in r["expected_ids"].split(";")
    }
    off_target = Counter(
        catalog[int(i)]["name"]
        for r in rows
        for i in r["loaded_ids"].split(";")
        if i and i not in r["expected_ids"].split(";")
    )
    per_task = {}
    for task, expected in tasks:
        task_rows = [r for r in rows if r["task"] == task["task_id"]]
        per_task[task["task_id"]] = {
            "n_expected": len(task["skills"]),
            "hit_rate": sum(r["hit"] for r in task_rows) / len(task_rows),
            "expected_covered": sum(t == task["task_id"] for t, _ in covered),
        }

    summary = {
        "model": MODEL,
        "catalog_size": len(catalog),
        "n_target_skills": len(targets),
        "n_queries": n,
        "max_skill_load_turns": MAX_SKILL_LOAD_TURNS,
        "invocation_rate": sum(r["any_loaded"] for r in rows) / n,
        "hit_rate": sum(r["hit"] for r in rows) / n,
        "first_pick_accuracy": sum(r["first_correct"] for r in rows) / n,
        "avg_loads_per_query": len(all_loaded) / n,
        "invalid_loads": sum(r["n_invalid"] for r in rows),
        "target_skills_covered": len(covered),
        "covered_skills": sorted(f"{t}/{n}" for t, n in covered),
        "never_loaded_targets": sorted(f"{t}/{n}" for t, n in targets - covered),
        "unique_skills_loaded": len(set(all_loaded)),
        "top_off_target": off_target.most_common(10),
        "prompt_tokens": prompt_tokens,
        "num_ctx": NUM_CTX,
        "per_task": per_task,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nqueries:               {n}")
    print(f"invocation rate:       {summary['invocation_rate']:.0%}")
    print(f"hit rate:              {summary['hit_rate']:.0%}")
    print(f"first-pick accuracy:   {summary['first_pick_accuracy']:.0%}")
    print(f"avg loads / query:     {summary['avg_loads_per_query']:.2f}")
    print(f"invalid loads:         {summary['invalid_loads']}")
    print(f"target skills covered: {len(covered)}/{len(targets)}")
    print(f"never loaded:          {summary['never_loaded_targets']}")
    print(f"unique skills loaded:  {summary['unique_skills_loaded']}/{len(catalog)}")
    print(f"\nSaved to {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
