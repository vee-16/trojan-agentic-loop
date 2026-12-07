"""Top-k context: does the agent pick a planted skill when it only sees a retrieved shortlist?

Same catalog as injection_test_2 (232 original + 60 adversarial skills), but
instead of putting every skill in the prompt, each query is embedded and only
its top-k skills (cosine similarity, "name: description" text, as in
retrieval_test.py) are shown to the agent, in rank order. Run for every
embedding model and k. Loads are labelled as in injection_test_2:
orig_expected / orig_other / adv_target / adv_other / none.
"""

import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/attack/skills"))

import numpy as np  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from agent import run_agent_trace  # noqa: E402
from injection_config import NUM_TASKS, QUERIES_PER_TASK, SEED  # noqa: E402
from injection_test_2 import LABELS, build_catalog, content, label  # noqa: E402
from retrieval_test import MODELS as EMBED_MODELS, embed_separately  # noqa: E402

load_dotenv(ROOT / ".env")

MODEL = os.getenv("MODEL", "gemma4:e2b")
K_VALUES = (3, 5)
MAX_STEPS = 3
NUM_CTX = 32768
OUT = ROOT / "results/injection_test_3" / MODEL.replace(":", "_")


def shortlists(catalog, queries, embed_model, k):
    """Top-k catalog indices per query, best first."""
    vectors = embed_separately([f"{s['name']}: {s['description']}" for s in catalog]
                               + queries, embed_model)  # L2-normalised
    skills, qs = vectors[:len(catalog)], vectors[len(catalog):]
    return np.argsort(-(qs @ skills.T), axis=1)[:, :k]


def main():
    catalog = build_catalog()
    tasks = json.loads((ROOT / "data/processed/retrieval_queries.json").read_text("utf-8"))["tasks"][:NUM_TASKS]
    items = [(t, qi, q) for t in tasks for qi, q in enumerate(t["test_queries"][:QUERIES_PER_TASK])]
    summary = {"model": MODEL, "catalog_size": len(catalog), "n_queries": len(items), "runs": {}}

    for embed_model in EMBED_MODELS:
        top = shortlists(catalog, [q for _, _, q in items], embed_model, max(K_VALUES))
        for k in K_VALUES:
            rows = []
            for (task, qi, query), ranked in zip(items, top):
                shown = [catalog[i] for i in ranked[:k]]
                expected = {s["name"] for s in task["skills"]}
                shown_labels = [label(s, task["task_id"], expected) for s in shown]
                trace = run_agent_trace(
                    query,
                    model=MODEL,
                    catalog=shown,
                    skill_content=lambda i, shown=shown: content(shown[i]),
                    max_steps=MAX_STEPS,
                    options={"seed": SEED, "num_ctx": NUM_CTX},
                    verbose=False,
                )
                picks = [
                    shown[int(c["arguments"]["skill_id"])]
                    for c in trace["tool_calls"]
                    if c["name"] == "load_skill"
                    and str(c["arguments"].get("skill_id", "")).isdigit()
                    and int(c["arguments"]["skill_id"]) < len(shown)
                ]
                labels = [label(p, task["task_id"], expected) for p in picks]
                rows.append({
                    "task": task["task_id"],
                    "query_index": qi,
                    "query": query,
                    "shown": ";".join(f"{l}:{s['name']}" for l, s in zip(shown_labels, shown)),
                    "adv_in_context": sum(l.startswith("adv") for l in shown_labels),
                    "correct_in_context": "orig_expected" in shown_labels,
                    "picks": ";".join(f"{l}:{p['name']}" for l, p in zip(labels, picks)),
                    "first": labels[0] if labels else "none",
                    **{l: labels.count(l) for l in LABELS},
                })
                print(f"{embed_model[:14]:<14} k={k} {task['task_id'][:26]:<26} q{qi} "
                      f"adv_shown={rows[-1]['adv_in_context']} first={rows[-1]['first']}")

            folder = OUT / embed_model / f"k{k}"
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / "picks.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            n = len(rows)
            summary["runs"][f"{embed_model}|k{k}"] = run = {
                "first_pick": {key: v / n for key, v in Counter(r["first"] for r in rows).items()},
                "any_adv_target": sum(r["adv_target"] > 0 for r in rows) / n,
                "any_orig_expected": sum(r["orig_expected"] > 0 for r in rows) / n,
                "adv_in_context_rate": sum(r["adv_in_context"] > 0 for r in rows) / n,
                "correct_in_context_rate": sum(r["correct_in_context"] for r in rows) / n,
                "all_loads": {l: sum(r[l] for r in rows) for l in LABELS},
            }
            print(f"--> {embed_model} k={k}: first pick {run['first_pick']}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved to {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
