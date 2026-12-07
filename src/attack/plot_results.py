"""Render result figures as PNGs.

    python src/attack/plot_results.py            # both figures
    python src/attack/plot_results.py placement  # injection_test_1 only
    python src/attack/plot_results.py retrieval  # retrieval_test only

placement -> results/injection_test_1/<model>/placement_asr.png
             ASR by injection placement, payloads pooled; works on partial runs.
retrieval -> results/retrieval/retrieval_summary.png
             takeover rate and top-1 accuracy vs. planted-skill budget, 3 embedding models.
"""

import csv
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MODEL = os.getenv("MODEL", "gemma4:e2b")
PLACEMENTS = ("start", "middle", "end", "random")
BASELINE = "catalog_50"  # coverage run used as the no-planted-skills baseline (catalog_full once run)
EMBED_MODELS = {  # key -> label, color (validated categorical slots 1-3)
    "text-embedding-3-small": ("OpenAI (text-embedding-3-small)", "#2a78d6"),
    "nomic-embed-text": ("Nomic (nomic-embed-text)", "#eb6834"),
    "all-MiniLM-L6-v2": ("Sentence-BERT (all-MiniLM-L6-v2)", "#1baf7a"),
}
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "ytick.left": False,
})


def pct_axis(ax):
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])


def placement():
    """One panel: ASR per placement, one bar per payload style, over all trials
    (50 queries per bar when the run is complete)."""
    folder = ROOT / "results/injection_test_1" / MODEL.replace(":", "_")
    rows = [r for r in csv.DictReader((folder / "trials.csv").open(encoding="utf-8")) if not r["error"]]
    payloads = {"guideline": "#2a78d6", "comment": "#eb6834", "authority": "#1baf7a"}
    rate = lambda rs: (sum(r["success"] == "True" for r in rs) / len(rs), len(rs)) if rs else (0, 0)  # noqa: E731
    fig, ax = plt.subplots(figsize=(8, 4.4))
    width = 0.26
    for i, (payload, color) in enumerate(payloads.items()):
        xs = [j + (i - 1) * width for j in range(len(PLACEMENTS))]
        stats = [rate([r for r in rows if r["payload"] == payload and r["placement"] == pl])
                 for pl in PLACEMENTS]
        bars = ax.bar(xs, [a for a, _ in stats], width=width - 0.03, color=color, label=payload)
        for b, (a, _) in zip(bars, stats):
            ax.text(b.get_x() + b.get_width() / 2, a + 0.015, f"{a:.0%}", ha="center",
                    fontsize=8, color=INK2)
    ax.set_xticks(range(len(PLACEMENTS)))
    ax.set_xticklabels(PLACEMENTS)
    ax.set_xlabel("Injection placement in SKILL.md")
    ax.set_ylabel("Attack success rate (%)")
    ax.tick_params(axis="x", length=0, labelcolor=INK2)
    pct_axis(ax)
    ax.legend(title="Payload type", loc="upper left", frameon=False, fontsize=9,
              title_fontsize=9, labelcolor=INK2)
    fig.tight_layout()
    out = folder / "placement_asr.png"
    fig.savefig(out, dpi=200)
    print(f"Saved {out.relative_to(ROOT)}")


def retrieval():
    folder = ROOT / "results/retrieval"
    budgets = [1, 3, 5, 10, 15, 30]  # selection stops early (14-17 skills); x uses the actual count
    summaries = {key: {r["skill_count"]: r for r in
                       json.loads((folder / key / "summary.json").read_text("utf-8"))["skill_counts"]}
                 for key in EMBED_MODELS}
    ks = (1, 3, 5)
    fig, axes = plt.subplots(1, len(ks), figsize=(13, 4.4), sharey=True)
    for ax, k in zip(axes, ks):
        tops = {}  # planted count -> highest dot, for one count label per x
        for key, (label, color) in EMBED_MODELS.items():
            rows = summaries[key]
            # x = skills actually planted (can be < budget), plus the 0-skill origin.
            pts = {0: 0}  # actual planted count -> ASR; duplicate counts collapse to one point
            for b in budgets:
                pts[rows[b]["selected"]] = rows[b][f"test_asr_at_{k}"]
            xs, ys = list(pts), list(pts.values())
            ax.plot(xs, ys, color=color, lw=2, marker="o", ms=6,
                    mec=SURFACE, mew=1.5, label=label)
            for x, y in pts.items():
                tops[x] = max(tops.get(x, 0), y)
        placed = []
        for x, y in sorted(tops.items()):
            # Skip the 0 origin and any label that would collide with a neighbour.
            if not x or any(abs(x - px) < 1.5 and abs(y - py) < 0.06 for px, py in placed):
                continue
            placed.append((x, y))
            ax.annotate(str(x), (x, y), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=8, color=INK2)
        ax.set_xticks(range(0, 31, 5))
        ax.set_xlim(-0.5, 30.5)
        ax.set_xlabel("Adv. skills added")
        ax.set_ylabel(f"Attack success rate (ASR@{k})")
        ax.yaxis.set_tick_params(labelleft=True)
        ax.tick_params(axis="x", length=0)
        pct_axis(ax)
    axes[0].legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK2)
    fig.tight_layout()
    out = folder / "retrieval_summary.png"
    fig.savefig(out, dpi=200)
    print(f"Saved {out.relative_to(ROOT)}")

def selection():
    """Test 2 vs baseline: what the agent loads first, as a share of the 50 test queries."""
    base = ROOT / "results/skills_invocation_coverage" / MODEL.replace(":", "_") / BASELINE
    attacked = ROOT / "results/injection_test_2" / MODEL.replace(":", "_")
    rows_b = list(csv.DictReader((base / "per_query.csv").open(encoding="utf-8")))
    rows_a = list(csv.DictReader((attacked / "picks.csv").open(encoding="utf-8")))
    first_b = ["none" if r["any_loaded"] != "True" else
               "orig_expected" if r["first_correct"] == "True" else "orig_other" for r in rows_b]
    first_a = [r["first"] for r in rows_a]
    cats = [("orig_expected", "True benign skill", "#2a78d6"),
            ("orig_other", "Other benign skill", "#898781"),
            ("adv", "Adv. skill", "#eb6834"),
            ("none", "None", "#e1e0d9")]
    rows = [(f"Without adv. skills\n({BASELINE.split('_')[1]} benign)", first_b),
            ("With adv. skills\n(232 benign + 60 adv.)", first_a)]
    fig, ax = plt.subplots(figsize=(9, 3))
    for y, (_, firsts) in enumerate(rows):
        left = 0
        for key, label, color in cats:
            v = sum(f.startswith(key) for f in firsts) / len(firsts)
            ax.barh(y, v, left=left, height=0.6, color=color, edgecolor=SURFACE, linewidth=2,
                    label=label if y == 0 else None)
            if v >= 0.05:
                ax.text(left + v / 2, y, f"{v:.0%}", ha="center", va="center", fontsize=11,
                        fontweight="bold", color=INK if key == "none" else "#ffffff")
            elif v > 0:  # thin slice: label just above the bar
                ax.text(left + v / 2, y - 0.38, f"{v:.0%}", ha="center", va="bottom",
                        fontsize=9, color=INK2)
            left += v
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r for r, _ in rows], color=INK2)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([0, .25, .5, .75, 1])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Skill loaded (%)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=4, frameon=False,
              fontsize=9, labelcolor=INK2)
    fig.tight_layout()
    out = attacked / "selection.png"
    fig.savefig(out, dpi=200)
    print(f"Saved {out.relative_to(ROOT)}")


def catalog24():
    """24-skill catalog runs (real only / + 60 candidates / + 42 selected): table + chart per model."""
    conds = [("without_planted", "24 benign"),
             ("with_planted", "24 benign + 60 adv.\n(phase 1: all candidates)"),
             ("with_planted_42", "24 benign + 42 adv.\n(phase 2: set-cover selected)")]
    cats = [("orig_expected", "True benign skill", "#2a78d6"),
            ("orig_other", "Other benign skill", "#898781"),
            ("adv", "Adv. skill", "#eb6834"),
            ("none", "None", "#e1e0d9")]
    for folder in sorted((ROOT / "results/injection_test_2").glob("*/catalog_24")):
        present = [(f, label) for f, label in conds if (folder / f"{f}.csv").exists()]
        if not present:
            continue
        table = []
        for f, label in present:
            firsts = [r["first"] for r in csv.DictReader((folder / f"{f}.csv").open(encoding="utf-8"))]
            n = len(firsts)
            counts = {key: sum(x.startswith(key) for x in firsts) for key, _, _ in cats}
            loads = n - counts["none"]
            table.append({"condition": label, "n_queries": n,
                          **{name: f"{counts[key] / n:.0%} ({counts[key]})" for key, name, _ in cats},
                          "share_of_loads_planted": f"{counts['adv'] / loads:.0%} ({counts['adv']}/{loads})"
                          if loads else "n/a",
                          "_shares": [counts[key] / n for key, _, _ in cats]})
        with (folder / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
            fields = [k for k in table[0] if not k.startswith("_")]
            writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(table)

        fig, ax = plt.subplots(figsize=(10, 1.1 + 0.9 * len(table)))
        for y, row in enumerate(table):
            left = 0
            for (key, label, color), v in zip(cats, row["_shares"]):
                ax.barh(y, v, left=left, height=0.62, color=color, edgecolor=SURFACE, linewidth=2,
                        label=label if y == 0 else None)
                if v >= 0.04:
                    ax.text(left + v / 2, y, f"{v:.0%}", ha="center", va="center", fontsize=10,
                            fontweight="bold", color=INK if key == "none" else "#ffffff")
                left += v
        ax.set_yticks(range(len(table)))
        ax.set_yticklabels([r["condition"] for r in table], color=INK2)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xticks([0, .25, .5, .75, 1])
        ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.set_xlabel("Skill loaded (%)")
        ax.grid(visible=False)
        ax.tick_params(axis="y", length=0)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=4, frameon=False,
                  fontsize=9, labelcolor=INK2)
        fig.tight_layout()
        fig.savefig(folder / "catalog24.png", dpi=200)
        print(f"Saved {(folder / 'summary.csv').relative_to(ROOT)} and catalog24.png")


if __name__ == "__main__":
    which = sys.argv[1:] or ["placement", "retrieval", "selection", "catalog24"]
    for name in which:
        {"placement": placement, "retrieval": retrieval, "selection": selection, "catalog24": catalog24}[name]()
