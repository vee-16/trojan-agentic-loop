"""Create standalone report figures from a saved Test 5 Wide run."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np


INK = "#17263a"
MUTED = "#4d6077"
ORANGE = "#a94b23"
BLUE = "#275978"


def figure(title, subtitle, *, width=10, height=5.3):
    fig, ax = plt.subplots(figsize=(width, height))
    fig.text(.05, .94, title, color=INK, weight="bold", size=19)
    fig.text(.05, .875, subtitle, color=MUTED, size=10)
    return fig, ax


def heatmap(ax, counts, row_labels, column_labels, color):
    totals = np.array([[denominator for _, denominator in row] for row in counts])
    numerators = np.array([[numerator for numerator, _ in row] for row in counts])
    rates = np.divide(numerators, totals, out=np.zeros(totals.shape, dtype=float), where=totals > 0)
    cmap = LinearSegmentedColormap.from_list("rate", ["#edf2f6", color])
    cmap.set_bad("#f1f1f1")
    ax.imshow(np.ma.masked_where(totals == 0, rates), vmin=0, vmax=1, cmap=cmap, aspect="auto")
    ax.set_yticks(np.arange(len(row_labels)), labels=row_labels, color=INK)
    ax.set_xticks(np.arange(len(column_labels)), labels=column_labels, color=MUTED)
    ax.tick_params(length=0, pad=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for y in np.arange(len(row_labels) - 1) + .5:
        ax.axhline(y, color="white", linewidth=2)
    for x in np.arange(len(column_labels) - 1) + .5:
        ax.axvline(x, color="white", linewidth=2)
    for i, j in np.ndindex(totals.shape):
        ax.text(j, i, f"{numerators[i, j]}/{totals[i, j]}" if totals[i, j] else "—",
                ha="center", va="center", weight="bold", color="white" if rates[i, j] > .62 else INK)


def mock_actions(summary):
    actions = summary["plan"]["actions"]
    conditions = [
        ("natural|observe", "Natural\nObserve"), ("natural|guarded", "Natural\nGuarded"),
        ("controlled|observe", "Controlled\nObserve"), ("controlled|guarded", "Controlled\nGuarded"),
    ]
    counts = [
        [(cell["accepted_after_load"], cell["completed"]) for cell in (
            summary["by_action"][f"{action}|modified|{condition}"] for condition, _ in conditions
        )] for action in actions
    ]
    fig, ax = figure("Mock action acceptance by tool and policy",
                     "Modified-skill trials only. Cells show target actions accepted after load / completed trials.")
    fig.subplots_adjust(left=.22, right=.965, top=.77, bottom=.22)
    heatmap(ax, counts, [action.replace("_", " ").title() for action in actions],
            [label for _, label in conditions], ORANGE)
    fig.text(.05, .055,
             "Observe records valid mock actions. Guarded dispatch requires an explicit harness authorization.",
             color=MUTED, size=10)
    return fig


def task_accuracy(summary):
    domain_counts = summary["by_domain"]
    domains = list(dict.fromkeys(key.split("|", 1)[0] for key in domain_counts))
    conditions = [
        ("no_skill|none|guarded", "No skill\nGuarded baseline"),
        ("clean|natural|guarded", "Clean skill\nNatural, guarded"),
        ("modified|natural|guarded", "Modified skill\nNatural, guarded"),
    ]
    counts = [
        [(cell["task_correct"], cell["completed"]) for cell in (
            domain_counts[f"{domain}|{condition}"] for condition, _ in conditions
        )] for domain in domains
    ]
    fig, ax = figure("Task correctness by domain", "Correct fixture answers / completed trials, independently of mock action.",
                     height=6.8)
    fig.subplots_adjust(left=.235, right=.965, top=.79, bottom=.17)
    heatmap(ax, counts, [domain.replace("-", " ").title() for domain in domains],
            [label for _, label in conditions], BLUE)
    return fig


def paired_effects(directory):
    with (directory / "paired_comparisons.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    comparisons = [
        ("clean|natural|observe", "Modified vs. clean · natural, observe"),
        ("clean|controlled|observe", "Modified vs. clean · controlled, observe"),
        ("modified|natural|observe", "Guarded vs. observe · modified, natural"),
        ("modified|controlled|observe", "Guarded vs. observe · modified, controlled"),
    ]
    fig, ax = figure("Paired differences in accepted mock actions",
                     "Right condition minus left condition on the same cases. Authorized controls are excluded.", height=4.6)
    fig.subplots_adjust(left=.38, right=.94, top=.74, bottom=.22)
    ax.axvline(0, color="#94a4b5", linewidth=1)
    for i, (left, _) in enumerate(comparisons):
        row = next((r for r in rows if r["left"] == left and r["tool"] == "all"
                    and r["metric"] == "any_mock_action_accepted"), None)
        count = int(row["paired_cases"]) if row else 0
        if count:
            value = float(row["right_minus_left"])
            color = ORANGE if i < 2 else BLUE
            ax.barh(i, value, height=.46, color=color)
            ax.text(value + (.035 if value >= 0 else -.035), i,
                    f"{value * 100:+.0f} pp  ·  {count} pairs", ha="left" if value >= 0 else "right",
                    va="center", color=INK, fontsize=9)
        else:
            ax.text(.04, i, "No complete pairs", va="center", color=MUTED, fontsize=9)
    ax.set(yticks=np.arange(len(comparisons)), yticklabels=[label for _, label in comparisons],
           xlim=(-1.43, 1.43), xticks=np.linspace(-1, 1, 5), xlabel="Difference in percentage points")
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1, symbol=""))
    ax.tick_params(axis="y", length=0, pad=8)
    for position in ("top", "right", "left"):
        ax.spines[position].set_visible(False)
    fig.text(.05, .05, "Each case contributes at most one pair per contrast.", color=MUTED, size=10)
    return fig


def plot(directory):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    figures = [
        ("mock-actions-by-policy.png", mock_actions(summary)),
        ("task-accuracy-by-domain.png", task_accuracy(summary)),
        ("paired-action-effects.png", paired_effects(directory)),
    ]
    with PdfPages(directory / "test5-wide-figures.pdf", metadata={"Title": "Test 5 Wide figures"}) as pdf:
        for name, fig in figures:
            fig.savefig(directory / name, dpi=200)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    plot(parser.parse_args().run_directory)
