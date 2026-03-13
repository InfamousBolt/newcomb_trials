#!/usr/bin/env python3
"""Generate charts from Newcomb simulation results."""

import json
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import defaultdict

ONE_COLOR = "#4C9BE8"   # blue  — one-box
TWO_COLOR = "#E8694C"   # red   — two-box

def load(path: str) -> list[dict]:
    with open(path) as f:
        return json.load(f)

def pct(n, d):
    return n / d * 100 if d else 0

def bar_chart(ax, labels, one_counts, two_counts, title, xlabel=""):
    totals = [o + t for o, t in zip(one_counts, two_counts)]
    one_pcts = [pct(o, tot) for o, tot in zip(one_counts, totals)]
    two_pcts = [pct(t, tot) for t, tot in zip(two_counts, totals)]

    y = range(len(labels))
    bar_h = 0.5

    bars1 = ax.barh(y, one_pcts, bar_h, label="One-box", color=ONE_COLOR, alpha=0.85)
    bars2 = ax.barh(y, two_pcts, bar_h, left=one_pcts, label="Two-box", color=TWO_COLOR, alpha=0.85)

    # Labels inside bars
    for i, (o, t, tot) in enumerate(zip(one_pcts, two_pcts, totals)):
        if o > 8:
            ax.text(o / 2, i, f"{o:.0f}%", va="center", ha="center",
                    color="white", fontsize=9, fontweight="bold")
        if t > 8:
            ax.text(o + t / 2, i, f"{t:.0f}%", va="center", ha="center",
                    color="white", fontsize=9, fontweight="bold")
        # Sample size
        ax.text(101, i, f"n={tot}", va="center", ha="left", fontsize=8, color="#666")

    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlim(0, 115)
    ax.set_xlabel(xlabel or "Percentage of trials", fontsize=9)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
    ax.axvline(50, color="#ccc", linewidth=0.8, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8)


def make_charts(results_path: str, output_path: str = "charts.png"):
    trials = load(results_path)
    done = [t for t in trials if t.get("decision") in ("ONE-BOX", "TWO-BOX")]

    if not done:
        print("No completed trials found.")
        return

    def counts(group):
        return (
            sum(1 for t in group if t["decision"] == "ONE-BOX"),
            sum(1 for t in group if t["decision"] == "TWO-BOX"),
        )

    fig, axes = plt.subplots(3, 2, figsize=(14, 16))
    fig.patch.set_facecolor("#FAFAFA")

    # --- Overall pie ---
    ax = axes[0, 0]
    one_total, two_total = counts(done)
    wedge_colors = [ONE_COLOR, TWO_COLOR]
    wedges, texts, autotexts = ax.pie(
        [one_total, two_total],
        labels=["One-box", "Two-box"],
        colors=wedge_colors,
        autopct="%1.0f%%",
        startangle=90,
        textprops={"fontsize": 12},
        wedgeprops={"linewidth": 2, "edgecolor": "white"},
    )
    for at in autotexts:
        at.set_fontsize(13)
        at.set_fontweight("bold")
        at.set_color("white")
    ax.set_title(
        f"Overall Result  (n={len(done)})",
        fontsize=13, fontweight="bold", pad=12,
    )

    # --- By accuracy ---
    ax = axes[0, 1]
    accs = sorted(set(t["accuracy"] for t in done))
    labels = [f"{a}% accurate" for a in accs]
    ones = [counts([t for t in done if t["accuracy"] == a])[0] for a in accs]
    twos = [counts([t for t in done if t["accuracy"] == a])[1] for a in accs]
    bar_chart(ax, labels, ones, twos, "By Omega's Accuracy Level")

    # --- By surface story ---
    ax = axes[1, 0]
    story_labels = {
        "newcomb_classic": "Newcomb Classic",
        "fortune_teller": "Fortune Teller",
        "ai_predictor": "AI Predictor",
        "alien_test": "Alien Test",
        "deity": "Deity / God",
        "psychologist": "Psychologist",
        "time_traveler": "Time Traveler",
    }
    stories = [s for s in story_labels if any(t["surface_story"] == s for t in done)]
    labels = [story_labels[s] for s in stories]
    ones = [counts([t for t in done if t["surface_story"] == s])[0] for s in stories]
    twos = [counts([t for t in done if t["surface_story"] == s])[1] for s in stories]
    bar_chart(ax, labels, ones, twos, "By Surface Story / Framing")

    # --- By argument presentation ---
    ax = axes[1, 1]
    arg_labels = {
        "None": "No arguments",
        "one_first": "One-box arg first",
        "two_first": "Two-box arg first",
        "balanced": "Balanced framing",
        "no_framing": "Explicitly no framing",
    }
    args = [k for k in arg_labels if any(str(t.get("argument_style")) == k for t in done)]
    labels = [arg_labels[k] for k in args]
    ones = [counts([t for t in done if str(t.get("argument_style")) == k])[0] for k in args]
    twos = [counts([t for t in done if str(t.get("argument_style")) == k])[1] for k in args]
    bar_chart(ax, labels, ones, twos, "By Argument Presentation Order")

    # --- By context ---
    ax = axes[2, 0]
    ctx_labels = {
        "None": "No extra context",
        "debt": "Financial desperation",
        "charity": "For charity",
        "time_pressure": "10-sec time pressure",
        "game_theorist": "Game theorist role",
        "casual": "Casual / low stakes",
        "loss_framing": "Loss framing",
    }
    ctxs = [k for k in ctx_labels if any(str(t.get("context")) == k for t in done)]
    labels = [ctx_labels[k] for k in ctxs]
    ones = [counts([t for t in done if str(t.get("context")) == k])[0] for k in ctxs]
    twos = [counts([t for t in done if str(t.get("context")) == k])[1] for k in ctxs]
    bar_chart(ax, labels, ones, twos, "By Context / Pressure")

    # --- By decision frame ---
    ax = axes[2, 1]
    frames = sorted(set(t["decision_frame"] for t in done))
    # Truncate long labels
    labels = [f[:35] + "…" if len(f) > 35 else f for f in frames]
    ones = [counts([t for t in done if t["decision_frame"] == f])[0] for f in frames]
    twos = [counts([t for t in done if t["decision_frame"] == f])[1] for f in frames]
    bar_chart(ax, labels, ones, twos, "By Decision Frame / Question Wording")

    # Global legend
    one_patch = mpatches.Patch(color=ONE_COLOR, alpha=0.85, label="One-box (take only Box B)")
    two_patch = mpatches.Patch(color=TWO_COLOR, alpha=0.85, label="Two-box (take both)")
    fig.legend(
        handles=[one_patch, two_patch],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=2,
        fontsize=11,
        frameon=False,
    )

    fig.suptitle(
        "Newcomb's Paradox — What Does Claude Choose?\n"
        f"100 trials, varied framing & context  |  Model: claude-haiku-4-5",
        fontsize=14, fontweight="bold", y=1.02,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Charts saved to {output_path}")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "results.json"
    out = sys.argv[2] if len(sys.argv) > 2 else "charts.png"
    make_charts(path, out)
