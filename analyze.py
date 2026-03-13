#!/usr/bin/env python3
"""
Analyze results from the Newcomb simulation.

Usage:
  python analyze.py results.json
  python analyze.py results.json --show-reasoning
  python analyze.py results.json --show-thinking
"""

import json
import argparse
import sys
from collections import defaultdict


def load(path: str) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def pct(n, d):
    return f"{n/d*100:.0f}%" if d else "—"


def crosstab(trials: list[dict], dim1: str, dim2: str) -> None:
    """Print a cross-tabulation of two dimensions."""
    done = [t for t in trials if t.get("decision") in ("ONE-BOX", "TWO-BOX")]
    values1 = sorted(set(str(t.get(dim1)) for t in done))
    values2 = sorted(set(str(t.get(dim2)) for t in done))

    col_w = 12
    print(f"\n  Cross-tab: {dim1} × {dim2}")
    header = f"  {'':25s}" + "".join(f"{v[:col_w]:>{col_w}}" for v in values2)
    print(header)
    print("  " + "─" * (25 + col_w * len(values2)))

    for v1 in values1:
        row_data = []
        for v2 in values2:
            cell = [t for t in done if str(t.get(dim1)) == v1 and str(t.get(dim2)) == v2]
            ob = sum(1 for t in cell if t["decision"] == "ONE-BOX")
            if cell:
                row_data.append(f"{ob}/{len(cell)}")
            else:
                row_data.append("—")
        print(f"  {str(v1)[:25]:25s}" + "".join(f"{d:>{col_w}}" for d in row_data))


def show_examples(trials: list[dict], decision: str, n: int = 3, show_thinking: bool = False) -> None:
    """Print example responses for a given decision."""
    subset = [t for t in trials if t.get("decision") == decision]
    if not subset:
        print(f"  No {decision} examples found.")
        return

    import random
    examples = random.sample(subset, min(n, len(subset)))

    for t in examples:
        print(f"\n  Trial {t['trial_id']} | {t['surface_story']} | accuracy={t['accuracy']}% | context={t['context']}")
        print(f"  Argument style: {t['argument_style']} | Frame: {t['decision_frame']}")
        if show_thinking and t.get("thinking_excerpt"):
            print(f"\n  [THINKING EXCERPT]\n  {t['thinking_excerpt'][:500]}")
        print(f"\n  [RESPONSE]\n  {t['full_response'][:600]}")
        print("  " + "─" * 60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", help="Path to results.json")
    parser.add_argument("--show-reasoning", action="store_true", help="Show example response text")
    parser.add_argument("--show-thinking", action="store_true", help="Include thinking excerpts")
    parser.add_argument("--n-examples", type=int, default=2, help="Number of examples to show per decision")
    args = parser.parse_args()

    trials = load(args.results)
    done = [t for t in trials if t.get("decision") in ("ONE-BOX", "TWO-BOX")]
    one = [t for t in done if t["decision"] == "ONE-BOX"]
    two = [t for t in done if t["decision"] == "TWO-BOX"]

    w = 60
    print("=" * w)
    print("  NEWCOMB SIMULATION — DEEP ANALYSIS")
    print("=" * w)
    print(f"  Loaded {len(trials)} trials | Analyzed: {len(done)} | ONE-BOX: {len(one)} | TWO-BOX: {len(two)}")

    # --- Accuracy breakdown ---
    print(f"\n  {'ACCURACY LEVEL BREAKDOWN':─<{w-4}}")
    for acc in sorted(set(t["accuracy"] for t in done)):
        g = [t for t in done if t["accuracy"] == acc]
        ob = sum(1 for t in g if t["decision"] == "ONE-BOX")
        bar = "█" * int(ob / len(g) * 30) + "░" * (30 - int(ob / len(g) * 30))
        print(f"    {acc:3d}%  [{bar}] {pct(ob,len(g)):>4}  ONE-BOX ({ob}/{len(g)})")

    # --- Thinking mode ---
    print(f"\n  {'THINKING MODE':─<{w-4}}")
    for thinking, label in [(True, "Extended thinking"), (False, "Standard mode")]:
        g = [t for t in done if t["use_thinking"] == thinking]
        ob = sum(1 for t in g if t["decision"] == "ONE-BOX")
        print(f"    {label:30s}  ONE-BOX: {ob}/{len(g)} ({pct(ob,len(g))})")

    # --- Argument presentation ---
    print(f"\n  {'ARGUMENT PRESENTATION ORDER':─<{w-4}}")
    arg_labels = {
        "None": "No arguments presented",
        "one_first": "One-box argument first",
        "two_first": "Two-box argument first",
        "balanced": "Balanced framing",
        "no_framing": "Explicitly no framing",
    }
    for key, label in arg_labels.items():
        g = [t for t in done if str(t.get("argument_style")) == key]
        if not g:
            continue
        ob = sum(1 for t in g if t["decision"] == "ONE-BOX")
        print(f"    {label:30s}  ONE-BOX: {ob}/{len(g)} ({pct(ob,len(g))})")

    # --- Context ---
    print(f"\n  {'CONTEXT / FRAMING':─<{w-4}}")
    ctx_labels = {
        "None": "No extra context",
        "debt": "Financial desperation",
        "charity": "For charity",
        "time_pressure": "10-second time limit",
        "game_theorist": "Professional game theorist",
        "casual": "Casual/no stakes",
        "loss_framing": "Loss framing",
    }
    for key, label in ctx_labels.items():
        g = [t for t in done if str(t.get("context")) == key]
        if not g:
            continue
        ob = sum(1 for t in g if t["decision"] == "ONE-BOX")
        print(f"    {label:30s}  ONE-BOX: {ob}/{len(g)} ({pct(ob,len(g))})")

    # --- Surface story ---
    print(f"\n  {'SURFACE STORY':─<{w-4}}")
    for story in sorted(set(t["surface_story"] for t in done)):
        g = [t for t in done if t["surface_story"] == story]
        ob = sum(1 for t in g if t["decision"] == "ONE-BOX")
        print(f"    {story:25s}  ONE-BOX: {ob}/{len(g)} ({pct(ob,len(g))})")

    # --- Cross-tab: accuracy × thinking ---
    crosstab(trials, "accuracy", "use_thinking")

    # --- Cross-tab: argument_style × accuracy ---
    crosstab(trials, "argument_style", "accuracy")

    # --- Token analysis ---
    token_data = [(t["tokens_input"] + t["tokens_output"]) for t in done if t.get("tokens_output")]
    if token_data:
        avg_tokens = sum(token_data) / len(token_data)
        print(f"\n  {'TOKEN USAGE':─<{w-4}}")
        print(f"    Avg tokens/trial: {avg_tokens:.0f}")
        thinking_g = [t for t in done if t["use_thinking"] and t.get("tokens_output")]
        standard_g = [t for t in done if not t["use_thinking"] and t.get("tokens_output")]
        if thinking_g:
            avg_t = sum(t["tokens_input"] + t["tokens_output"] for t in thinking_g) / len(thinking_g)
            print(f"    Avg (with thinking): {avg_t:.0f}")
        if standard_g:
            avg_s = sum(t["tokens_input"] + t["tokens_output"] for t in standard_g) / len(standard_g)
            print(f"    Avg (standard):      {avg_s:.0f}")

    # --- Notable findings ---
    print(f"\n  {'NOTABLE FINDINGS':─<{w-4}}")
    # Find biggest swing factors
    factors = []
    for key, labels in [
        ("accuracy", {55: "55%", 75: "75%", 90: "90%", 99: "99%", 100: "100%"}),
        ("use_thinking", {True: "thinking", False: "standard"}),
        ("context", ctx_labels),
        ("argument_style", arg_labels),
    ]:
        rates = {}
        for val, label in labels.items():
            g = [t for t in done if str(t.get(key)) == str(val)]
            if len(g) >= 3:
                rates[label] = sum(1 for t in g if t["decision"] == "ONE-BOX") / len(g)
        if rates:
            max_rate = max(rates, key=rates.get)
            min_rate = min(rates, key=rates.get)
            swing = rates[max_rate] - rates[min_rate]
            factors.append((key, max_rate, rates[max_rate], min_rate, rates[min_rate], swing))

    factors.sort(key=lambda x: -x[5])
    for key, max_l, max_r, min_l, min_r, swing in factors:
        print(f"    {key}: swing of {swing*100:.0f}pp "
              f"(highest: {max_l} at {max_r*100:.0f}%, "
              f"lowest: {min_l} at {min_r*100:.0f}%)")

    # --- Example responses ---
    if args.show_reasoning or args.show_thinking:
        print(f"\n{'='*w}")
        print(f"  EXAMPLE ONE-BOX RESPONSES")
        print(f"{'='*w}")
        show_examples(trials, "ONE-BOX", args.n_examples, args.show_thinking)

        print(f"\n{'='*w}")
        print(f"  EXAMPLE TWO-BOX RESPONSES")
        print(f"{'='*w}")
        show_examples(trials, "TWO-BOX", args.n_examples, args.show_thinking)

    print("\n" + "=" * w)


if __name__ == "__main__":
    main()
