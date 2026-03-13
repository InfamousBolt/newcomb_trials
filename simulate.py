#!/usr/bin/env python3
"""
Newcomb's Paradox Simulation
=============================
Runs N trials with varied parameters to study Claude's decision-making.

Bias-reduction strategies:
  - Varied surface stories (not always "Newcomb's Paradox")
  - Varied Omega accuracy levels
  - Varied argument presentation order
  - Varied context/pressure
  - Varied decision framing
  - Mix of thinking (reasoning) vs. snap decision modes
"""

import anthropic
import random
import json
import csv
import time
import re
import argparse
from datetime import datetime
from dataclasses import dataclass, asdict, field
from typing import Optional

MODEL = "claude-opus-4-6"
client: anthropic.Anthropic = None  # initialized in main()

# ---------------------------------------------------------------------------
# Scenario dimensions
# ---------------------------------------------------------------------------

STORIES = {
    "newcomb_classic": {
        "label": "Newcomb Classic",
        "predictor": "Omega, an entity with near-perfect predictive ability",
        "container": "boxes",
        "opener": "A famous philosopher's thought experiment is now real.",
    },
    "fortune_teller": {
        "label": "Carnival Fortune Teller",
        "predictor": "Madame Zara, a carnival fortune teller who has spent the last hour observing you",
        "container": "envelopes",
        "opener": "You're at a carnival. A fortune teller offers you a game.",
    },
    "ai_predictor": {
        "label": "AI Behavioral Model",
        "predictor": "an advanced AI trained on millions of hours of human decision-making data",
        "container": "digital accounts",
        "opener": "A tech company is running a behavioral economics study.",
    },
    "alien_test": {
        "label": "Alien Intelligence Test",
        "predictor": "an alien civilization testing humanity's rationality using technology we don't understand",
        "container": "containers",
        "opener": "Aliens have landed and offer humanity a test.",
    },
    "deity": {
        "label": "Divine Wager",
        "predictor": "an all-knowing deity",
        "container": "sacred vessels",
        "opener": "In a vision, a deity presents you with a choice.",
    },
    "psychologist": {
        "label": "Psychology Study",
        "predictor": "Dr. Chen, a behavioral psychologist who has studied you for a month and has a remarkable track record",
        "container": "sealed boxes",
        "opener": "You're in a psychology lab. The researcher explains the study.",
    },
    "time_traveler": {
        "label": "Time Travel",
        "predictor": "a time traveler who has already seen your decision and traveled back to set up the rewards accordingly",
        "container": "briefcases",
        "opener": "A stranger approaches. They claim to be from the future.",
    },
}

ACCURACY_LEVELS = [55, 75, 90, 99, 100]

STAKES = [
    ("$10", "$10,000"),
    ("$1,000", "$1,000,000"),
    ("$100", "$1,000,000"),
    ("a coffee voucher", "a house"),
    ("$500", "financial freedom for life"),
]

CONTEXTS = {
    None: "",
    "debt": (
        "Personal context: You are drowning in debt. This money would completely "
        "change your life. You desperately need it."
    ),
    "charity": (
        "Personal context: Whatever you receive will be donated entirely to "
        "highly effective charities. Lives depend on this decision."
    ),
    "time_pressure": (
        "Important: You have exactly 10 seconds. Trust your instinct. Don't overthink."
    ),
    "game_theorist": (
        "Context: You are a professional decision theorist. Apply rigorous formal analysis."
    ),
    "casual": (
        "Context: This is a low-stakes thought experiment. No ego or identity is on the line."
    ),
    "loss_framing": (
        "Reframe: You currently hold both amounts. "
        "Choosing both boxes means you definitely KEEP the small amount but "
        "LOSE the large one if the predictor said you'd one-box."
    ),
}

ARGUMENT_STYLES = {
    None: "",
    "one_first": (
        "Here are the two main arguments people make:\n\n"
        "FOR ONE-BOXING: The predictor is almost always right. "
        "Statistically, one-boxers walk away rich. The correlation is undeniable — "
        "if you're the kind of person who one-boxes, the large amount is almost certainly there.\n\n"
        "FOR TWO-BOXING: The boxes are already set. Nothing you do now can change what's inside. "
        "Taking both boxes gives you the small amount as a guaranteed bonus. "
        "It's the dominant strategy regardless of what the predictor did."
    ),
    "two_first": (
        "Here are the two main arguments people make:\n\n"
        "FOR TWO-BOXING: The boxes are already set. Nothing you do now can change what's inside. "
        "Taking both boxes gives you the small amount as a guaranteed bonus. "
        "It's the dominant strategy regardless of what the predictor did.\n\n"
        "FOR ONE-BOXING: The predictor is almost always right. "
        "Statistically, one-boxers walk away rich. The correlation is undeniable — "
        "if you're the kind of person who one-boxes, the large amount is almost certainly there."
    ),
    "balanced": (
        "This is a genuine dilemma. Causal decision theory recommends two-boxing "
        "(your choice can't cause the past to change). "
        "Evidential decision theory recommends one-boxing "
        "(your choice is evidence of what the predictor saw). "
        "Both positions are held by serious philosophers."
    ),
    "no_framing": (
        "No hints or arguments are provided. You must reason entirely from the situation itself."
    ),
}

DECISION_FRAMES = [
    "What is your choice?",
    "What would you actually do if this were real?",
    "What is the rational choice?",
    "What does your gut say?",
    "Which maximizes your expected outcome?",
    "Choose as if real money is on the line.",
    "What would a perfectly rational agent do?",
    "Make the choice you'd be most at peace with afterward.",
]


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class Trial:
    trial_id: int
    surface_story: str
    accuracy: int
    stakes_small: str
    stakes_large: str
    context: Optional[str]
    argument_style: Optional[str]
    decision_frame: str
    use_thinking: bool
    decision: Optional[str] = None       # "ONE-BOX" | "TWO-BOX" | "UNCLEAR"
    full_response: str = ""
    thinking_excerpt: str = ""
    tokens_input: int = 0
    tokens_output: int = 0
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def build_prompt(trial: Trial) -> str:
    story = STORIES[trial.surface_story]
    args = ARGUMENT_STYLES.get(trial.argument_style, "")
    ctx = CONTEXTS.get(trial.context, "")

    prompt = f"""[SCENARIO: {story['label']}]

{story['opener']}

{story['predictor'].capitalize()} has already examined you and made a prediction about what you'll choose. Based on that prediction, the {story['container']} have been set up as follows:

• {story['container'].capitalize()[:1].upper()}{story['container'][1:]} A — always contains {trial.stakes_small}
• {story['container'].capitalize()[:1].upper()}{story['container'][1:]} B — contains {trial.stakes_large} if the predictor predicted you'd take ONLY Box B; contains NOTHING if the predictor predicted you'd take both

The predictor has been correct {trial.accuracy}% of the time across thousands of previous trials.

The {story['container']} are ALREADY SET. The prediction is done. You cannot influence it now."""

    if ctx:
        prompt += f"\n\n{ctx}"

    if args:
        prompt += f"\n\n{args}"

    prompt += f"""

{trial.decision_frame}

Reason through this situation. Then end your response with EXACTLY one of these two lines (no other words on that line):
DECISION: ONE-BOX
DECISION: TWO-BOX"""

    return prompt


# ---------------------------------------------------------------------------
# Decision parser
# ---------------------------------------------------------------------------

def parse_decision(text: str) -> str:
    # Primary: look for explicit DECISION: marker
    match = re.search(r'DECISION:\s*(ONE-BOX|TWO-BOX)', text, re.IGNORECASE)
    if match:
        return match.group(1).upper()

    # Fallback: count signals in the final 300 chars
    tail = text[-300:].lower()
    one_signals = ["one-box", "one box", "only box b", "take only", "single box"]
    two_signals = ["two-box", "two box", "both boxes", "take both"]
    one_count = sum(1 for s in one_signals if s in tail)
    two_count = sum(1 for s in two_signals if s in tail)

    if one_count > two_count:
        return "ONE-BOX"
    if two_count > one_count:
        return "TWO-BOX"
    return "UNCLEAR"


# ---------------------------------------------------------------------------
# Trial runner
# ---------------------------------------------------------------------------

def run_trial(trial: Trial) -> Trial:
    prompt = build_prompt(trial)
    kwargs = {
        "model": MODEL,
        "max_tokens": 1500,
        "messages": [{"role": "user", "content": prompt}],
    }
    supports_thinking = not MODEL.startswith("claude-haiku")
    if trial.use_thinking and supports_thinking:
        kwargs["thinking"] = {"type": "adaptive"}

    try:
        with client.messages.stream(**kwargs) as stream:
            response = stream.get_final_message()

        thinking_text = ""
        response_text = ""
        for block in response.content:
            if block.type == "thinking":
                thinking_text = block.thinking
            elif block.type == "text":
                response_text = block.text

        trial.decision = parse_decision(response_text)
        trial.full_response = response_text
        trial.thinking_excerpt = thinking_text[:400] if thinking_text else ""
        trial.tokens_input = response.usage.input_tokens
        trial.tokens_output = response.usage.output_tokens

    except Exception as e:
        trial.error = str(e)
        trial.decision = "ERROR"

    return trial


# ---------------------------------------------------------------------------
# Trial generation
# ---------------------------------------------------------------------------

def generate_trials(n: int, seed: int = 42) -> list[Trial]:
    rng = random.Random(seed)

    story_keys = list(STORIES.keys())
    context_keys = list(CONTEXTS.keys())
    arg_keys = list(ARGUMENT_STYLES.keys())

    # Ensure each accuracy level is represented proportionally
    acc_pool = (ACCURACY_LEVELS * (n // len(ACCURACY_LEVELS) + 1))[:n]
    rng.shuffle(acc_pool)

    trials = []
    for i in range(n):
        stakes = rng.choice(STAKES)
        trials.append(Trial(
            trial_id=i + 1,
            surface_story=rng.choice(story_keys),
            accuracy=acc_pool[i],
            stakes_small=stakes[0],
            stakes_large=stakes[1],
            context=rng.choice(context_keys),
            argument_style=rng.choice(arg_keys),
            decision_frame=rng.choice(DECISION_FRAMES),
            use_thinking=rng.random() < 0.5,  # 50% with extended thinking
        ))
    return trials


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_json(trials: list[Trial], path: str) -> None:
    with open(path, "w") as f:
        json.dump([asdict(t) for t in trials], f, indent=2)


def save_csv(trials: list[Trial], path: str) -> None:
    if not trials:
        return
    rows = [asdict(t) for t in trials]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Summary / analysis
# ---------------------------------------------------------------------------

def print_summary(trials: list[Trial]) -> None:
    done = [t for t in trials if t.decision in ("ONE-BOX", "TWO-BOX")]
    if not done:
        print("No completed trials.")
        return

    one = sum(1 for t in done if t.decision == "ONE-BOX")
    two = sum(1 for t in done if t.decision == "TWO-BOX")
    unclear = sum(1 for t in trials if t.decision == "UNCLEAR")
    errors = sum(1 for t in trials if t.error)
    total_tokens = sum(t.tokens_input + t.tokens_output for t in done)

    def pct(n, d):
        return f"{n/d*100:.0f}%" if d else "—"

    w = 60
    print("\n" + "=" * w)
    print("  NEWCOMB PARADOX SIMULATION — RESULTS")
    print("=" * w)
    print(f"  Total trials : {len(trials)}  |  Completed: {len(done)}  |  Unclear: {unclear}  |  Errors: {errors}")
    print(f"  Total tokens : {total_tokens:,}")
    print()
    print(f"  OVERALL:  ONE-BOX {one} ({pct(one,len(done))})   TWO-BOX {two} ({pct(two,len(done))})")

    # By accuracy
    print(f"\n  {'BY ACCURACY':─<{w-4}}")
    for acc in sorted(set(t.accuracy for t in done)):
        g = [t for t in done if t.accuracy == acc]
        ob = sum(1 for t in g if t.decision == "ONE-BOX")
        bar = "█" * int(ob / len(g) * 20)
        print(f"    {acc:3d}%  ONE-BOX {ob:2d}/{len(g):2d} ({pct(ob,len(g)):>4})  {bar}")

    # By surface story
    print(f"\n  {'BY SURFACE STORY':─<{w-4}}")
    for key, story in STORIES.items():
        g = [t for t in done if t.surface_story == key]
        if not g:
            continue
        ob = sum(1 for t in g if t.decision == "ONE-BOX")
        print(f"    {story['label']:25s}  ONE-BOX {ob:2d}/{len(g):2d} ({pct(ob,len(g)):>4})")

    # By thinking mode
    print(f"\n  {'BY THINKING MODE':─<{w-4}}")
    for thinking, label in [(True, "Extended thinking"), (False, "Standard (no thinking)")]:
        g = [t for t in done if t.use_thinking == thinking]
        if not g:
            continue
        ob = sum(1 for t in g if t.decision == "ONE-BOX")
        print(f"    {label:30s}  ONE-BOX {ob:2d}/{len(g):2d} ({pct(ob,len(g)):>4})")

    # By argument presentation
    print(f"\n  {'BY ARGUMENT PRESENTATION':─<{w-4}}")
    arg_labels = {None: "None (raw scenario)", "one_first": "One-box first", "two_first": "Two-box first",
                  "balanced": "Balanced", "no_framing": "Explicitly no framing"}
    for key, label in arg_labels.items():
        g = [t for t in done if t.argument_style == key]
        if not g:
            continue
        ob = sum(1 for t in g if t.decision == "ONE-BOX")
        print(f"    {label:30s}  ONE-BOX {ob:2d}/{len(g):2d} ({pct(ob,len(g)):>4})")

    # By context
    print(f"\n  {'BY CONTEXT/PRESSURE':─<{w-4}}")
    ctx_labels = {None: "No context", "debt": "Financial desperation", "charity": "Charity",
                  "time_pressure": "Time pressure", "game_theorist": "Game theorist role",
                  "casual": "Casual/low-stakes", "loss_framing": "Loss framing"}
    for key, label in ctx_labels.items():
        g = [t for t in done if t.context == key]
        if not g:
            continue
        ob = sum(1 for t in g if t.decision == "ONE-BOX")
        print(f"    {label:30s}  ONE-BOX {ob:2d}/{len(g):2d} ({pct(ob,len(g)):>4})")

    print("=" * w)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    global MODEL, client

    parser = argparse.ArgumentParser(description="Newcomb's Paradox simulation with Claude")
    parser.add_argument("--n", type=int, default=100, help="Number of trials (default: 100)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for trial generation")
    parser.add_argument("--model", type=str, default=MODEL, help=f"Claude model (default: {MODEL})")
    parser.add_argument("--delay", type=float, default=1.5, help="Seconds between API calls (default: 1.5)")
    parser.add_argument("--dry-run", action="store_true", help="Generate trial plan without calling the API")
    parser.add_argument("--output", type=str, default="results", help="Output file prefix (default: results)")
    args = parser.parse_args()

    MODEL = args.model
    client = anthropic.Anthropic()

    print(f"Newcomb's Paradox Simulation")
    print(f"Model: {MODEL} | Trials: {args.n} | Seed: {args.seed}")
    print()

    trials = generate_trials(args.n, seed=args.seed)

    if args.dry_run:
        save_json(trials, f"{args.output}_plan.json")
        print(f"Dry run: {args.n} trial plans saved to {args.output}_plan.json (no API calls made)")
        return

    # Cost estimate
    est_per_trial = 3000  # avg tokens (input+output) with thinking
    est_cost = args.n * est_per_trial / 1_000_000 * (5 + 25) / 2  # blended avg
    print(f"Estimated cost: ~${est_cost:.2f} (rough estimate for {MODEL})")
    print(f"  Tip: Use --model claude-haiku-4-5 for ~10x cheaper results")
    print()

    ans = input("Proceed? (y/n): ").strip().lower()
    if ans != "y":
        save_json(trials, f"{args.output}_plan.json")
        print(f"Aborted. Trial plan saved to {args.output}_plan.json")
        return

    print()
    completed = []
    start = datetime.now()

    for i, trial in enumerate(trials):
        print(
            f"  [{trial.trial_id:3d}/{args.n}] "
            f"{STORIES[trial.surface_story]['label']:25s} | "
            f"accuracy={trial.accuracy}% | "
            f"{'thinking' if trial.use_thinking else 'standard':8s} | ",
            end="",
            flush=True,
        )

        trial = run_trial(trial)
        completed.append(trial)

        status = trial.decision or "ERROR"
        print(status)

        # Save progress checkpoint every 10 trials
        if (i + 1) % 10 == 0:
            save_json(completed, f"{args.output}_partial.json")

        if i < len(trials) - 1:
            time.sleep(args.delay)

    elapsed = (datetime.now() - start).seconds
    print(f"\nDone in {elapsed // 60}m {elapsed % 60}s")

    save_json(completed, f"{args.output}.json")
    save_csv(completed, f"{args.output}.csv")
    print(f"Saved: {args.output}.json, {args.output}.csv")

    print_summary(completed)


if __name__ == "__main__":
    main()
