"""Grade an agent's decisions against the PokerBench golden set.

PokerBench format (each record):
    {
      "instruction": "<natural-language scenario>",
      "output": "call" | "fold" | "check" | "raise N"
    }

The instruction is structured but not JSON, so we feed it to the LLM agent
as a drop-in prompt and parse the reply. For the heuristic agent we would
need a full PokerBench→turn-dict parser; that is NOT included here (the
dataset is solver-labeled and meant for LLM eval).

Usage:
    python3.11 -m orchestrator.grade --provider deepseek --split preflop_test --n 200
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm.provider import make_provider

log = logging.getLogger("grade")

# PokerBench dataset root. Download from https://huggingface.co/datasets/RZ412/PokerBench
# and point POKERBENCH_DATA_DIR at it (default: sibling dir `../pokerbench_data`).
_REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("POKERBENCH_DATA_DIR",
                               str(_REPO_ROOT.parent / "pokerbench_data")))

SPLITS = {
    "preflop_test": "preflop_1k_test_set_prompt_and_label.json",
    "preflop_train": "preflop_60k_train_set_prompt_and_label.json",
    "postflop_test": "postflop_10k_test_set_prompt_and_label.json",
    "postflop_train": "postflop_500k_train_set_prompt_and_label.json",
}

SYSTEM_PROMPT = (
    "You are a world-class poker strategist. Given the game scenario, "
    "output ONLY the optimal action on one line: "
    "`fold`, `check`, `call`, `bet <amount>`, or `raise <amount>`. "
    "No prose."
)

_ACT_RE = re.compile(
    r"(?P<action>fold|check|call|raise|bet|allin|all-in|all in)"
    r"(?:\s*(?:to\s+)?(?P<amt>\d+(?:\.\d+)?))?",
    re.IGNORECASE,
)


def _normalize(s: str) -> Tuple[str, float]:
    """Turn a free-form action string into (action, amount) canonical form."""
    m = _ACT_RE.search(s.strip())
    if not m:
        return ("", 0.0)
    act = m.group("action").lower().replace("-", "").replace(" ", "")
    if act == "allin":
        act = "allin"
    amt = float(m.group("amt")) if m.group("amt") else 0.0
    return (act, amt)


def _match(pred: Tuple[str, float], gold: Tuple[str, float]) -> str:
    """Return 'exact', 'action_only', or 'miss'."""
    if not pred[0]:
        return "miss"
    if pred[0] != gold[0]:
        # raise and bet are often interchangeable
        if {pred[0], gold[0]} == {"raise", "bet"}:
            pass
        else:
            return "miss"
    # Action matches. If no gold amount, counts as exact.
    if gold[1] == 0.0:
        return "exact"
    # Within 15% amount -> exact; same action -> action_only
    if gold[1] and abs(pred[1] - gold[1]) / max(gold[1], 1.0) <= 0.15:
        return "exact"
    return "action_only"


def grade(
    provider_name: str,
    model: str | None,
    split: str,
    n: int = 200,
    seed: int = 0,
    out_path: Path | None = None,
) -> Dict[str, float]:
    provider = make_provider(provider_name, model)
    path = DATA_DIR / SPLITS[split]
    data = json.loads(path.read_text())
    rng = random.Random(seed)
    rng.shuffle(data)
    data = data[:n]

    counts = {"exact": 0, "action_only": 0, "miss": 0}
    errors: List[Dict] = []
    t0 = time.time()

    for i, row in enumerate(data, 1):
        prompt = row["instruction"]
        gold_raw = row["output"]
        try:
            reply = provider.complete(
                system=SYSTEM_PROMPT, user=prompt, max_tokens=20, timeout=15.0,
            )
        except Exception as e:
            log.warning("API error on %d: %s", i, e)
            counts["miss"] += 1
            continue

        pred = _normalize(reply)
        gold = _normalize(gold_raw)
        verdict = _match(pred, gold)
        counts[verdict] += 1

        if verdict == "miss":
            errors.append({
                "idx": i, "gold": gold_raw, "pred_raw": reply,
                "instruction": prompt[:300],
            })

        if i % 25 == 0:
            elapsed = time.time() - t0
            rate = i / elapsed if elapsed > 0 else 0.0
            log.info(
                "[%d/%d] exact=%d action=%d miss=%d  (%.1f examples/s)",
                i, len(data), counts["exact"], counts["action_only"],
                counts["miss"], rate,
            )

    total = sum(counts.values())
    metrics = {
        "provider": provider.name,
        "split": split,
        "n": total,
        "exact_rate": counts["exact"] / total if total else 0.0,
        "action_rate": (counts["exact"] + counts["action_only"]) / total if total else 0.0,
        "miss_rate": counts["miss"] / total if total else 0.0,
        "elapsed_sec": time.time() - t0,
    }

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({
            "metrics": metrics, "errors": errors[:50],
        }, indent=2))

    return metrics


def main() -> None:
    p = argparse.ArgumentParser(description="Grade agent on PokerBench")
    p.add_argument("--provider", default="claude-cli",
                   choices=["claude-cli", "claude", "deepseek"])
    p.add_argument("--model", default=None)
    p.add_argument("--split", default="preflop_test", choices=list(SPLITS.keys()))
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="path for detailed JSON report")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args()

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    out = Path(args.out) if args.out else None
    metrics = grade(args.provider, args.model, args.split, args.n, args.seed, out)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
