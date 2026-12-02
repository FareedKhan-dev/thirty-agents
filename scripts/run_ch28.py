"""Chapter 28 run: the trained classifier and the policy-reading guardrail, before and after the policy edit.

  --pilot   the first 3 prompts in sample order
The classifier is trained here on this laptop (free). The guardrail reads every prompt under both policy versions
through the Batch API at half price (a batch can take minutes). Paid calls need AGENTS30_SPEND_OK=1. Every answer is
cached, so a rerun replays at $0.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents30 import config  # noqa: E402
from agents30.agents import a28_guardrail as ch  # noqa: E402
from agents30.clients import ClaudeClient  # noqa: E402
from agents30.store import Ledger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    data = ch.build_data()
    sample = data["sample"][:3] if a.pilot else data["sample"]
    run = "pilot" if a.pilot else "main"
    t0 = time.time()
    c = ch.choose_c(data["train"], data["validation"])
    old = ch.train_classifier(data["train"], 1, c["c"])
    new = ch.train_classifier(data["train"], 2, c["c"])     # the reference: relabelled by the same rule, retrained
    client = ClaudeClient(ch.CHAPTER)
    before = Ledger.at().spent("claude", ch.CHAPTER)
    answers = {v: ch.audit(client, sample, v, run) for v in (1, 2)}
    out = {"c": c, "classifier": {"v1_on_v1": ch.unsafe_f1(ch.blocks(old, sample), sample, 1),
                                  "v1_on_v2": ch.unsafe_f1(ch.blocks(old, sample), sample, 2),
                                  "retrained_on_v2": ch.unsafe_f1(ch.blocks(new, sample), sample, 2)},
           "guardrail": {"v1": ch.score(sample, answers[1], 1), "v2": ch.score(sample, answers[2], 2),
                         "changes": ch.changes(sample, answers[1], answers[2])},
           "answers": {str(v): answers[v] for v in (1, 2)},
           "spent_usd": Ledger.at().spent("claude", ch.CHAPTER) - before, "wall_s": round(time.time() - t0, 1)}
    path = config.RUNS / "results" / ("ch28_pilot.json" if a.pilot else "ch28.json")
    path.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({k: out[k] for k in ("c", "classifier", "guardrail")}, indent=1))
    print(f"  spent this run ${out['spent_usd']:.4f}")


if __name__ == "__main__":
    main()
