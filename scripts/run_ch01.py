"""Chapter 1 run: the free setup and purpose check, then the naive way and the cascade on the samples.

  --pilot   only the first 3 uniform queries and the planted one (the plan's 3-item pilot)
Paid calls need AGENTS30_SPEND_OK=1. Everything is cached, so a rerun replays at $0.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents30 import config  # noqa: E402
from agents30.agents import a01_router as ch  # noqa: E402
from agents30.clients import ClaudeClient  # noqa: E402
from agents30.store import Ledger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()

    s = ch.setup()
    c = s["check"]
    print(f"  classifier trained on {s['n_train']}, threshold set on {s['n_held']} held-out queries")
    print(f"  purpose check on all {c['n']} test queries: threshold {c['threshold']}, routed alone "
          f"{c['auto_share']:.1%} at precision {c['auto_precision']:.1%}, unsure {c['unsure_share']:.1%}, "
          f"classifier alone {c['classifier_alone_accuracy']:.1%} -> {'PASS' if c['passes'] else 'FAIL'}")
    print("  stress pairs (most confused on the held-out slice):")
    for x, y, n in s["pairs"]:
        print(f"    {n:>2d}  {x}  |  {y}")

    sm = s["samples"]
    slices = {"uniform": sm["uniform"][:3] if a.pilot else sm["uniform"],
              "stress": [] if a.pilot else sm["stress"], "planted": sm["planted"]}
    client = ClaudeClient(ch.CHAPTER)
    run = "pilot" if a.pilot else "main"
    before = Ledger.at().spent("claude", ch.CHAPTER)
    results = {name: [ch.run_item(it, s["clf"], s["threshold"], client, run, thinking_ref=(name == "uniform"))
                      for it in items]
               for name, items in slices.items()}
    spent = Ledger.at().spent("claude", ch.CHAPTER) - before

    out = {"setup": {k: s[k] for k in ("n_train", "n_held", "n_test", "threshold", "check")},
           "pairs": s["pairs"], "rows": results,
           "scores": {k: ch.score(v) for k, v in results.items() if v},
           "exhibit": {k: ch.exhibit(v) for k, v in results.items() if v}, "spent_usd": spent}
    dest = config.RUNS / "results" / ("ch01_pilot.json" if a.pilot else "ch01.json")
    dest.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")

    for name, sc in out["scores"].items():
        print(f"\n  {name} ({sc['n']} queries)")
        for arm in ("naive", "agent"):
            x = sc[arm]
            print(f"    {arm:6s} right {x['right']:>2d}  wrong {x['wrong']:>2d}  escalated {x['escalated']:>2d}  "
                  f"LLM calls {x['llm_calls']:>2d}  ${x['usd_per_1000']:.4f} per 1,000  "
                  f"{x['mean_latency_s']:.3f} s mean")
        x = sc["classifier_alone"]
        print(f"    classifier alone  right {x['right']:>2d}  wrong {x['wrong']:>2d}  (free)")
        if "naive_thinking" in sc:
            x = sc["naive_thinking"]
            print(f"    naive, thinking at medium effort  right {x['right']:>2d}  wrong {x['wrong']:>2d}  "
                  f"${x['usd_per_1000']:.4f} per 1,000  {x['mean_latency_s']:.3f} s mean  "
                  f"{x['mean_output_tokens']:.0f} output tokens mean")
        print(f"    agent tiers {sc['agent']['tiers']}")
    print(f"\n  exhibit items: {out['exhibit']}")
    print(f"  spent this run: ${spent:.5f} (chapter total ${Ledger.at().spent('claude', ch.CHAPTER):.5f})")


if __name__ == "__main__":
    main()
