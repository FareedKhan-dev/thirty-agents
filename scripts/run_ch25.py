"""Chapter 25 run: Claude Haiku 5.5 alone, with a Claude Opus 4.8 advisor, and Opus 4.8 alone, coding CodiEsp notes.

  free             the free check through the NLM code search
  main [--first]   the designs on the sample (--first: item 1 only)
Paid calls need AGENTS30_SPEND_OK=1, and every answer is cached, so a rerun replays at $0.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents30.agents import a25_advisor as ch  # noqa: E402
from agents30.clients import ClaudeClient  # noqa: E402
from agents30.store import Ledger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["free", "main"])
    ap.add_argument("--first", action="store_true")
    a = ap.parse_args()
    if a.step == "free":
        for r in ch.free_check(ch.sample()):
            print(f"  {r}")
        return
    before, t0 = Ledger.at().spent("claude", ch.CHAPTER), time.time()
    res = ch.run_designs(ClaudeClient(ch.CHAPTER), first_only=a.first)
    for key, r in res["items"].items():
        cells = []
        for d in ("alone", "advisor", "opus"):
            if d in r:
                s = r[d]["score"]
                cells.append(f"{d}: {s['tp']}/{s['gold']} right, {s['pred']} given, {r[d]['consults']} consults, "
                             f"{r[d]['requests']} req, ${r[d]['usd']:.4f}")
        print(f"  {key}  " + " | ".join(cells))
    print(f"  spent ${Ledger.at().spent('claude', ch.CHAPTER) - before:.4f} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
