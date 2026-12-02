"""Chapter 20 run: the fact-first scribe against one call, on ACI-Bench role-played visits.

  free             the free purpose check: lines with a negation, a number, a dose
  main [--first]   both scribes on the sample (--first: item 1 only), each note judged by Claude Sonnet 5.5
Paid calls need AGENTS30_SPEND_OK=1, and every answer is cached, so a rerun replays at $0.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents30.agents import a20_scribe as ch  # noqa: E402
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
        for d in ("naive", "agent", "reference"):
            j = r[d]["judged"]
            cells.append(f"{d}: {j['sentences']} sent, {j['unsupported']} unsup, {j['contradicted']} contra, "
                         f"{j['covered']}/{j['checklist']} covered")
        ag = r["agent"]
        print(f"  {key}  " + " | ".join(cells))
        print(f"         agent facts {len(ag['facts'])}, held {len(ag['held'])}, dropped {len(ag['dropped'])}, "
              f"unused {len(ag['unused'])}, missing listed {ag['surfaced']['listed']}/{ag['surfaced']['missing']}")
    print(f"  spent ${Ledger.at().spent('claude', ch.CHAPTER) - before:.4f} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
