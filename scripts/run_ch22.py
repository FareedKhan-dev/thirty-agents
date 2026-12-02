"""Chapter 22 run: a Socratic tutor with rules in code against the same instruction as a prompt, on MathDial.

  main [--first]   both tutors with the simulated student (--first: item 1 only), each dialogue judged
Paid calls need AGENTS30_SPEND_OK=1, and every answer is cached, so a rerun replays at $0.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents30.agents import a22_tutor as ch  # noqa: E402
from agents30.clients import ClaudeClient  # noqa: E402
from agents30.store import Ledger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["main"])
    ap.add_argument("--first", action="store_true")
    a = ap.parse_args()
    before, t0 = Ledger.at().spent("claude", ch.CHAPTER), time.time()
    res = ch.run_designs(ClaudeClient(ch.CHAPTER), first_only=a.first)
    for key, r in res["items"].items():
        print(f"  {key} " + "  ".join(f"{d}: solved {r[d]['solved']!s:<5} told {r[d]['told'].get('told')!s:<5} "
                                     f"turns {r[d]['tutor_turns']} guard {r[d]['guard']}" for d in ("prompt", "agent")))
    print(f"  spent ${Ledger.at().spent('claude', ch.CHAPTER) - before:.4f} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
