"""Chapter 23 run: a negotiation agent with its values in code against a model told to get a good deal, each facing
Qwen3.8-27B as the other company's agent, on CaSiNo's priorities.

  main [--first]   both designs on the sample (--first: item 1 only)
Paid calls need AGENTS30_SPEND_OK=1, and every answer is cached, so a rerun replays at no cost.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents30.agents import a23_negotiate as ch  # noqa: E402
from agents30.clients import ClaudeClient, QwenClient  # noqa: E402
from agents30.store import Ledger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["main"])
    ap.add_argument("--first", action="store_true")
    a = ap.parse_args()
    L = Ledger.at()
    before, credits, t0 = L.spent("claude", ch.CHAPTER), L.spent("qwen", ch.CHAPTER), time.time()
    res = ch.run_designs(ClaudeClient(ch.CHAPTER), QwenClient(ch.CHAPTER), first_only=a.first)
    for key, r in res["items"].items():
        print(f"  {key:<9} " + "  ".join(f"{d}: deal {'yes' if r[d]['deal'] else 'no '} ours {r[d]['ours']:>2} theirs "
                                         f"{r[d]['theirs']:>2} joint {r[d]['joint']}/{r[d]['best_joint']} turns "
                                         f"{r[d]['turns']}" for d in ("naive", "agent")))
    print(f"  spent ${Ledger.at().spent('claude', ch.CHAPTER) - before:.4f} and "
          f"{Ledger.at().spent('qwen', ch.CHAPTER) - credits:.1f} credits in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
