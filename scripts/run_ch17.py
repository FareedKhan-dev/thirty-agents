"""Chapter 17 run: agentic RAG with citations against one search, on ObliQA's multi-document questions.

  free             the free check: how many gold passages one search with the question's words finds
  main [--first]   both designs on the sample (--first: item 1 only), each answer scored
Paid calls need AGENTS30_SPEND_OK=1, and every answer is cached, so a rerun replays at $0.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents30.agents import a17_rag as ch  # noqa: E402
from agents30.clients import ClaudeClient  # noqa: E402
from agents30.store import Ledger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["free", "main"])
    ap.add_argument("--first", action="store_true")
    a = ap.parse_args()
    before, t0 = Ledger.at().spent("claude", ch.CHAPTER), time.time()
    if a.step == "free":
        index = ch.Index(ch.passages())
        for item in ch.sample():
            top = {p["id"] for p in index.search(item["question"], k=ch.K)}
            print(f"  {item['id'][:8]} abstain {item['abstain']!s:<5} gold {len(item['gold'])} in the top {ch.K}: "
                  f"{len(top & set(item['gold']))}")
    else:
        res = ch.run_designs(ClaudeClient(ch.CHAPTER), first_only=a.first)
        for key, r in res["items"].items():
            print(f"  {key[:8]} " + "  ".join(
                f"{d}: right {r[d]['score']['right']!s:<5} cited gold {r[d]['score']['gold_cited']}/"
                f"{r[d]['score']['gold']} read {len(r[d]['read'])}" for d in ("single", "agentic")))
    print(f"  spent ${Ledger.at().spent('claude', ch.CHAPTER) - before:.4f} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
