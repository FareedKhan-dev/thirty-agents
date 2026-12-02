"""Chapter 18 run: knowledge-graph RAG against one search, on 2WikiMultiHopQA's compositional questions.

  main [--first]   the graph built once, then both designs on the sample (--first: item 1 only), scored
Paid calls need AGENTS30_SPEND_OK=1, and every answer is cached, so a rerun replays at $0.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents30.agents import a18_graph as ch  # noqa: E402
from agents30.clients import ClaudeClient  # noqa: E402
from agents30.store import Ledger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["main"])
    ap.add_argument("--first", action="store_true")
    a = ap.parse_args()
    before, t0 = Ledger.at().spent("claude", ch.CHAPTER), time.time()
    res = ch.run_designs(ClaudeClient(ch.CHAPTER), first_only=a.first)
    print(f"  paragraphs {res['paragraphs']}, triples {res['triples']}, entities {res['entities']}")
    for key, r in res["items"].items():
        print(f"  {key[:8]} " + "  ".join(f"{d}: {r[d]['answer'][:28]!r:<32} cover {r[d]['cover']} em {r[d]['em']}"
                                         for d in ("single", "walk")))
    print(f"  spent ${Ledger.at().spent('claude', ch.CHAPTER) - before:.4f} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
