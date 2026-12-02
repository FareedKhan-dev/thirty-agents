"""Chapter 2 run: the one-call extractor and the chain with gates, on the 25 sampled receipts.

  --pilot      the first 3 receipts in sample order
  --workers N  receipts in parallel (default 4)
Paid calls need AGENTS30_SPEND_OK=1. Every answer is cached, so a rerun replays at $0.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents30 import config  # noqa: E402
from agents30.agents import a02_chain as ch  # noqa: E402
from agents30.clients import ClaudeClient  # noqa: E402
from agents30.store import Ledger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    receipts = ch.build_data()["receipts"]
    sample = ch.draw_sample(receipts)
    items = sample[:3] if a.pilot else sample
    client = ClaudeClient(ch.CHAPTER, max_inflight=a.workers * 2)
    run = "pilot" if a.pilot else "main"
    before, t0 = Ledger.at().spent("claude", ch.CHAPTER), time.time()

    def one(r):
        row = ch.run_item(client, r, run)
        n, c = row["naive"], row["chain"]
        print(f"  {row['id']:<15} lines {row['gold_lines']:>2}  one call {'right' if n['right'] else 'WRONG':<5} "
              f"{','.join(n['wrong_fields']) or '-':<22} gates {','.join(n['gates_failed']) or '-':<12} | chain "
              f"{'right' if c['right'] else 'WRONG':<5} {c['status']:<7} {','.join(c['wrong_fields']) or '-'}",
              flush=True)
        return row

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        rows = list(pool.map(one, items))
    sc = ch.score(rows)
    out = config.RUNS / "results" / ("ch02_pilot.json" if a.pilot else "ch02.json")
    out.write_text(json.dumps({"rows": rows, "score": sc, "spent_usd": Ledger.at().spent("claude", ch.CHAPTER) - before,
                               "wall_s": round(time.time() - t0, 1)}, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(sc, indent=1))
    print(f"  spent this run ${Ledger.at().spent('claude', ch.CHAPTER) - before:.4f}; "
          f"chapter total ${Ledger.at().spent('claude', ch.CHAPTER):.4f}")


if __name__ == "__main__":
    main()
