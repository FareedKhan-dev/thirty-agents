"""Chapter 3 run: one pass with the whole playbook, and one worker per rule, on the 25 sampled contracts.

  --pilot   the first 3 contracts in sample order
Contracts run one at a time; inside each, the first worker runs alone and the other 19 in parallel.
Paid calls need AGENTS30_SPEND_OK=1. Every answer is cached, so a rerun replays at $0.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents30 import config  # noqa: E402
from agents30.agents import a03_playbook as ch  # noqa: E402
from agents30.clients import ClaudeClient  # noqa: E402
from agents30.store import Ledger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    data = ch.build_data()
    contracts = data["contracts"][:3] if a.pilot else data["contracts"]
    client = ClaudeClient(ch.CHAPTER, max_inflight=10)
    run = "pilot" if a.pilot else "main"
    before, t0 = Ledger.at().spent("claude", ch.CHAPTER), time.time()
    rows = []
    for c in contracts:
        row = ch.run_contract(client, c, data["playbook"], run)
        rows.append(row)
        sc = ch.score([row])
        print(f"  contract {row['idx']:>3} ({row['chars']:>7,} chars)  one pass F1 {sc['naive']['f1']:.2f} "
              f"(missed {sc['naive']['fn']}, extra {sc['naive']['fp']})  workers F1 {sc['agent']['f1']:.2f} "
              f"(missed {sc['agent']['fn']}, extra {sc['agent']['fp']})  ${row['naive']['cost'] + row['agent']['cost']:.4f}",
              flush=True)
    sc = ch.score(rows)
    out = config.RUNS / "results" / ("ch03_pilot.json" if a.pilot else "ch03.json")
    out.write_text(json.dumps({"rows": rows, "score": sc, "spent_usd": Ledger.at().spent("claude", ch.CHAPTER) - before,
                               "wall_s": round(time.time() - t0, 1)}, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(sc, indent=1))
    print(f"  spent this run ${Ledger.at().spent('claude', ch.CHAPTER) - before:.4f}")


if __name__ == "__main__":
    main()
