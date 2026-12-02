"""Chapter 27 run: let every call run, restart after each decision, or pause and resume through a gateway.

  free   the free check: the sampled tasks' gold changes, their tiers, and whether repeating them changes the database
  main   all three designs on the sample
Paid calls need AGENTS30_SPEND_OK=1, and every answer is cached, so a rerun replays at $0.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents30.agents import a27_gateway as ch  # noqa: E402
from agents30.clients import ClaudeClient  # noqa: E402
from agents30.store import Ledger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["free", "main"])
    a = ap.parse_args()
    if a.step == "free":
        for r in ch.free_check():
            print(f"  task {r['task']:>3} initial state {r['initial_state']} repeat changes the database "
                  f"{r['repeat_changes_db']}")
            print(f"      {r['gold']}")
        return
    before, t0 = Ledger.at().spent("claude", ch.CHAPTER), time.time()
    res = ch.run_designs(ClaudeClient(ch.CHAPTER))
    for tid, r in res["items"].items():
        print(f"  task {tid}: gold {[g['name'] for g in r['gold']]}")
        for d in ("allow", "restart", "gateway"):
            x = r[d]
            print(f"      {d:<8} {x['status']:<16} db {str(x['db_match']):<5} pauses {x['pauses']} restarts "
                  f"{x['restarts']} writes {len(x['writes'])} dup {x['duplicates']} unrequested {x['unrequested']} "
                  f"requests {x['requests']} ${x['usd']:.4f}")
    print(f"\n  spent ${Ledger.at().spent('claude', ch.CHAPTER) - before:.4f} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
