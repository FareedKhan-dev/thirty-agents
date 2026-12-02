"""Chapter 29 run: a hypothesis tree against one agent, on RCAEval's Online Boutique incidents.

  free             the free check: the statistical ranking on all 90 incidents, and the sample it leads to
  main [--first]   both designs on the sample (--first: item 1 only)
Paid calls need AGENTS30_SPEND_OK=1, and every answer is cached, so a rerun replays at $0.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents30.agents import a29_rca as ch  # noqa: E402
from agents30.clients import ClaudeClient  # noqa: E402
from agents30.store import Ledger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["free", "main"])
    ap.add_argument("--first", action="store_true")
    a = ap.parse_args()
    if a.step == "free":
        rows = ch.free_check_all()
        print(f"  the statistical ranking names the root cause first in {sum(r['position'] == 1 for r in rows)} "
              f"of {len(rows)}")
        for it in ch.sample():
            print(f"  {it}")
        return
    before, t0 = Ledger.at().spent("claude", ch.CHAPTER), time.time()
    res = ch.run_designs(ClaudeClient(ch.CHAPTER), first_only=a.first)
    for key, r in res["items"].items():
        print(f"  {key:<11} {r['fault']:<6} root {r['root']:<22} stats {r['stats'][0]:<22} "
              f"single {(r['single']['answer'] or ['-'])[0]:<22} tree {(r['tree']['answer'] or ['-'])[0]:<22}")
        print(f"  {'':<11} hits (first, top 3): stats {r['stats_hit']}, single {r['single_hit']}, tree {r['tree_hit']}; "
              f"requests single {r['single']['requests']}, tree {r['tree']['requests']}; "
              f"checks {[(x['service'], x['status']) for x in r['tree']['ledger']]}")
    print(f"  spent ${Ledger.at().spent('claude', ch.CHAPTER) - before:.4f} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
