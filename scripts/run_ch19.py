"""Chapter 19 run: one agent against one worker per person, on the 2020 to 2024 Physics laureates.

  free   the free check: the gold facts on each page, and the sample
  main   both designs
Paid calls need AGENTS30_SPEND_OK=1, and every answer is cached, so a rerun replays at $0.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents30.agents import a19_wide as ch  # noqa: E402
from agents30.clients import ClaudeClient  # noqa: E402
from agents30.store import Ledger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["free", "main"])
    a = ap.parse_args()
    if a.step == "free":
        for r in ch.free_check():
            print(f"  {r['name']:<22} date on page {r['dob_on_page']}, place on page {r['pob_on_page']}")
        return
    before, t0 = Ledger.at().spent("claude", ch.CHAPTER), time.time()
    res = ch.run_designs(ClaudeClient(ch.CHAPTER))
    for d in ("single", "team"):
        s = res[d]["score"]
        print(f"  {d:<7} rows {sum(x['row'] for x in s)} dates {sum(x['date'] for x in s)} places "
              f"{sum(x['place'] for x in s)} quotes {sum(x['quotes'] for x in s)} of {len(s)}; requests "
              f"{res[d]['requests']}, reads {len(res[d]['reads'])}, ${res[d]['usd']:.4f}")
        for x in s:
            if not (x["row"] and x["date"] and x["place"] and x["quotes"]):
                print(f"      {x}")
    print(f"\n  spent ${Ledger.at().spent('claude', ch.CHAPTER) - before:.4f} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
