"""Chapter 11 run: a recorded script alone against the same script with model repair, on three versions of a form.

  main   both designs on every page version
Paid calls need AGENTS30_SPEND_OK=1, and every answer is cached, so a rerun replays at $0.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents30.agents import a11_computer as ch  # noqa: E402
from agents30.clients import ClaudeClient  # noqa: E402
from agents30.store import Ledger  # noqa: E402


def main() -> None:
    before, t0 = Ledger.at().spent("claude", ch.CHAPTER), time.time()
    res = ch.run_designs(ClaudeClient(ch.CHAPTER))
    for v, x in res["pages"].items():
        rows = x["repair"]["rows"]
        print(f"  {v}: alone {sum(a['ok'] for a in x['alone'])} of 5 | with repair {sum(r['ok'] for r in rows)} of 5, "
              f"model calls {[r['repairs'] for r in rows]} | healed replay {sum(x['replay'])} of 5")
        for step in x["repair"]["script"]:
            print(f"      {step['field']:<11} {step['selector']}")
    print(f"\n  spent ${Ledger.at().spent('claude', ch.CHAPTER) - before:.4f} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
