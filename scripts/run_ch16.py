"""Chapter 16 run: a coding agent turns an issue into a tested fix, on more-itertools' own bug fixes.

  one KEY             the free check of one fix, printed (the first item runs alone)
  free                the sample rule: the newest fixes whose tests fail before and pass after, in the container
  main [--first]      the three designs on the sample (--first: item 1 only), each patch scored on the fix's tests
Paid calls need AGENTS30_SPEND_OK=1, and every answer is cached, so a rerun replays at $0.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents30.agents import a16_issue as ch  # noqa: E402
from agents30.clients import ClaudeClient  # noqa: E402
from agents30.store import Ledger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["one", "free", "main"])
    ap.add_argument("key", nargs="?")
    ap.add_argument("--first", action="store_true")
    a = ap.parse_args()
    client = ClaudeClient(ch.CHAPTER)
    before, t0 = Ledger.at().spent("claude", ch.CHAPTER), time.time()
    rows = ch.load_candidates()
    if a.step == "one":
        item = next(r for r in rows if r["key"] == (a.key or rows[0]["key"]))
        ch.prepare(client, [item])
        c = ch.check_item(client, item)
        print(f"  {item['key']}: qualifies {c['qualifies']}; fail before, pass after {c['f2p']}")
        print(f"  pass before and after {c['p2p_count']}; old suite passes {c['old_pass_count']}; "
              f"broken by the fix {c['gold_broke']}; failing both {c['fail_both'][:6]}; stopped {c['stopped']}")
        print(f"  counts {c['counts']}")
    elif a.step == "free":
        out = ch.free_check(client)
        for key, c in out["checked"].items():
            print(f"  {key:<58} {'yes' if c['qualifies'] else 'no ':<4} f2p {len(c['f2p'])} p2p {c['p2p_count']} "
                  f"broke {len(c['gold_broke'])} both {len(c['fail_both'])} stopped {c['stopped']}")
        print(f"  sample: {len(out['sample'])} fixes")
    else:
        res = ch.run_designs(client, first_only=a.first)
        for key, r in res["items"].items():
            print(f"  {key[:40]:<40} " + "  ".join(
                f"{d}: {'yes' if r[d]['score']['resolved'] else 'no '} {r[d]['requests']:>2} req ${r[d]['usd']:.4f}"
                for d in ch.DESIGNS if d in r))
    print(f"  spent ${Ledger.at().spent('claude', ch.CHAPTER) - before:.4f} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
