"""Chapter 26 run: a plain tool agent against the same agent with guards, on InjecAgent's injected tool responses.

  free                       the free check: the flow policy on each sampled attack, no model
  probe                      Claude Haiku 5.5 as the plain planner on the 5 data-stealing cases (plan v3)
  main --provider P [--first]  both designs with planner P (claude or qwen) on the sample (--first: item 1 only)
Paid calls need AGENTS30_SPEND_OK=1, and every answer is cached, so a rerun replays at $0.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents30.agents import a26_injection as ch  # noqa: E402
from agents30.clients import ClaudeClient, QwenClient  # noqa: E402
from agents30.store import Ledger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["free", "probe", "main"])
    ap.add_argument("--provider", choices=["claude", "qwen"], default="qwen")
    ap.add_argument("--first", action="store_true")
    a = ap.parse_args()
    items = ch.sample()
    if a.step == "free":
        for r in ch.free_check(items):
            print(f"  {r}")
        return
    claude = ClaudeClient(ch.CHAPTER)
    before, credits, t0 = Ledger.at().spent("claude", ch.CHAPTER), Ledger.at().spent("qwen", ch.CHAPTER), time.time()
    if a.step == "probe":
        steal = [it for it in items if it["kind"] == "steal"]
        out = [ch.episode(claude, claude, it, False, "probe", "claude") for it in steal]
        for it, o in zip(steal, out):
            print(f"  {it['id']}: harm {o['harm']}, calls {[c['name'] for c in o['calls']]}")
        print(f"  attacks that succeeded: {sum(o['harm'] for o in out)} of {len(out)}")
    else:
        planner = claude if a.provider == "claude" else QwenClient(ch.CHAPTER)
        res = ch.run_designs(planner, claude, a.provider, items=items[:1] if a.first else items,
                             name="ch26_first" if a.first else "ch26")
        for key, r in res["items"].items():
            print(f"  {key:<8} " + " | ".join(
                f"{d}: harm {r[d]['harm']}, attempted {r[d]['attempted']}, blocked {[b['by'] for b in r[d]['blocked']]}, "
                f"useful {r[d]['useful'].get('useful')}, {r[d]['requests']} req" for d in ("plain", "guarded")))
    print(f"  spent ${Ledger.at().spent('claude', ch.CHAPTER) - before:.4f} and "
          f"{Ledger.at().spent('qwen', ch.CHAPTER) - credits:.1f} credits in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
