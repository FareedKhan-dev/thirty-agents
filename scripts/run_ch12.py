"""Chapter 12 run: one call against a writer and a separate grader, on five IFEval prompts.

  free   the free check: the sample, its instructions, and every checker run on a known pass and fail
  main   both designs on the sample
Paid calls need AGENTS30_SPEND_OK=1, and every answer is cached, so a rerun replays at $0.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents30.agents import a12_evaluator as ch  # noqa: E402
from agents30.clients import ClaudeClient  # noqa: E402
from agents30.store import Ledger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["free", "main"])
    a = ap.parse_args()
    if a.step == "free":
        ok = [p for p in ch.prompts() if len(p["instruction_id_list"]) >= ch.MIN_INSTRUCTIONS
              and all(i in ch.CHECKS for i in p["instruction_id_list"])]
        print(f"  {len(ch.prompts())} prompts, {len(ok)} eligible")
        for it in ch.sample():
            print(f"  {it['key']}: {it['instruction_id_list']}")
            print(f"      {it['prompt'][:160]}")
        return
    before, t0 = Ledger.at().spent("claude", ch.CHAPTER), time.time()
    res = ch.run_designs(ClaudeClient(ch.CHAPTER))
    for key, r in res["items"].items():
        loop = r["loop"]
        print(f"  {key}: one call {r['one']['checks']} | loop {r['loop']['checks']} after {len(loop['rounds'])} grades "
              f"(grader all_met by round {[g['grade']['all_met'] for g in loop['rounds']]}, "
              f"checks by round {[g['checks'] for g in loop['rounds']]})")
    print(f"\n  spent ${Ledger.at().spent('claude', ch.CHAPTER) - before:.4f} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
