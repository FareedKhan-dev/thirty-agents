"""Chapter 5 run: the free check, then both arms on the sample, each conversation graded by tau2.

  --pilot       the first 2 write tasks and the first no-write task, both arms, trial 0 only
  --trials N    trials per task (default 2)
  --workers N   conversations in parallel (default 6)
  --arms A,B    which arms to run (default prompt,rules). rules2 is version 2 of the rules, written after
                reading the main run. With AGENTS30_CACHE_ONLY=1 an arm replays from the cache at $0.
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
from agents30.agents import a05_service as ch  # noqa: E402
from agents30.clients import ClaudeClient  # noqa: E402
from agents30.store import Ledger  # noqa: E402

OUT = config.RUNS / "ch05"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--arms", default="prompt,rules")
    a = ap.parse_args()
    arms = tuple(x.strip() for x in a.arms.split(",") if x.strip())
    assert set(arms) <= set(ch.ARMS), arms

    sample = ch.draw_sample()
    check = ch.free_check(sample["write"] + sample["no_write"])
    print(f"  free check: {check['tasks']} tasks, {check['gold_writes']} gold writes, "
          f"{len(check['false_refusals'])} refused -> {'PASS' if check['passes'] else 'FAIL'}")
    if not check["passes"]:
        raise SystemExit("the rules block a correct write; fix them before any paid call")

    tasks = (sample["write"][:2] + sample["no_write"][:1]) if a.pilot else sample["write"] + sample["no_write"]
    trials = [0] if a.pilot else list(range(a.trials))
    jobs = [(t, arm, k) for k in trials for t in tasks for arm in arms]
    client = ClaudeClient(ch.CHAPTER, max_inflight=a.workers * 2)
    run = "pilot" if a.pilot else "main"
    before = Ledger.at().spent("claude", ch.CHAPTER)
    t0 = time.time()

    def one(job):
        t, arm, k = job
        dest = OUT / arm / f"task{t}_t{k}.json"
        row = ch.run_conversation(t, arm, k, client, run)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(row, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
        print(f"  {arm:<7} task {t:>4} trial {k}  reward {row['reward']:.0f}  turns {row['turns']:>3}  "
              f"writes {len(row['writes'])}  {row['termination']:<12} ${row['cost']:.4f}", flush=True)
        return {k2: v for k2, v in row.items() if k2 != "simulation"}

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        rows = list(pool.map(one, jobs))
    spent = Ledger.at().spent("claude", ch.CHAPTER) - before
    summary = {"sample": sample, "free_check": check, "trials": trials, "rows": rows, "spent_usd": spent,
               "wall_s": round(time.time() - t0, 1)}
    name = ("summary_pilot" if a.pilot else "summary") + ("" if arms == ("prompt", "rules") else "_" + "_".join(arms))
    (OUT / f"{name}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8",
                                      newline="\n")
    for arm in arms:
        r = [x for x in rows if x["arm"] == arm]
        print(f"\n  {arm}: passed {sum(x['reward'] == 1 for x in r)} of {len(r)} conversations, "
              f"mean cost ${sum(x['cost'] for x in r) / len(r):.4f}")
    print(f"\n  spent this run ${spent:.4f}; chapter total ${Ledger.at().spent('claude', ch.CHAPTER):.4f}; "
          f"{summary['wall_s']} s")


if __name__ == "__main__":
    main()
