"""Chapter 7 run: ordinary tool calls against code mode, on 25 M3ToolEval tasks, with records at 1 and 50 times.

  free      the free check only: the tokens of each task's distinct gold calls at both sizes (no paid call)
  --pilot   the first 3 tasks in sample order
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
from agents30.agents import a07_codemode as ch  # noqa: E402
from agents30.clients import ClaudeClient  # noqa: E402
from agents30.store import Ledger  # noqa: E402


def free(client, tasks) -> None:
    fc = ch.free_check(client, tasks)
    print(f"  {'task':<44} {'gold':>4} {'distinct':>8} {'tokens x1':>10} {'tokens x50':>11}")
    for r in fc["tasks"]:
        print(f"  {r['name'].split('/')[1][:44]:<44} {r['gold_calls']:>4} {r['distinct_calls']:>8} "
              f"{r['tokens_x1']:>10,} {r['tokens_x50']:>11,}")
    print(f"  median distinct calls {fc['median_distinct_calls']}, median tokens {fc['median_tokens_x1']:,} at 1x "
          f"and {fc['median_tokens_x50']:,} at 50x, largest {fc['max_tokens_x50']:,}")
    (config.RUNS / "results" / "ch07_free.json").write_text(json.dumps(fc, indent=1), encoding="utf-8", newline="\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", nargs="?", default="run", choices=["run", "free"])
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    data = ch.build_data()
    tasks = data["tasks"][:3] if a.pilot else data["tasks"]
    client = ClaudeClient(ch.CHAPTER)
    if a.step == "free":
        free(client, tasks)
        return
    run = "pilot" if a.pilot else "main"
    before, t0 = Ledger.at().spent("claude", ch.CHAPTER), time.time()

    def job(spec):
        task, arm, scale = spec
        fn = ch.tool_calls if arm == "tool_calls" else ch.code_mode
        return spec, fn(client, task, scale, run)

    specs = [(t, arm, s) for t in tasks for s in ch.SCALES for arm in ch.ARMS]
    rows = {t["name"]: {"name": t["name"], "domain": t["domain"], "gold_calls": t["gold_calls"]} for t in tasks}
    with ThreadPoolExecutor(a.workers) as pool:
        for (task, arm, scale), res in pool.map(job, specs):
            rows[task["name"]][f"{arm}_x{scale}"] = res
            print(f"  {task['name'].split('/')[1][:38]:<38} {arm:<10} x{scale:<3} "
                  f"{'right' if res['right'] else 'WRONG':<6} answer {str(res['answer'])[:24]:<24} "
                  f"requests {res['requests']:>2} calls {res['calls']:>2} tokens {res['input_tokens']:>7,} "
                  f"${res['cost']:.4f}", flush=True)
    rows = [rows[t["name"]] for t in tasks]
    sc = ch.score(rows)
    spent = Ledger.at().spent("claude", ch.CHAPTER) - before
    out = config.RUNS / "results" / ("ch07_pilot.json" if a.pilot else "ch07.json")
    out.write_text(json.dumps({"rows": rows, "score": sc, "spent_usd": spent, "wall_s": round(time.time() - t0, 1)},
                              indent=1, default=str), encoding="utf-8", newline="\n")
    print(json.dumps(sc, indent=1))
    print(f"  spent this run ${spent:.4f}")


if __name__ == "__main__":
    main()
