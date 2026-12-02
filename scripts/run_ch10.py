"""Chapter 10 run: a direct answer, free code over the model's program, and edits solved by the solver, on 30
OptiGuide coffee what-if questions.

  free      the free check only (our port against every recorded answer, and which edits change the plan)
  --pilot   the first 3 questions in sample order
Paid calls need AGENTS30_SPEND_OK=1, and every answer is cached, so a rerun replays at $0.
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents30 import config  # noqa: E402
from agents30.agents import a10_solver as ch  # noqa: E402
from agents30.clients import ClaudeClient  # noqa: E402
from agents30.store import Ledger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", nargs="?", default="run", choices=["run", "free"])
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--designs", default=",".join(ch.DESIGNS))
    a = ap.parse_args()
    if a.step == "free":
        fc = ch.free_check()
        rows = fc["rows"]
        print(f"  base plan: {fc['base']['status']}, cost {fc['base']['cost']}")
        print(f"  gold edits: {len(rows)}; our solver matches the recorded answer on {sum(r['matches'] for r in rows)}; "
              f"edits that change the plan: {sum(r['changes'] for r in rows)}")
        print(f"  by type (edits, changing): "
              f"{ {t: (n, sum(r['changes'] for r in rows if r['type'] == t)) for t, n in collections.Counter(r['type'] for r in rows).items()} }")
        qs = ch.build_data()
        print(f"  sample: {len(qs)} questions; {dict(collections.Counter(q['type'] for q in qs))}; "
              f"infeasible {sum(q['gold_status'] == 'infeasible' for q in qs)}")
        return
    qs = ch.build_data()
    qs = qs[:3] if a.pilot else qs
    client = ClaudeClient(ch.CHAPTER)
    run = "pilot" if a.pilot else "main"
    designs = a.designs.split(",")
    before, t0 = Ledger.at().spent("claude", ch.CHAPTER), time.time()
    rows = {q["id"]: {"id": q["id"], "type": q["type"]} for q in qs}

    def job(spec):
        q, design = spec
        return spec, ch.run_question(client, q, design, run)

    with ThreadPoolExecutor(a.workers) as pool:
        for (q, design), res in pool.map(job, [(q, d) for q in qs for d in designs]):
            rows[q["id"]][design] = res
            print(f"  {q['id']:<30} {design:<10} {'RIGHT' if res['right'] else 'wrong':<6} "
                  f"{res['status']} {res['cost']} (gold {q['gold_status']} {q['gold_cost']}) "
                  f"repairs {res['repairs']} requests {res['requests']} ${res['usd']:.4f}", flush=True)
    rows = [rows[q["id"]] for q in qs]
    spent = Ledger.at().spent("claude", ch.CHAPTER) - before
    out = config.RUNS / "results" / ("ch10_pilot.json" if a.pilot else "ch10.json")
    out.write_text(json.dumps({"rows": rows, "spent_usd": spent, "wall_s": round(time.time() - t0, 1)}, indent=1,
                              default=str), encoding="utf-8", newline="\n")
    for d in designs:
        xs = [r[d] for r in rows if d in r]
        rel = [x["rel_error"] for x in xs if x["rel_error"] is not None]
        print(f"  {d:<10} right {sum(x['right'] for x in xs)}/{len(xs)}  median relative error "
              f"{statistics.median(rel) if rel else None}  repairs {sum(x['repairs'] for x in xs)}  "
              f"cost ${sum(x['usd'] for x in xs):.4f}")
    print(f"  spent this run ${spent:.4f}")


if __name__ == "__main__":
    main()
