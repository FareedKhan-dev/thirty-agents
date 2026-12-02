"""Chapter 9 run: step by step, step by step with the checker, and plan-and-execute, on 25 TravelPlanner trips.

  free      the free check only (the cheapest trip that obeys each request, against its budget)
  --pilot   the first 3 trips in sample order
Paid calls need AGENTS30_SPEND_OK=1, and every answer is cached, so a rerun replays at $0.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents30 import config  # noqa: E402
from agents30.agents import a09_plan as ch  # noqa: E402
from agents30.clients import ClaudeClient  # noqa: E402
from agents30.store import Ledger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", nargs="?", default="run", choices=["run", "free"])
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--designs", default=",".join(ch.DESIGNS))
    a = ap.parse_args()
    trips = ch.build_data()["trips"]
    trips = trips[:3] if a.pilot else trips
    if a.step == "free":
        rows = [dict(ch.lower_bound(t), id=t["id"]) for t in trips]
        print(json.dumps({"median_share": statistics.median(r["share"] for r in rows), "rows": rows}, indent=1))
        return
    client = ClaudeClient(ch.CHAPTER)
    run = "pilot" if a.pilot else "main"
    designs = a.designs.split(",")
    before, t0 = Ledger.at().spent("claude", ch.CHAPTER), time.time()
    rows = {t["id"]: {"id": t["id"], "days": t["days"], "level": t["level"]} for t in trips}

    def job(spec):
        trip, design = spec
        return spec, ch.run_trip(client, trip, design, run)

    with ThreadPoolExecutor(a.workers) as pool:
        for (trip, design), res in pool.map(job, [(t, d) for t in trips for d in designs]):
            rows[trip["id"]][design] = res
            v = res["verdict"]
            print(f"  {trip['id']:<15} {trip['days']} {trip['level']:<6} {design:<14} "
                  f"{'PASS' if v['final_pass'] else 'fail':<5} common {str(v['commonsense_pass']):<5} "
                  f"hard {str(v['hard_pass']):<5} cost {str(round(v['cost'] or 0)):>6}/{trip['budget']:<6} "
                  f"requests {res['requests']:>2} ${res['cost_total']:.4f}", flush=True)
    rows = [rows[t["id"]] for t in trips]
    spent = Ledger.at().spent("claude", ch.CHAPTER) - before
    out = config.RUNS / "results" / ("ch09_pilot.json" if a.pilot else "ch09.json")
    out.write_text(json.dumps({"rows": rows, "spent_usd": spent, "wall_s": round(time.time() - t0, 1)}, indent=1,
                              default=str), encoding="utf-8", newline="\n")
    for d in designs:
        xs = [r[d] for r in rows if d in r]
        print(f"  {d:<14} final pass {sum(x['verdict']['final_pass'] for x in xs)}/{len(xs)}  commonsense "
              f"{sum(x['verdict']['commonsense_pass'] for x in xs)}  hard {sum(x['verdict']['hard_pass'] for x in xs)}"
              f"  cost ${sum(x['cost_total'] for x in xs):.4f}")
    print(f"  spent this run ${spent:.4f}")


if __name__ == "__main__":
    main()
