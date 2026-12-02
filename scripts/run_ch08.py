"""Chapter 8 run: every tool loaded, against tool search, on 30 BFCL questions at three catalog sizes.

  free      the free check only (tokens of the first request at each size, keyword-search recall)
  --pilot   the first 3 questions in sample order
The 8 local MCP servers start first; every scored call goes through them. Paid calls need AGENTS30_SPEND_OK=1, and
every answer is cached, so a rerun replays at $0.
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
from agents30.agents import a08_toolsearch as ch  # noqa: E402
from agents30.clients import ClaudeClient  # noqa: E402
from agents30.mcp_bridge import Servers  # noqa: E402
from agents30.store import Ledger  # noqa: E402

PLAN = [("all_tools", s) for s in ch.SIZES] + [("search", s) for s in ch.SIZES] + [("hosted", None)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", nargs="?", default="run", choices=["run", "free"])
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    data = ch.build_data()
    catalog, questions = data["catalog"], data["questions"][:3] if a.pilot else data["questions"]
    client = ClaudeClient(ch.CHAPTER)
    if a.step == "free":
        fc = ch.free_check(client, questions, catalog)
        print(json.dumps({k: v for k, v in fc.items() if k != "rows"}, indent=1))
        (config.RUNS / "results" / "ch08_free.json").write_text(json.dumps(fc, indent=1), encoding="utf-8",
                                                                  newline="\n")
        return
    run = "pilot" if a.pilot else "main"
    log = config.RUNS / "ch08" / f"mcp_calls_{run}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    before, t0 = Ledger.at().spent("claude", ch.CHAPTER), time.time()
    rows = {q["id"]: {"id": q["id"], "file": q["file"]} for q in questions}
    with Servers(ch.server_files(catalog), log) as servers:
        def job(spec):
            q, design, size = spec
            return spec, ch.run_design(client, q, size, design, catalog, servers, run)

        specs = [(q, d, s) for q in questions for d, s in PLAN]
        with ThreadPoolExecutor(a.workers) as pool:
            for (q, design, size), res in pool.map(job, specs):
                rows[q["id"]][f"{design}_{size or 'all'}"] = res
                print(f"  {q['id']:<22} {design:<9} {str(size or 'all'):>4} {'right' if res['right'] else 'WRONG':<6} "
                      f"{str(res['called'])[:30]:<30} {res['why'][:28]:<28} requests {res['requests']} "
                      f"tokens {res['input_tokens']:>7,} ${res['cost']:.4f}", flush=True)
    rows = [rows[q["id"]] for q in questions]
    spent = Ledger.at().spent("claude", ch.CHAPTER) - before
    out = config.RUNS / "results" / ("ch08_pilot.json" if a.pilot else "ch08.json")
    out.write_text(json.dumps({"rows": rows, "spent_usd": spent, "wall_s": round(time.time() - t0, 1)}, indent=1,
                              default=str), encoding="utf-8", newline="\n")
    for design, size in PLAN:
        key = f"{design}_{size or 'all'}"
        rs = [r[key] for r in rows]
        print(f"  {key:<16} right {sum(x['right'] for x in rs):>2}/{len(rs)}  tokens {sum(x['input_tokens'] for x in rs):>9,}"
              f"  cost ${sum(x['cost'] for x in rs):.4f}")
    print(f"  spent this run ${spent:.4f}")


if __name__ == "__main__":
    main()
