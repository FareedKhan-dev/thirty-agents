"""Chapter 13 run: one reviewer against finders with a refuter, on 15 buggy and 15 clean HumanEvalPack functions.

  free      the free check: HumanEval+'s inputs run on every original and buggy solution in Anthropic's code
            execution container (never on this machine), then the sample
  --pilot   the first 3 pull requests in sample order
Paid calls need AGENTS30_SPEND_OK=1, and every answer is cached, so a rerun replays at $0.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents30 import config  # noqa: E402
from agents30.agents import a13_review as ch  # noqa: E402
from agents30.clients import ClaudeClient  # noqa: E402
from agents30.store import Ledger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", nargs="?", default="run", choices=["run", "free"])
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    client = ClaudeClient(ch.CHAPTER)
    if a.step == "free":
        rows = ch.free_check(client)
        tested = [r for r in rows if r["testable"]]
        print(f"  tasks {len(rows)}; with HumanEval+ inputs read as literals {len(tested)}")
        print(f"  original solutions that fail HumanEval+: {[r['n'] for r in tested if r['canonical'].get('failed') != 0]}")
        print(f"  buggy solutions that pass HumanEval+: {[r['n'] for r in tested if r['buggy'].get('failed') == 0]}")
        print(f"  eligible: {len(ch.eligible(rows))}")
        prs = ch.build_data(client)
        print(f"  sample: {collections.Counter(p['kind'] for p in prs)}; bug types "
              f"{dict(collections.Counter(p['bug_type'] for p in prs if p['bug_type']))}; every bug's lines known: "
              f"{all(p['bug_lines'] for p in prs if p['kind'] == 'buggy')}")
        return
    prs = ch.build_data(client)
    prs = prs[:3] if a.pilot else prs
    run = "pilot" if a.pilot else "main"
    before, t0 = Ledger.at().spent("claude", ch.CHAPTER), time.time()

    def job(pr):
        return pr, ch.review(client, pr, run)

    rows = []
    with ThreadPoolExecutor(a.workers) as pool:
        for pr, res in pool.map(job, prs):
            row = {"id": pr["id"], "kind": pr["kind"], "bug_lines": pr["bug_lines"], **res}
            for d in ch.DESIGNS:
                row[d]["score"] = ch.score(pr, res[d]["posted"])
            rows.append(row)
            print(f"  {pr['id']:<11} {pr['kind']:<6} bug {pr['bug_lines']} " + "  ".join(
                f"{d}: {res[d]['posted']}" for d in ch.DESIGNS) + f"  refuted {sum(not c['upheld'] for c in res['refuted']['checks'])}"
                f" of {len(res['refuted']['checks'])}", flush=True)
    spent = Ledger.at().spent("claude", ch.CHAPTER) - before
    out = config.RUNS / "results" / ("ch13_pilot.json" if a.pilot else "ch13.json")
    out.write_text(json.dumps({"rows": rows, "spent_usd": spent, "wall_s": round(time.time() - t0, 1)}, indent=1,
                              default=str), encoding="utf-8", newline="\n")
    buggy = [r for r in rows if r["kind"] == "buggy"]
    clean = [r for r in rows if r["kind"] == "clean"]
    for d in ch.DESIGNS:
        s = [r[d]["score"] for r in rows]
        posted = sum(x["comments"] for x in s)
        print(f"  {d:<13} bugs found {sum(r[d]['score']['found'] for r in buggy)}/{len(buggy)}  clean with no comment "
              f"{sum(r[d]['score']['comments'] == 0 for r in clean)}/{len(clean)}  comments {posted}  on a bug line "
              f"{sum(x['on_bug'] for x in s)}  cost ${sum(r[d]['usd'] for r in rows):.4f}")
    print(f"  spent this run ${spent:.4f}")


if __name__ == "__main__":
    main()
