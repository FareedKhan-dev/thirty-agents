"""Chapter 6 run: one call with the whole catalog, and the grounded analyst with tools, on the 30 test questions.

  --pilot   the first 3 questions in sample order
Questions run one at a time. Paid calls need AGENTS30_SPEND_OK=1. Every answer is cached, so a rerun replays at $0.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents30 import config  # noqa: E402
from agents30.agents import a06_sql as ch  # noqa: E402
from agents30.clients import ClaudeClient  # noqa: E402
from agents30.store import Ledger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    data = ch.build_data()
    test = data["test"][:3] if a.pilot else data["test"]
    run = "pilot" if a.pilot else "main"
    inner, guarded = ch.internal(), ch.connect()
    tables = ch.catalog(inner)
    catalog_txt = ch.catalog_text(tables, data["notes"])
    tools = ch.make_tools(guarded, inner, tables, data["notes"], data["past"])
    client = ClaudeClient(ch.CHAPTER)
    before, t0 = Ledger.at().spent("claude", ch.CHAPTER), time.time()
    rows = []
    for q in test:
        t = time.time()
        row = ch.run_question(client, q, catalog_txt, tools, inner, run)
        row["seconds"] = round(time.time() - t, 1)
        rows.append(row)
        n, g = row["naive"], row["agent"]
        print(f"  q{q['question_id']:>4} {q['db_id']:<13} one call {'right' if n['right'] else 'WRONG':<6} "
              f"analyst {'right' if g['right'] else 'WRONG':<6} turns {g['turns']:>2} tools {len(g['tools']):>2} "
              f"${n['cost'] + g['cost']:.4f}", flush=True)
    sc = ch.score(rows)
    out = config.RUNS / "results" / ("ch06_pilot.json" if a.pilot else "ch06.json")
    out.write_text(json.dumps({"rows": rows, "score": sc, "spent_usd": Ledger.at().spent("claude", ch.CHAPTER) - before,
                               "wall_s": round(time.time() - t0, 1)}, indent=1, default=str), encoding="utf-8",
                   newline="\n")
    print(json.dumps(sc, indent=1))
    print(f"  spent this run ${Ledger.at().spent('claude', ch.CHAPTER) - before:.4f}")


if __name__ == "__main__":
    main()
