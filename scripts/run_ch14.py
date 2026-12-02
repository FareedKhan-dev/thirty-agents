"""Chapter 14 run: generated tests shipped as written, after the hygiene checks, or after every filter.

  free      the free check: boltons' own tests run on each function and its mutants in Anthropic's code execution
            container (never on this machine), with the sample and its mutants
  --pilot   the first 3 functions in sample order
  --fast    the post-hoc arm (D31): the same writer at effort low with thinking disabled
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
from agents30.agents import a14_tests as ch  # noqa: E402
from agents30.clients import ClaudeClient  # noqa: E402
from agents30.store import Ledger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", nargs="?", default="run", choices=["run", "free"])
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    client = ClaudeClient(ch.CHAPTER)
    targets = ch.build_data()
    if a.step == "free":
        before = Ledger.at().spent("claude", ch.CHAPTER)
        rows = {r["id"]: r for r in ch.free_check(client)}
        for t in targets:
            r, s = rows[t["id"]], ch.human_score(rows[t["id"]])
            print(f"  {t['id']:<36} human tests {len(r['passing'])} passing, {len(r['not_passing'])} not; lines "
                  f"{s['lines']}/{s['every']}; held-out killed {s['killed']}/{s['held_out']}; filter killed "
                  f"{sum(bool(v) for m, v in r['killed'].items() if m in {x['id'] for x in r['mutants'] if x['set'] == 'filter'})}"
                  f"/{sum(x['set'] == 'filter' for x in r['mutants'])}; stopped {len(r['stopped'])}", flush=True)
        print(f"  with a nondeterminism source: {sum(bool(t['nondeterminism']) for t in targets)} of {len(targets)}")
        print(f"  spent ${Ledger.at().spent('claude', ch.CHAPTER) - before:.4f}")
        return
    fs = ch.files()
    ch.prepare(client, fs)
    targets = targets[:3] if a.pilot else targets
    run = "pilot" if a.pilot else "fast" if a.fast else "main"
    setting = {"effort": "low", "thinking": {"type": "disabled"}} if a.fast else {}
    before, t0 = Ledger.at().spent("claude", ch.CHAPTER), time.time()

    def one(t):
        return ch.run_function(client, t, fs, run, **setting)

    rows = []
    with ThreadPoolExecutor(a.workers) as pool:
        for res in pool.map(one, targets):
            rows.append(res)
            c = collections.Counter(v["verdict"] for v in res["tests"])
            print(f"  {res['id']:<36} " + ", ".join(f"{k} {c[k]}" for k in ch.VERDICTS if c[k]) +
                  f"  writer ${res['writer']['usd']:.4f}  container ${res['container']['usd']:.4f}", flush=True)
    spent = Ledger.at().spent("claude", ch.CHAPTER) - before
    out = config.RUNS / "results" / f"ch14{'' if run == 'main' else '_' + run}.json"
    out.write_text(json.dumps({"rows": rows, "spent_usd": spent, "wall_s": round(time.time() - t0, 1)}, indent=1),
                   encoding="utf-8", newline="\n")
    checks = {r["id"]: r for r in ch.free_check()}
    for d in ch.DESIGNS:
        s = [ch.score(r["tests"], checks[r["id"]]["mutants"], checks[r["id"]]["every"], d) for r in rows]
        print(f"  {d:<9} tests {sum(x['tests'] for x in s):>4}  bad (no run, fail, flaky, nothing) "
              f"{sum(x['does not run'] + x['fails'] + x['flaky'] + x['checks nothing'] for x in s):>3}  held-out "
              f"killed {sum(x['killed'] for x in s)}/{sum(x['held_out'] for x in s)}  lines "
              f"{sum(x['lines'] for x in s)}/{sum(x['every'] for x in s)}")
    h = [ch.human_score(checks[r["id"]]) for r in rows]
    print(f"  human     tests {sum(x['tests'] for x in h):>4}  held-out killed {sum(x['killed'] for x in h)}/"
          f"{sum(x['held_out'] for x in h)}  lines {sum(x['lines'] for x in h)}/{sum(x['every'] for x in h)}")
    print(f"  spent this run ${spent:.4f}")


if __name__ == "__main__":
    main()
