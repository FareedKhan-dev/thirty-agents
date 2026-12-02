"""Chapter 15 run: a codemod, one long session and the harness migrate bottle's 25 unittest files to pytest.

  free                 the free check: the original suite in Anthropic's code execution container (counts, the lines
                       of bottle.py it runs, 40 mutants and what each file kills) and every file's size in tokens
  codemod              unittest2pytest over every file, in the container
  harness [--pilot]    the harness; the main run is forced to crash after 12 files, then restarted
  long [--pilot]       one long session over every file, with server-side compaction
  score                every arm's final suite, scored apart from the gates
Paid calls need AGENTS30_SPEND_OK=1, and every answer is cached, so a rerun replays at $0.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents30 import config  # noqa: E402
from agents30.agents import a15_migrate as ch  # noqa: E402
from agents30.clients import ClaudeClient  # noqa: E402
from agents30.store import Ledger  # noqa: E402

OUT = config.RUNS / "ch15"


def save(name: str, obj) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (config.RUNS / "results" / name).write_text(json.dumps(obj, indent=1), encoding="utf-8", newline="\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["free", "codemod", "harness", "long", "score"])
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    client = ClaudeClient(ch.CHAPTER)
    fs = ch.files()
    paths = ch.test_files(fs)
    before, t0 = Ledger.at().spent("claude", ch.CHAPTER), time.time()
    free = ch.free_check(client)
    original = free["counts"]
    if a.step == "free":
        for p in paths:
            o, f = original[p], free["original"]["files"][p]
            print(f"  {p:<28} collected {o['collected']:>3} passed {o['passed']:>3} skipped {o['skipped']:>2} failed "
                  f"{o['failed'] + o['errors']:>2}  checks {f['checks']:>3}  kills {len(f['kills']):>2}  tokens "
                  f"{free['tokens'][p]:>6,}")
        print(f"  lines of bottle.py the suite runs: {free['covered_lines']}; mutants {len(free['mutants'])}; killed "
              f"by the suite {len(set().union(*[set(f['kills']) for f in free['original']['files'].values()]))}")
        print(f"  tokens of the 25 test files: {sum(free['tokens'].values()):,}")
    elif a.step == "codemod":
        cm = ch.run_codemod(client, fs, "main")
        print(f"  install exit {cm['install'].get('code')}, codemod exit {cm['codemod'].get('code')}; files "
              f"{len(cm['texts'])}, changed {sum(cm['texts'][p] != fs[p] for p in cm['texts'])}")
        save("ch15_codemod.json", cm)
    elif a.step == "harness":
        ch.prepare(client, fs)
        folder = OUT / ("pilot_harness" if a.pilot else "harness")
        if a.pilot:
            backlog = ch.run_harness(client, fs, folder, original, "pilot", only=paths[:3])
        else:
            try:
                ch.run_harness(client, fs, folder, original, "main", crash_after=12)
            except ch.Crash as e:
                print(f"  crash: {e}; restarting", flush=True)
            backlog = ch.run_harness(client, fs, folder, original, "main")
        for item in backlog:
            r = item.get("result") or {}
            print(f"  {item['path']:<28} {item['status']:<6} rounds {r.get('rounds', '-')} requests "
                  f"{r.get('requests', '-')} ${r.get('usd', 0):.4f} {('; '.join(r.get('problems') or []))[:120]}")
    elif a.step == "long":
        ch.prepare(client, fs)
        res = ch.run_long(client, fs, original, "pilot" if a.pilot else "main", paths[:3] if a.pilot else None)
        print(f"  finished {res['finished']}; requests {res['requests']}; "
              f"compactions {sum(r['compacted'] for r in res['per_request'])}; ${res['usd']:.4f}; "
              f"largest prompt {max(r['tokens'] for r in res['per_request']):,} tokens")
        save("ch15_long_pilot.json" if a.pilot else "ch15_long.json", res)
    elif a.step == "score":
        ch.prepare(client, fs)
        arms = {"codemod": json.loads((config.RUNS / "results" / "ch15_codemod.json").read_text())["texts"],
                "long": json.loads((config.RUNS / "results" / "ch15_long.json").read_text())["texts"],
                "harness": {p: ((OUT / "harness" / p).read_text(encoding="utf-8") if (OUT / "harness" / p).exists()
                                else fs[p]) for p in paths}}
        scores = {arm: ch.score_suite(client, fs, texts, free["mutants"], "score") for arm, texts in arms.items()}
        save("ch15.json", {"scores": scores, "spent_usd": Ledger.at().spent("claude", ch.CHAPTER) - before})
        base = free["original"]["files"]
        for arm, s in scores.items():
            f = s["files"]
            print(f"  {arm:<8} unittest left in {sum(bool(f[p]['unittest']) for p in paths)} files; collected "
                  f"{sum(f[p]['collected'] for p in paths)} passed {sum(f[p]['passed'] for p in paths)} failed "
                  f"{sum(f[p]['failed'] + f[p]['errors'] for p in paths)}; kills lost "
                  f"{sum(len(set(base[p]['kills']) - set(f[p]['kills'])) for p in paths)}")
    print(f"  spent ${Ledger.at().spent('claude', ch.CHAPTER) - before:.4f} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
