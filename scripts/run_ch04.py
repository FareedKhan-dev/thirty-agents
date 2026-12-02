"""Chapter 4 run: three judges from two model families, each in both orders, on the 30 sampled pairs.

  --pilot   the first 3 pairs in sample order
Haiku and Qwen answer directly; Sonnet answers through the Batch API at half price (a batch can take minutes).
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
from agents30.agents import a04_jury as ch  # noqa: E402
from agents30.clients import ClaudeClient, QwenClient  # noqa: E402
from agents30.store import Ledger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    data = ch.build_data()
    pairs = data["pairs"][:3] if a.pilot else data["pairs"]
    run = "pilot" if a.pilot else "main"
    claude, qwen = ClaudeClient(ch.CHAPTER, max_inflight=8), QwenClient(ch.CHAPTER)
    before = (Ledger.at().spent("claude", ch.CHAPTER), Ledger.at().spent("qwen", ch.CHAPTER))
    t0 = time.time()
    jobs = [(r, o) for r in pairs for o in (1, 2)]
    verdicts = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for (r, o), v in zip(jobs, pool.map(lambda j: ch.judge_haiku(claude, j[0], j[1], run), jobs)):
            verdicts[(r["idx"], "haiku", o)] = v
        for (r, o), v in zip(jobs, pool.map(lambda j: ch.judge_qwen(qwen, j[0], j[1], run), jobs)):
            verdicts[(r["idx"], "qwen", o)] = v
    for (idx, o), v in ch.judge_sonnet_batch(claude, pairs, run).items():
        verdicts[(idx, "sonnet", o)] = v
    sc = ch.score(pairs, verdicts)
    out = config.RUNS / "results" / ("ch04_pilot.json" if a.pilot else "ch04.json")
    out.write_text(json.dumps({"verdicts": [{"idx": i, "judge": j, "order": o, "verdict": v}
                                            for (i, j, o), v in sorted(verdicts.items(), key=lambda kv: str(kv[0]))],
                               "score": sc, "spent_usd": Ledger.at().spent("claude", ch.CHAPTER) - before[0],
                               "spent_credits": Ledger.at().spent("qwen", ch.CHAPTER) - before[1],
                               "wall_s": round(time.time() - t0, 1)}, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(sc, indent=1))
    print(f"  spent this run ${Ledger.at().spent('claude', ch.CHAPTER) - before[0]:.4f} and "
          f"{Ledger.at().spent('qwen', ch.CHAPTER) - before[1]:.1f} credits")


if __name__ == "__main__":
    main()
