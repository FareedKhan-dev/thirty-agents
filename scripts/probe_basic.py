"""Stage 1 probe: do both keys work, what does Haiku 5.5 spend on thinking at each effort, and does our
bill match the usage the API reports? A few tenths of a cent of Claude and 0.2 Qwen credits.

Run with AGENTS30_SPEND_OK=1; everything is cached, so a rerun replays for free.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents30 import config, costs  # noqa: E402
from agents30.clients import ClaudeClient, QwenClient  # noqa: E402

QUESTION = ("A shop sells pens at 3 for 2 dollars. How many dollars do 12 pens cost? "
            "Answer with the number only.")


def main() -> None:
    claude = ClaudeClient("probes")
    rows = []
    for effort, thinking in (("low", {"type": "disabled"}), ("low", None), ("medium", None)):
        params = {"model": config.HAIKU, "max_tokens": 2000, "output_config": {"effort": effort},
                  "messages": [{"role": "user", "content": QUESTION}]}
        if thinking:
            params["thinking"] = thinking
        r = claude.create(params, role="probe-thinking", run="probe_basic")
        u = r.usage
        rows.append({"model": config.HAIKU, "effort": effort, "thinking": (thinking or {}).get("type", "adaptive"),
                     "answer": r.text.strip(), "input": u.get("input_tokens"), "output": u.get("output_tokens"),
                     "thinking_tokens": costs.thinking_tokens(u), "our_cost_usd": round(costs.claude_usd(config.HAIKU, u), 8),
                     "cached": r.cached, "usage_keys": sorted(u.keys())})
    count = claude.count_tokens({"model": config.HAIKU, "messages": [{"role": "user", "content": QUESTION}]})

    qwen = QwenClient("probes")
    q = qwen.chat(config.Q27B, [{"role": "user", "content": QUESTION}], role="probe-qwen", run="probe_basic",
                  max_tokens=50)
    out = {"claude": rows, "count_tokens": count,
           "qwen": {"model": config.short(config.Q27B), "answer": q.text.strip(), "ok": q.ok,
                    "credits": q.cost, "cached": q.cached, "error": q.error}}
    dest = config.RUNS / "probes" / "probe_basic.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")

    print(f"  {'effort':7s} {'thinking':9s} {'answer':7s} {'in':>5s} {'out':>5s} {'think':>6s} {'usd':>10s} cached")
    print("  " + "-" * 62)
    for r in rows:
        print(f"  {r['effort']:7s} {r['thinking']:9s} {r['answer'][:7]:7s} {r['input']:>5} {r['output']:>5} "
              f"{r['thinking_tokens']:>6} {r['our_cost_usd']:>10.7f} {r['cached']}")
    print(f"\n  count_tokens for the same question: {count}")
    print(f"  Qwen {config.short(config.Q27B)}: ok={q.ok} answer={q.text.strip()[:20]!r} credits={q.cost} "
          f"cached={q.cached} {q.error}")
    print(f"  usage keys seen: {rows[-1]['usage_keys']}")


if __name__ == "__main__":
    main()
