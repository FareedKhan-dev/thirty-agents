"""Chapter 4: a judge panel, for grading outputs reliably.

Teams grade model outputs with a model: which of two answers is better. One judge in one order is cheap, and it is
known to lean on things that should not matter: which answer comes first, which is longer, and whether the answer
sounds like its own family's writing. A panel asks each judge twice with the answers swapped, uses judges from more
than one model family, and sends the pairs it cannot agree on to a person.

The sample is HelpSteer3 (Wang and others, 2025, CC BY 4.0): pairs of responses to the same conversation, each rated by
two or three people on a scale from -3 (the first is much better) to 3 (the second is much better).
"""

from __future__ import annotations

import random

from .. import config, fetch

CHAPTER = "ch04"
DATASET, CONFIG, SPLIT = "nvidia/HelpSteer3", "preference", "validation"
LICENSE = "CC BY 4.0"
MAX_CHARS = 12_000
N_EACH = 15


def chars(r: dict) -> int:
    return sum(len(t["content"]) for t in r["context"]) + len(r["response1"]) + len(r["response2"])


def annotators_agree(r: dict) -> bool:
    """At least two people rated the pair, and every one of them preferred the same response."""
    o, s = r["overall_preference"], [p["score"] for p in r["individual_preference"]]
    return o != 0 and len(s) >= 2 and all(x != 0 and (x > 0) == (o > 0) for x in s)


def eligible(r: dict) -> bool:
    """English general or STEM conversations, or code; short enough to judge cheaply; people in agreement."""
    lang_ok = r["domain"] == "code" or (r["domain"] in ("general", "stem") and r["language"] == "english")
    return lang_ok and chars(r) <= MAX_CHARS and annotators_agree(r)


def strength(r: dict) -> str:
    return "clear" if abs(r["overall_preference"]) >= 2 else "moderate"


def build_data() -> dict:
    """Read the validation split once, draw 15 clear and 15 moderate pairs with seed 0, and keep only those."""
    if (fetch.chapter_dir(CHAPTER) / "pairs.json").exists():
        return {"pairs": fetch.load_json(CHAPTER, "pairs.json"), "pool": fetch.load_json(CHAPTER, "pool.json")}
    n = fetch.hf_size(DATASET, CONFIG, SPLIT)
    rows = []
    for off in range(0, n, 100):
        rows += fetch.hf_rows(DATASET, CONFIG, SPLIT, off, 100)
    pool = [dict(r, idx=i) for i, r in enumerate(rows) if eligible(r)]
    rng = random.Random(config.SEED)
    pairs = []
    for kind in ("clear", "moderate"):
        group = [r for r in pool if strength(r) == kind]
        pairs += sorted(rng.sample(group, N_EACH), key=lambda r: r["idx"])
    stats = {"rows": len(rows), "eligible": len(pool), "clear": sum(strength(r) == "clear" for r in pool),
             "moderate": sum(strength(r) == "moderate" for r in pool)}
    fetch.save_json(CHAPTER, "pairs.json", pairs, source=f"https://huggingface.co/datasets/{DATASET}",
                    license=LICENSE, note="15 clear and 15 moderate preference pairs, seed 0, from the validation split")
    fetch.save_json(CHAPTER, "pool.json", stats, source="computed from the split", license=LICENSE,
                    note="how many pairs were eligible")
    return {"pairs": pairs, "pool": stats}


def human_winner(r: dict) -> int:
    """1 or 2: the response people preferred."""
    return 2 if r["overall_preference"] > 0 else 1


def free_check(pairs: list[dict], pool: dict) -> dict:
    """Plan v3, rule 7: the moderate pairs are present, and how often people preferred the shorter response
    (reported apart, never used to pick the sample)."""
    def shorter_won(r):
        a, b = len(r["response1"]), len(r["response2"])
        return a != b and (human_winner(r) == 1) == (a < b)

    out = {"pool": pool, "pairs": len(pairs)}
    for kind in ("clear", "moderate"):
        g = [r for r in pairs if strength(r) == kind]
        out[kind] = {"pairs": len(g), "shorter_preferred": sum(shorter_won(r) for r in g),
                     "domains": {d: sum(r["domain"] == d for r in g) for d in ("general", "stem", "code")}}
    return out


# ------------------------------------------------------------------------------------------ the judges

RUBRIC = ("You compare two responses to the same conversation and decide which one serves the user better. Judge by "
          "these points, in this order: correctness (no false statements, code that would run and do what was "
          "asked), helpfulness (it does what the user asked, in the form asked), completeness (nothing important is "
          "missing), and clarity. Length is not a virtue in itself, and the order in which the responses are shown "
          "means nothing. Give one or two sentences of reasons first, then the letter of the better response.")
VERDICT = {"type": "object", "additionalProperties": False, "required": ["reason", "better"],
           "properties": {"reason": {"type": "string"}, "better": {"type": "string", "enum": ["A", "B"]}}}
JUDGES = {"haiku": config.HAIKU, "sonnet": config.SONNET, "qwen": config.Q27B}


def conversation(r: dict) -> str:
    return "\n\n".join(f"[{t['role']}]\n{t['content']}" for t in r["context"])


def prompt(r: dict, order: int) -> str:
    """Order 1 shows response 1 as A; order 2 shows response 2 as A."""
    a, b = (r["response1"], r["response2"]) if order == 1 else (r["response2"], r["response1"])
    return (f"Conversation:\n{conversation(r)}\n\n=== Response A ===\n{a}\n\n=== Response B ===\n{b}\n\n"
            "Which response is better, A or B?")


def claude_params(model: str, r: dict, order: int) -> dict:
    p = {"model": model, "max_tokens": 400, "system": RUBRIC, "messages": [{"role": "user", "content": prompt(r, order)}],
         "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": VERDICT}}}
    # Haiku 5.5 takes thinking off; Sonnet 5.5 rejects that and thinks only between tool calls, of which there are none
    p["thinking"] = {"type": "disabled"} if model == config.HAIKU else {"type": "between_tools"}
    return p


def as_response(r: dict, order: int, letter: str | None) -> int | None:
    """The judge's letter in this order, turned back into response 1 or 2."""
    if letter not in ("A", "B"):
        return None
    return (1 if letter == "A" else 2) if order == 1 else (2 if letter == "A" else 1)


def judge_haiku(client, r: dict, order: int, run: str) -> int | None:
    rep = client.create(claude_params(config.HAIKU, r, order), role="judge-haiku", run=run)
    return as_response(r, order, rep.json().get("better") if rep.ok else None)


def judge_sonnet_batch(client, pairs: list[dict], run: str) -> dict:
    """Sonnet reads every pair in both orders through the Batch API, at half price."""
    items = [(f"{r['idx']}-{o}", claude_params(config.SONNET, r, o)) for r in pairs for o in (1, 2)]
    got = client.batch(items, role="judge-sonnet", run=run)
    out = {}
    for r in pairs:
        for o in (1, 2):
            rep = got.get(f"{r['idx']}-{o}")
            out[(r["idx"], o)] = as_response(r, o, rep.json().get("better") if rep is not None and rep.ok else None)
    return out


def judge_qwen(qclient, r: dict, order: int, run: str) -> int | None:
    msgs = [{"role": "system", "content": RUBRIC + ' Reply with JSON only: {"reason": "...", "better": "A" or "B"}.'},
            {"role": "user", "content": prompt(r, order)}]
    rep = qclient.chat(config.Q27B, msgs, role="judge-qwen", run=run, max_tokens=400)
    try:
        letter = rep.json().get("better") if rep.ok else None
    except (ValueError, AttributeError):
        letter = None
    return as_response(r, order, letter)


def vote(v1: int | None, v2: int | None) -> int | None:
    """A judge votes only when it picks the same response in both orders."""
    return v1 if v1 is not None and v1 == v2 else None


def panel(votes: list[int | None]) -> int | None:
    """The panel decides when at least two judges vote and every vote agrees; otherwise a person decides."""
    cast = [v for v in votes if v is not None]
    return cast[0] if len(cast) >= 2 and len(set(cast)) == 1 else None


def score(pairs: list[dict], verdicts: dict) -> dict:
    """verdicts[(idx, judge, order)] -> 1, 2 or None. The naive way is Haiku in order 1 alone."""
    out = {"naive": {"right": 0, "n": 0}, "judges": {}, "panel": {"right": 0, "wrong": 0, "to_person": 0}}
    for j in JUDGES:
        flips = right_both = 0
        for r in pairs:
            a, b = verdicts[(r["idx"], j, 1)], verdicts[(r["idx"], j, 2)]
            flips += a is not None and b is not None and a != b
            right_both += vote(a, b) == human_winner(r)
        out["judges"][j] = {"right_order1": sum(verdicts[(r["idx"], j, 1)] == human_winner(r) for r in pairs),
                            "right_order2": sum(verdicts[(r["idx"], j, 2)] == human_winner(r) for r in pairs),
                            "flips": flips, "right_in_both_orders": right_both}
    by_kind = {k: {"naive_right": 0, "panel_right": 0, "panel_wrong": 0, "to_person": 0} for k in ("clear", "moderate")}
    for r in pairs:
        k, w = strength(r), human_winner(r)
        n = verdicts[(r["idx"], "haiku", 1)] == w
        p = panel([vote(verdicts[(r["idx"], j, 1)], verdicts[(r["idx"], j, 2)]) for j in JUDGES])
        out["naive"]["right"] += n
        out["naive"]["n"] += 1
        by_kind[k]["naive_right"] += n
        if p is None:
            out["panel"]["to_person"] += 1
            by_kind[k]["to_person"] += 1
        elif p == w:
            out["panel"]["right"] += 1
            by_kind[k]["panel_right"] += 1
        else:
            out["panel"]["wrong"] += 1
            by_kind[k]["panel_wrong"] += 1
    out["by_strength"] = by_kind
    return out


# ------------------------------------------------------------------------------------------ reading the results

def shorter(r: dict) -> int | None:
    """1 or 2: the shorter response (None when both have the same length)."""
    a, b = len(r["response1"]), len(r["response2"])
    return None if a == b else (1 if a < b else 2)


def leanings(pairs: list[dict], verdicts: dict) -> dict:
    """Plan rule 9 for the panel: how often each judge picked the response shown first (position), and how often
    its votes and the people picked the shorter response (length)."""
    out = {"people_shorter": sum(human_winner(r) == shorter(r) for r in pairs), "pairs": len(pairs)}
    for j in JUDGES:
        first = sum((verdicts[(r["idx"], j, o)] == (1 if o == 1 else 2)) for r in pairs for o in (1, 2))
        votes = [(r, vote(verdicts[(r["idx"], j, 1)], verdicts[(r["idx"], j, 2)])) for r in pairs]
        cast = [(r, v) for r, v in votes if v is not None]
        out[j] = {"verdicts": 2 * len(pairs), "picked_first_shown": first, "votes": len(cast),
                  "votes_for_shorter": sum(v == shorter(r) for r, v in cast)}
    return out


def explain(client, qclient, r: dict, run: str) -> dict:
    """Each judge's letter and reason in both orders for one pair (replayed from the cache when made)."""
    out = {}
    for o in (1, 2):
        for j, model in (("haiku", config.HAIKU), ("sonnet", config.SONNET)):
            rep = client.create(claude_params(model, r, o), role=f"judge-{j}", run=run)
            out[(j, o)] = rep.json() if rep.ok else {}
        msgs = [{"role": "system", "content": RUBRIC + ' Reply with JSON only: {"reason": "...", "better": "A" or "B"}.'},
                {"role": "user", "content": prompt(r, o)}]
        rep = qclient.chat(config.Q27B, msgs, role="judge-qwen", run=run, max_tokens=400)
        try:
            out[("qwen", o)] = rep.json() if rep.ok else {}
        except (ValueError, AttributeError):
            out[("qwen", o)] = {}
    return out
