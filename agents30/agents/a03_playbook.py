"""Chapter 3: parallel sectioning over a playbook, for long contracts reviewed against many rules.

A legal team reviews every incoming contract against its playbook: is there a non-compete, a cap on liability, a
change-of-control clause, and so on. One pass over a long contract with the whole playbook spreads the model's
attention across all the rules at once. Sectioning splits the work in code: one worker per rule, each reading the same
contract (sent once and then read from the prompt cache) with only its own rule, each quote checked against the text,
and the answers merged into one review.

The sample is CUAD (Hendrycks and others, 2021, CC BY 4.0), 510 commercial contracts in which lawyers marked the clauses
of 41 categories. The playbook's rules are CUAD's own category definitions, so the gold for each rule is CUAD's own
yes or no for that contract.
"""

from __future__ import annotations

import ast
import csv
import io
import random

import httpx

from .. import config, fetch

CHAPTER = "ch03"
DATASET = "umarbutler/better-cuad"
LICENSE = "CC BY 4.0"
DESCRIPTIONS = "https://raw.githubusercontent.com/TheAtticusProject/cuad/main/category_descriptions.csv"
MIN_CHARS, MAX_CHARS = 60_000, 200_000
N_CONTRACTS, MAX_RULES, MIN_EACH_WAY = 25, 20, 3


def fetch_meta() -> list[dict]:
    """Every contract's index, file name, length and yes/no answers, read in pages of 20 (texts not kept)."""
    meta, off = [], 0
    total = fetch.hf_size(DATASET, "default", "train")
    while off < total:
        for j, r in enumerate(fetch.hf_rows(DATASET, "default", "train", off, 20)):
            meta.append({"idx": off + j, "filename": r["Filename"], "chars": len(r["Text"]),
                         "answers": {k[: -len("-Answer")]: r[k] for k in r if k.endswith("-Answer")}})
        off += 20
    return meta


def descriptions() -> list[dict]:
    """CUAD's category definitions, in CUAD's order, with their answer format."""
    text = httpx.get(DESCRIPTIONS, headers=fetch.UA, timeout=60, follow_redirects=True).raise_for_status().text
    out = []
    for row in csv.reader(io.StringIO(text.lstrip("﻿"))):
        if not row or not row[0].startswith("Category:"):
            continue
        out.append({"category": row[0].split(":", 1)[1].strip(), "description": row[1].split(":", 1)[1].strip(),
                    "format": row[2].split(":", 1)[1].strip()})
    return out


def spans(value: str) -> list[str]:
    """CUAD's marked clauses for one category, stored as the text of a list."""
    try:
        v = ast.literal_eval(value)
        return [s for s in v if isinstance(s, str) and s.strip()]
    except (ValueError, SyntaxError):
        return []


def build_data() -> dict:
    """Draw the contracts, write the playbook, and save both with the marked clauses (once)."""
    d = fetch.chapter_dir(CHAPTER)
    if (d / "contracts.json").exists():
        return {"contracts": fetch.load_json(CHAPTER, "contracts.json"), "playbook": fetch.load_json(CHAPTER, "playbook.json")}
    meta = fetch_meta()
    band = sorted((m for m in meta if MIN_CHARS <= m["chars"] <= MAX_CHARS), key=lambda m: m["idx"])
    drawn = sorted(random.Random(config.SEED).sample(band, N_CONTRACTS), key=lambda m: m["idx"])
    desc = [x for x in descriptions() if x["format"].lower() == "yes/no"]
    order = {x["category"]: i for i, x in enumerate(desc)}
    # the definitions file and the dataset's columns spell some names differently ("Cap on Liability" against
    # "Cap On Liability"), so names are matched without regard to case
    counts = {x["category"]: sum({k.lower(): v for k, v in m["answers"].items()}.get(x["category"].lower()) == "Yes"
                                 for m in drawn) for x in desc}
    eligible = [c for c, yes in counts.items() if yes >= MIN_EACH_WAY and N_CONTRACTS - yes >= MIN_EACH_WAY]
    chosen = sorted(eligible, key=lambda c: (-min(counts[c], N_CONTRACTS - counts[c]), order[c]))[:MAX_RULES]
    chosen = sorted(chosen, key=lambda c: order[c])
    playbook = [{"rule": i + 1, "category": c, "description": next(x["description"] for x in desc if x["category"] == c),
                 "yes_in_sample": counts[c]} for i, c in enumerate(chosen)]
    contracts = []
    for m in drawn:
        r = fetch.hf_rows(DATASET, "default", "train", m["idx"], 1)[0]
        col = {k.lower(): k for k in r}
        contracts.append({"idx": m["idx"], "filename": r["Filename"], "text": r["Text"],
                          "gold": {p["category"]: r[col[p["category"].lower() + "-answer"]] == "Yes" for p in playbook},
                          "spans": {p["category"]: spans(r[col[p["category"].lower()]]) for p in playbook}})
    fetch.save_json(CHAPTER, "contracts.json", contracts, source=f"https://huggingface.co/datasets/{DATASET}",
                    license=LICENSE, note=f"{N_CONTRACTS} contracts of {MIN_CHARS:,} to {MAX_CHARS:,} characters, seed 0")
    fetch.save_json(CHAPTER, "playbook.json", playbook, source=DESCRIPTIONS, license=LICENSE,
                    note="CUAD's own definitions of the chosen yes/no categories")
    fetch.save_json(CHAPTER, "selection.json", {"contracts_in_band": len(band), "contracts_total": len(meta),
                                                "yes_counts": counts, "eligible": eligible},
                    source="computed from the rows above", license=LICENSE, note="how the playbook was chosen")
    return {"contracts": contracts, "playbook": playbook}


# ------------------------------------------------------------------------------------------ the two designs

ANSWER_GUIDE = ("Quote the shortest passage that shows the clause, copied exactly from the contract as one continuous "
                "passage, with no ellipsis. When the contract has no such clause, answer no and leave the quote empty.")
ONE_PASS = ("You review a commercial contract against a playbook of rules. For every rule, decide whether the contract "
            "contains the clause the rule describes. " + ANSWER_GUIDE)
WORKER = ("You review a commercial contract for one rule of a playbook. Decide whether the contract contains the clause "
          "the rule describes. " + ANSWER_GUIDE)
ONE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["answers"], "properties": {"answers": {
    "type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["rule", "present", "quote"],
                               "properties": {"rule": {"type": "integer"}, "present": {"type": "boolean"},
                                              "quote": {"type": "string"}}}}}}
WORKER_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["present", "quote"],
                 "properties": {"present": {"type": "boolean"}, "quote": {"type": "string"}}}


def rule_text(p: dict) -> str:
    return f"Rule {p['rule']}, {p['category']}: {p['description']}"


def _params(system, user, schema, max_tokens) -> dict:
    return {"model": config.HAIKU, "max_tokens": max_tokens, "system": system,
            "messages": [{"role": "user", "content": user}], "thinking": {"type": "disabled"},
            "output_config": {"effort": "medium", "format": {"type": "json_schema", "schema": schema}}}


def one_pass(client, contract: dict, playbook: list[dict], run: str) -> dict:
    """The naive way: one call reads the contract with the whole playbook and answers every rule."""
    system = ONE_PASS + "\n\nPlaybook:\n" + "\n".join(rule_text(p) for p in playbook)
    r = client.create(_params(system, "Contract:\n" + contract["text"], ONE_SCHEMA, 6000), role="one-pass", run=run)
    got = {a["rule"]: a for a in (r.json()["answers"] if r.ok else [])}
    answers = {p["category"]: {"present": bool(got.get(p["rule"], {}).get("present")),
                               "quote": got.get(p["rule"], {}).get("quote", ""), "answered": p["rule"] in got}
               for p in playbook}
    return {"answers": answers, "calls": 1, "cost": r.list_cost, "usage": [r.usage], "ok": r.ok}


def worker(client, contract: dict, p: dict, run: str):
    """One rule over the whole contract. The contract sits in the system prompt, marked for the cache, so every
    worker on the same contract sends the same prefix and reads it from the cache."""
    system = [{"type": "text", "text": WORKER + "\n\nContract:\n" + contract["text"], "cache_control": {"type": "ephemeral"}}]
    return client.create(_params(system, rule_text(p), WORKER_SCHEMA, 1500), role="worker", run=run)


def fan_out(client, contract: dict, playbook: list[dict], run: str, threads: int = 8) -> dict:
    """The first worker runs alone, so the cache entry exists before the others ask for it; the rest run in
    parallel, then quotes are checked and the answers merged."""
    from concurrent.futures import ThreadPoolExecutor

    first = worker(client, contract, playbook[0], run)
    with ThreadPoolExecutor(max_workers=threads) as pool:
        rest = list(pool.map(lambda p: worker(client, contract, p, run), playbook[1:]))
    answers = {}
    for p, r in zip(playbook, [first] + rest):
        a = r.json() if r.ok else {"present": False, "quote": ""}
        answers[p["category"]] = {"present": bool(a["present"]), "quote": a["quote"], "answered": r.ok}
    return {"answers": answers, "calls": len(playbook), "cost": sum(r.list_cost for r in [first] + rest),
            "usage": [r.usage for r in [first] + rest], "ok": all(r.ok for r in [first] + rest)}


def fold(s: str) -> str:
    """Whitespace collapsed and curly quotes straightened, for comparing a quote with the contract."""
    s = s.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    return " ".join(s.split())


def verify_quotes(contract: dict, answers: dict) -> dict:
    """Each 'present' answer's quote must be in the contract; an answer whose quote is not is marked unverified."""
    text = fold(contract["text"])
    return {k: {**a, "verified": bool(a["present"] and a["quote"].strip() and fold(a["quote"]) in text)}
            for k, a in answers.items()}


def overlaps(quote: str, gold_spans: list[str], min_chars: int = 40) -> bool:
    """A quote matches the gold when it shares at least 40 consecutive characters with a marked clause (or the
    whole of a shorter one)."""
    from difflib import SequenceMatcher

    q = fold(quote).lower()
    for s in gold_spans:
        g = fold(s).lower()
        if not q or not g:
            continue
        m = SequenceMatcher(None, q, g, autojunk=False).find_longest_match(0, len(q), 0, len(g))
        if m.size >= min(min_chars, len(g), len(q)):
            return True
    return False


def score_contract(contract: dict, answers: dict) -> dict:
    out = {}
    for cat, a in answers.items():
        gold = contract["gold"][cat]
        out[cat] = {"gold": gold, "present": a["present"], "verified": a.get("verified", False),
                    "quote_matches_gold": bool(a["present"] and gold and overlaps(a["quote"], contract["spans"][cat]))}
    return out


def run_contract(client, contract: dict, playbook: list[dict], run: str) -> dict:
    import time

    t0 = time.perf_counter()
    naive = one_pass(client, contract, playbook, run)
    t1 = time.perf_counter()
    agent = fan_out(client, contract, playbook, run)
    t2 = time.perf_counter()
    nv, ag = verify_quotes(contract, naive["answers"]), verify_quotes(contract, agent["answers"])
    return {"idx": contract["idx"], "chars": len(contract["text"]),
            "naive": {"rules": score_contract(contract, nv), "answered": sum(a["answered"] for a in nv.values()),
                      "calls": naive["calls"], "cost": naive["cost"], "seconds": round(t1 - t0, 2), "usage": naive["usage"]},
            "agent": {"rules": score_contract(contract, ag), "answered": sum(a["answered"] for a in ag.values()),
                      "calls": agent["calls"], "cost": agent["cost"], "seconds": round(t2 - t1, 2), "usage": agent["usage"]}}


def score(rows: list[dict]) -> dict:
    """Decisions against CUAD's gold (precision, recall and F1 of 'the clause is there'), and the quotes."""
    out = {}
    for arm in ("naive", "agent"):
        tp = fp = fn = tn = verified = matched = 0
        for r in rows:
            for x in r[arm]["rules"].values():
                tp += x["present"] and x["gold"]
                fp += x["present"] and not x["gold"]
                fn += (not x["present"]) and x["gold"]
                tn += (not x["present"]) and not x["gold"]
                verified += x["present"] and x["verified"]
                matched += x["quote_matches_gold"]
        prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
        out[arm] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": round(prec, 3), "recall": round(rec, 3),
                    "f1": round(2 * prec * rec / max(1e-9, prec + rec), 3), "present_answers": tp + fp,
                    "quotes_in_contract": verified, "quotes_on_gold_clause": matched,
                    "cost": sum(r[arm]["cost"] for r in rows), "calls": sum(r[arm]["calls"] for r in rows),
                    "seconds": round(sum(r[arm]["seconds"] for r in rows), 1)}
    return out


def span_position(contract: dict, span: str) -> float | None:
    """Where a marked clause starts, as a share of the contract's length (0 is the top, 1 the end). CUAD stores a
    clause marked in pieces as one string joined by "<omitted>", so the search uses the first piece."""
    i = contract["text"].find(span.split("<omitted>")[0].strip()[:80])
    return None if i < 0 else i / len(contract["text"])


def free_check(contracts: list[dict], playbook: list[dict]) -> dict:
    """Plan v3, rule 7: every rule has at least 3 contracts that carry it and 3 that do not, and the marked clauses
    are spread through the text rather than bunched at the top."""
    per_rule = {p["category"]: {"yes": sum(c["gold"][p["category"]] for c in contracts),
                                "no": sum(not c["gold"][p["category"]] for c in contracts)} for p in playbook}
    pos = [span_position(c, s) for c in contracts for p in playbook for s in c["spans"][p["category"]]
           if c["gold"][p["category"]]]
    found = [x for x in pos if x is not None]
    return {"rules": len(playbook), "per_rule": per_rule,
            "every_rule_both_ways": all(v["yes"] >= MIN_EACH_WAY and v["no"] >= MIN_EACH_WAY for v in per_rule.values()),
            "marked_clauses": len(pos), "located": len(found),
            "in_second_half": sum(x >= 0.5 for x in found), "deciles": [sum(int(x * 10) == d for x in found) for d in range(10)]}


# ------------------------------------------------------------------------------------------ reading the results

def answers(client, contract: dict, playbook: list[dict], run: str) -> dict:
    """Both designs' answers for one contract, quotes included and checked (replayed from the cache when made)."""
    return {"naive": verify_quotes(contract, one_pass(client, contract, playbook, run)["answers"]),
            "agent": verify_quotes(contract, fan_out(client, contract, playbook, run)["answers"])}


def first_clause(contract: dict, category: str) -> float | None:
    """Where the first marked clause of a rule starts, as a share of the contract (None when none is found)."""
    pos = [x for x in (span_position(contract, s) for s in contract["spans"][category]) if x is not None]
    return min(pos) if pos else None


def quote_coverage(contract: dict, quote: str) -> float:
    """The share of a quote's characters that sit in its longest run found word for word in the contract."""
    from difflib import SequenceMatcher

    q, t = fold(quote), fold(contract["text"])
    if not q:
        return 0.0
    return SequenceMatcher(None, q, t, autojunk=False).find_longest_match(0, len(q), 0, len(t)).size / len(q)


def caught_only_by(contracts: list[dict], playbook: list[dict], got: dict, design: str) -> list[tuple[int, str]]:
    """Plan rule 8: (contract, rule) pairs in sample order where the clause is there, the other design said no,
    and this design said yes with a quote that is in the contract and on a clause the lawyers marked."""
    other = "naive" if design == "agent" else "agent"
    out = []
    for c in contracts:
        for p in playbook:
            cat = p["category"]
            mine, theirs = got[c["idx"]][design][cat], got[c["idx"]][other][cat]
            if (c["gold"][cat] and not theirs["present"] and mine["present"] and mine["verified"]
                    and overlaps(mine["quote"], c["spans"][cat])):
                out.append((c["idx"], cat))
    return out


def cache_use(rows: list[dict]) -> dict:
    """Plan rule 9 for the workers: which calls wrote the contract to the cache and which read it, and the
    workers' bill against the bill for the same tokens sent without a cache."""
    from ..costs import claude_usd

    usages = [u for r in rows for u in r["agent"]["usage"]]

    def plain(u):   # the same request with every prompt token billed as a fresh input token
        return {"input_tokens": u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0)
                + u.get("cache_creation_input_tokens", 0), "output_tokens": u.get("output_tokens", 0)}

    return {"calls": len(usages), "wrote": sum(bool(u.get("cache_creation_input_tokens")) for u in usages),
            "read": sum(bool(u.get("cache_read_input_tokens")) for u in usages),
            "tokens_written": sum(u.get("cache_creation_input_tokens", 0) for u in usages),
            "tokens_read": sum(u.get("cache_read_input_tokens", 0) for u in usages),
            "cost": sum(r["agent"]["cost"] for r in rows),
            "cost_without_cache": sum(claude_usd(config.HAIKU, plain(u)) for u in usages)}
