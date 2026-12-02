"""Chapter 25: a cheap executor that consults a stronger advisor in the middle of its own work.

Clinical coders turn a case report into diagnosis codes, and the hard part is choosing between close codes in the
same family. The executor here is Claude Haiku 5.5 with a code search; when a choice is hard, it can call the advisor
tool, which hands the conversation so far to Claude Opus 4.8 and returns readable advice, and then it keeps working.
The baselines are the same executor with no advisor, and Opus 4.8 doing the whole job, the expert at the expert's
price.

The sample is CodiEsp (Miranda-Escalada and others, CLEF eHealth 2020; CC BY 4.0): Spanish clinical case reports
coded by people, with English machine translations. Codes come from the public NLM Clinical Tables ICD-10-CM search,
cached in the sample folder so every replay reads the same answers.
"""

from __future__ import annotations

import csv
import json
import random
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import httpx

from .. import config, fetch
from ..tools import Toolset, tool

CHAPTER = "ch25"
ZIP = "https://zenodo.org/api/records/3837305/files/codiesp.zip/content"
NLM = "https://clinicaltables.nlm.nih.gov/api/icd10cm/v3/search"
N_ITEMS = 10
N_OPUS = 3                                 # Opus 4.8 alone runs on the first 3 notes only (D42)
EFFORT = "medium"
MAX_REQUESTS = 20
BETA = "advisor-tool-2026-03-01"
ADVISOR = {"type": "advisor_20260301", "name": "advisor", "model": config.OPUS48, "max_uses": 1, "max_tokens": 1500,
           "caching": {"type": "ephemeral", "ttl": "5m"}}
_LOCK = threading.Lock()


# ------------------------------------------------------------------------------------------ the sample

def gold_codes() -> dict[str, list[str]]:
    out = defaultdict(list)
    with open(fetch.chapter_dir(CHAPTER) / "testD.tsv", encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) >= 2:
                out[row[0]].append(row[1].strip())
    return dict(out)


def sample() -> list[dict]:
    """10 of the 250 CodiEsp test notes, drawn with seed 0 from the sorted ids and kept in id order (D42)."""
    gold = gold_codes()
    pick = sorted(random.Random(0).sample(sorted(gold), N_ITEMS))
    want = {f"final_dataset_v4_to_publish/test/text_files_en/{i}.txt": f"notes_en/{i}.txt" for i in pick}
    fetch.get_zip_members(CHAPTER, ZIP, want, license="CC BY 4.0",
                          note="CodiEsp v1.4 test note, machine-translated English")
    d = fetch.chapter_dir(CHAPTER) / "notes_en"
    return [{"id": i, "text": (d / f"{i}.txt").read_text(encoding="utf-8").strip(), "gold": gold[i]} for i in pick]


# ------------------------------------------------------------------------------------------ the code search, cached

def _cache_path():
    return fetch.chapter_dir(CHAPTER) / "nlm_cache.json"


def nlm(terms: str, *, fields: str = "code,name", n: int = 12) -> dict:
    """One NLM Clinical Tables ICD-10-CM search. Every answer is kept in the sample folder, so a replay never goes
    to the network and always sees the answer the run saw."""
    key = f"{fields}|{n}|{terms.strip().lower()}"
    with _LOCK:
        path = _cache_path()
        cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if key in cache:
            return cache[key]
    if config.CACHE_ONLY:
        raise RuntimeError(f"no cached code search for {terms!r}; a replay must ask what the run asked")
    r = httpx.get(NLM, params={"sf": fields, "terms": terms.strip(), "maxList": n}, headers=fetch.UA, timeout=60)
    r.raise_for_status()
    total, _, _, rows = r.json()
    got = {"total": total, "items": [[c, name] for c, name in (rows or [])]}
    with _LOCK:
        cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        cache[key] = got
        path.write_text(json.dumps(cache, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
    return got


# ------------------------------------------------------------------------------------------ matching codes

def norm(code: str) -> str:
    return "".join(str(code).split()).upper()


def matches(pred: str, gold: str) -> bool:
    """Equal, or the gold code lacks ICD-10-CM's 7th character and the prediction adds it."""
    p, g = norm(pred), norm(gold)
    if p == g:
        return True
    return p.startswith(g) and len(p.replace(".", "")) == 7 and len(g.replace(".", "")) < 7


def score(pred: list[str], gold: list[str]) -> dict:
    """Matched codes (each gold code at most once) and matched three-character categories."""
    left, tp = list(dict.fromkeys(norm(p) for p in pred)), 0
    for g in gold:
        hit = next((p for p in left if matches(p, g)), None)
        if hit:
            left.remove(hit)
            tp += 1
    pc, gc = {norm(p)[:3] for p in pred}, {norm(g)[:3] for g in gold}
    return {"tp": tp, "pred": len(set(norm(p) for p in pred)), "gold": len(gold),
            "cat_tp": len(pc & gc), "cat_pred": len(pc), "cat_gold": len(gc)}


def prf(tp: int, n_pred: int, n_gold: int) -> tuple[float, float, float]:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


# ------------------------------------------------------------------------------------------ the coder

CODER = ("You are a clinical coder. Read the clinical case and assign every ICD-10-CM diagnosis code it supports: "
         "diagnoses, symptoms, findings and relevant history, each as specific as the text allows. Use search_codes and "
         "list_codes to find and check each code, and never submit a code you have not seen in a tool result. Finish "
         "with submit.")
ADVICE = (" You also have an advisor, a stronger model that reads this conversation and gives advice. Once you have "
          "your candidate codes, consult it once before you submit, and consult it earlier if a choice between close "
          "codes is hard. Each consultation costs more than your own work.")


def toolset(state: dict) -> Toolset:
    @tool
    def search_codes(terms: str) -> str:
        """Search ICD-10-CM by words or by a code; returns up to 12 codes with their names. Every word must appear in
        a code's name, so search with two or three key words.

        terms: two or three key words from the case, or a code
        """
        got = nlm(terms)
        rows = "\n".join(f"{c}  {name}" for c, name in got["items"])
        return f"{got['total']} codes match; the first {len(got['items'])}:\n{rows}" if rows else "no codes match"

    @tool
    def list_codes(prefix: str) -> str:
        """List the codes under a prefix, such as a category (K80) or a code (K80.2), up to 40, with their names.

        prefix: the start of a code
        """
        got = nlm(prefix, n=40)
        rows = [f"{c}  {name}" for c, name in got["items"] if norm(c).startswith(norm(prefix))]
        return "\n".join(rows) or "no codes under that prefix"

    @tool
    def submit(codes: list[str]) -> str:
        """Submit the final list of diagnosis codes for this case.

        codes: ICD-10-CM codes, each one you have seen in a tool result
        """
        state["codes"] = [c for c in codes if isinstance(c, str)]
        return "done"

    return Toolset([search_codes, list_codes, submit])


def advice_in(content: list) -> list[str]:
    """The advisor's readable advice in a response (Opus 4.8 returns plain text), one entry per consultation."""
    out = []
    for b in content or []:
        if b.get("type") == "advisor_tool_result":
            c = b.get("content") or {}
            out.append(c.get("text") or f"[{c.get('type')}: {c.get('error_code', '')}]")
    return out


def code_note(client, item: dict, design: str, run: str) -> dict:
    """One note coded by one design: 'alone' (Haiku 5.5), 'advisor' (Haiku 5.5 with an Opus 4.8 advisor) or
    'opus' (Opus 4.8)."""
    state = {"codes": None}
    tools = toolset(state)
    model = config.OPUS48 if design == "opus" else config.HAIKU
    defs = tools.claude() + ([ADVISOR] if design == "advisor" else [])
    system = CODER + (ADVICE if design == "advisor" else "")
    msgs, replies, calls, advice = [{"role": "user", "content": f"Clinical case:\n{item['text']}"}], [], [], []
    for _ in range(MAX_REQUESTS):
        params = {"model": model, "system": system, "messages": list(msgs), "max_tokens": 8000,
                  "output_config": {"effort": EFFORT}, "tools": defs, "cache_control": {"type": "ephemeral"}}
        if design == "advisor":
            params["betas"] = [BETA]
        r = client.create(params, role=design, run=run)
        replies.append(r)
        advice += advice_in(r.content)
        msgs.append({"role": "assistant", "content": r.content})
        if r.stop_reason == "pause_turn":          # a server tool paused the turn: send it back to resume
            continue
        if r.stop_reason != "tool_use":
            msgs.append({"role": "user", "content": "Use the tools, and finish with submit."})
            continue
        results = []
        for call in r.tool_calls:
            if call.get("caller") not in (None, "direct") or call["name"] == "advisor":
                continue
            text, is_error = tools.run(call["name"], call["arguments"])
            calls.append({"name": call["name"], "args": call["arguments"], "result": text[:300]})
            results.append({"type": "tool_result", "tool_use_id": call["id"], "content": text,
                            **({"is_error": True} if is_error else {})})
        msgs.append({"role": "user", "content": results or "Use the tools, and finish with submit."})
        if state["codes"] is not None:
            break
    codes = state["codes"] or []
    return {"codes": codes, "score": score(codes, item["gold"]), "consults": len(advice), "advice": advice,
            "calls": calls, "requests": len(replies), "usd": sum(r.list_cost for r in replies),
            "seconds": sum(r.latency_s for r in replies),
            "input_tokens": sum((r.usage or {}).get("input_tokens", 0) + (r.usage or {}).get(
                "cache_read_input_tokens", 0) + (r.usage or {}).get("cache_creation_input_tokens", 0)
                for r in replies),
            "output_tokens": sum((r.usage or {}).get("output_tokens", 0) for r in replies)}


# ------------------------------------------------------------------------------------------ the free check and the run

def free_check(items: list[dict]) -> list[dict]:
    """No model: which gold codes exist in US ICD-10-CM under the match rule, and how big each one's family is."""
    out = []
    for it in items:
        found, family = 0, []
        for g in it["gold"]:
            got = nlm(norm(g), fields="code", n=40)
            found += any(matches(c, g) for c, _ in got["items"])
            family.append(nlm(norm(g)[:3], fields="code", n=1)["total"])
        out.append({"id": it["id"], "words": len(it["text"].split()), "gold": len(it["gold"]), "in_icd10cm": found,
                    "family_median": sorted(family)[len(family) // 2] if family else 0})
    fetch.chapter_dir(CHAPTER).joinpath("free_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8",
                                                                     newline="\n")
    return out


def run_designs(client, run: str = "main", first_only: bool = False) -> dict:
    items = sample()[:1] if first_only else sample()

    def one(k_it):
        k, it = k_it
        res = {d: code_note(client, it, d, f"{run}-{d}") for d in ("alone", "advisor")}
        if k < N_OPUS:
            res["opus"] = code_note(client, it, "opus", f"{run}-opus")
        return res

    with ThreadPoolExecutor(max_workers=4) as pool:
        done = list(pool.map(one, enumerate(items)))
    res = {"items": {it["id"]: {"gold": it["gold"], **r} for it, r in zip(items, done)}}
    (config.RUNS / "results" / ("ch25_first.json" if first_only else "ch25.json")).write_text(
        json.dumps(res, indent=1, default=str), encoding="utf-8", newline="\n")
    return res
