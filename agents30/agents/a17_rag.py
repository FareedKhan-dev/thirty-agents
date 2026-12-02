"""Chapter 17: agentic RAG with citations, for answers spread across several regulations.

A compliance question often needs rules from more than one document, and one search with the question's own words
finds the passages that share its words, not the second regulation that also applies. Agentic retrieval plans its
searches, checks whether what it found answers every part of the question, searches once more for what is missing,
and answers with citations, or says the documents do not answer it. Microsoft's agentic retrieval in Azure AI Search
runs this loop with one retry.

The sample is ObliQA (Gokhan and others, 2024; Apache-2.0): questions about the regulations of Abu Dhabi Global
Market's financial services authority, each with the passages that answer it, over the authority's 40 documents.
"""

from __future__ import annotations

import json
import random
import zipfile

from .. import config, fetch
from ..bm25 import BM25

CHAPTER = "ch17"
SOURCE = "https://github.com/RegNLP/ObliQADataset"
N_ITEMS = 10                    # the fast track (D33)
N_ABSTAIN = 2                   # of the 10, questions whose gold passages are taken out of the index
K = 5                           # passages per search
EFFORT = "medium"


# ------------------------------------------------------------------------------------------ the corpus and the sample

def passages() -> list[dict]:
    """Every passage of the 40 documents, keyed by document and passage number."""
    z = zipfile.ZipFile(fetch.chapter_dir(CHAPTER) / "StructuredRegulatoryDocuments.zip")
    out = []
    for name in sorted(z.namelist()):
        if name.endswith(".json") and not name.startswith("__MACOSX"):
            for p in json.loads(z.read(name)):
                out.append({"id": f"{p['DocumentID']}:{p['PassageID']}", "doc": p["DocumentID"], "text": p["Passage"]})
    return out


def sample() -> list[dict]:
    """The rule, fixed before any paid call: test questions whose gold passages come from two or more documents,
    drawn with seed 0. The first N_ITEMS - N_ABSTAIN are answered from the full index; for the last N_ABSTAIN, the
    gold passages are taken out of the index, so the right answer is to say the documents do not answer it."""
    rows = json.loads((fetch.chapter_dir(CHAPTER) / "ObliQA_test.json").read_text(encoding="utf-8"))
    multi = [r for r in rows if len({p["DocumentID"] for p in r["Passages"]}) >= 2]
    picked = random.Random(0).sample(multi, N_ITEMS)
    return [{"id": r["QuestionID"], "question": r["Question"],
             "gold": [f"{p['DocumentID']}:{p['PassageID']}" for p in r["Passages"]],
             "abstain": i >= N_ITEMS - N_ABSTAIN} for i, r in enumerate(picked)]


class Index:
    """BM25 over every passage, with an item's excluded passages left out of its results."""

    def __init__(self, corpus: list[dict]):
        self.corpus = corpus
        self.by_id = {p["id"]: p for p in corpus}
        self.bm25 = BM25([p["text"] for p in corpus])

    def search(self, query: str, k: int = K, exclude: frozenset = frozenset()) -> list[dict]:
        hits = [self.corpus[i] for i in self.bm25.top(query, k + len(exclude))]
        return [p for p in hits if p["id"] not in exclude][:k]


def shown(ps: list[dict]) -> str:
    return "\n\n".join(f"[{p['id']}] {p['text'].strip()}" for p in ps)


# ------------------------------------------------------------------------------------------ the answer step, shared

ANSWER = ("You answer questions about financial services regulation using only the passages given. Each passage starts "
          "with its id in square brackets. Cite the ids of the passages your answer rests on. If the passages do not "
          "answer the question, say so: set abstain to true and cite nothing.")
ANSWER_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["answer", "citations", "abstain"],
                 "properties": {"answer": {"type": "string"}, "citations": {"type": "array", "items": {"type": "string"}},
                                "abstain": {"type": "boolean"}}}


def answer(client, question: str, ps: list[dict], run: str, role: str) -> tuple[dict, object]:
    r = client.create({"model": config.HAIKU, "system": ANSWER, "max_tokens": 4000,
                       "messages": [{"role": "user", "content": f"Question: {question}\n\nPassages:\n\n{shown(ps)}"}],
                       "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": ANSWER_SCHEMA}}},
                      role=role, run=run)
    return r.json() or {"answer": "", "citations": [], "abstain": False}, r


# ------------------------------------------------------------------------------------------ the agent: plan, check, re-query

PLAN = ("You plan searches over a collection of financial services regulations. Split the question into the separate "
        "things it asks, and write one short keyword search for each, two to four searches in all.")
PLAN_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["searches"],
               "properties": {"searches": {"type": "array", "items": {"type": "string"}}}}
CHECK = ("You check whether passages found by a search answer every part of a question about financial services "
         "regulation. Say whether they are enough. If they are not, write one short keyword search for each part "
         "that is still missing.")
CHECK_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["enough", "missing"],
                "properties": {"enough": {"type": "boolean"}, "missing": {"type": "array", "items": {"type": "string"}}}}


def structured(client, system: str, user: str, schema: dict, run: str, role: str) -> tuple[dict, object]:
    r = client.create({"model": config.HAIKU, "system": system, "max_tokens": 4000,
                       "messages": [{"role": "user", "content": user}],
                       "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": schema}}},
                      role=role, run=run)
    return r.json() or {}, r


def merge(found: list[dict], more: list[dict]) -> list[dict]:
    seen = {p["id"] for p in found}
    return found + [p for p in more if p["id"] not in seen and not seen.add(p["id"])]


def agentic(client, index: Index, item: dict, run: str) -> dict:
    """Plan the searches, run them, check that the passages answer every part of the question, search once more
    for what is missing, then answer with citations or abstain."""
    exclude = frozenset(item["gold"]) if item["abstain"] else frozenset()
    plan, r1 = structured(client, PLAN, f"Question: {item['question']}", PLAN_SCHEMA, run, "plan")
    searches = (plan.get("searches") or [item["question"]])[:4]
    found: list[dict] = []
    for q in searches:
        found = merge(found, index.search(q, exclude=exclude))
    check, r2 = structured(client, CHECK, f"Question: {item['question']}\n\nPassages:\n\n{shown(found)}",
                           CHECK_SCHEMA, run, "check")
    again = [] if check.get("enough") else (check.get("missing") or [])[:3]
    for q in again:
        found = merge(found, index.search(q, exclude=exclude))
    ans, r3 = answer(client, item["question"], found, run, "answer")
    replies = [r1, r2, r3]
    return {"searches": searches, "enough": bool(check.get("enough")), "again": again,
            "read": [p["id"] for p in found], **ans, "requests": len(replies),
            "usd": sum(r.list_cost for r in replies), "seconds": sum(r.latency_s for r in replies)}


def single(client, index: Index, item: dict, n: int, run: str) -> dict:
    """The strongest simple baseline: one search with the question's own words, as many passages as the agent read
    for this question, and the same answer step."""
    exclude = frozenset(item["gold"]) if item["abstain"] else frozenset()
    found = index.search(item["question"], k=max(K, n), exclude=exclude)
    ans, r = answer(client, item["question"], found, run, "answer")
    return {"read": [p["id"] for p in found], **ans, "requests": 1, "usd": r.list_cost, "seconds": r.latency_s}


# ------------------------------------------------------------------------------------------ the score

JUDGE = ("You grade an answer to a question about financial services regulation against the passages that a lawyer "
         "marked as its answer. Say whether the answer states what those passages require: yes if it covers them "
         "and contradicts none, partly if it covers some, no if it covers none or contradicts them.")
JUDGE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["verdict", "reason"],
                "properties": {"verdict": {"type": "string", "enum": ["yes", "partly", "no"]},
                               "reason": {"type": "string"}}}


def score(client, index: Index, item: dict, out: dict, run: str = "score") -> dict:
    """Independent of both designs: the cited passages against the gold ones, and Sonnet 5.5, given the gold
    passages, judging the answer. An item whose gold passages were taken out is right only when the design
    abstains."""
    gold, cited = set(item["gold"]), set(out.get("citations") or [])
    res = {"gold_cited": len(gold & cited), "gold": len(gold), "cited": len(cited),
           "gold_read": len(gold & set(out["read"])), "abstained": bool(out.get("abstain"))}
    if item["abstain"]:
        res["right"] = res["abstained"]
        return res
    if res["abstained"]:
        res.update(verdict="no", reason="abstained", right=False)
        return res
    golds = "\n\n".join(f"[{g}] {index.by_id[g]['text'].strip()}" for g in item["gold"] if g in index.by_id)
    r = client.create({"model": config.SONNET, "system": JUDGE, "max_tokens": 2000,
                       "messages": [{"role": "user", "content": f"Question: {item['question']}\n\nMarked passages:\n\n"
                                                                f"{golds}\n\nAnswer to grade:\n{out.get('answer', '')}"}],
                       "thinking": {"type": "between_tools"},   # Sonnet 5.5 rejects "disabled"; no tools, no thinking
                       "output_config": {"effort": "medium", "format": {"type": "json_schema",
                                                                        "schema": JUDGE_SCHEMA}}},
                      role="judge", run=run)
    v = r.json() or {"verdict": "no", "reason": "no verdict"}
    res.update(verdict=v["verdict"], reason=v["reason"], right=v["verdict"] == "yes")
    return res


def run_designs(client, run: str = "main", first_only: bool = False) -> dict:
    """Both designs on the sample, scored, saved to runs/results/ch17.json (ch17_first.json for item 1 alone)."""
    index, items = Index(passages()), sample()
    items = items[:1] if first_only else items
    out = {}
    for item in items:
        a = agentic(client, index, item, f"{run}-agentic")
        s = single(client, index, item, len(a["read"]), f"{run}-single")
        out[item["id"]] = {"single": dict(s, score=score(client, index, item, s, f"{run}-score")),
                           "agentic": dict(a, score=score(client, index, item, a, f"{run}-score"))}
    res = {"items": out, "sample": [i["id"] for i in items]}
    (config.RUNS / "results" / ("ch17_first.json" if first_only else "ch17.json")).write_text(
        json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    return res
