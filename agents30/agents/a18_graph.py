"""Chapter 18: knowledge-graph RAG, for questions whose middle entity is never named.

"Who is the mother of the director of film X?" names the film, not the director, and the paragraph that answers it is
about the director, so a search with the question's words finds the film's page and stops there. Graph RAG builds a
graph at index time, entities and their relations, each edge linked to the paragraph it came from, and at question
time an agent finds the named entity and walks the relations one hop at a time. LinkedIn built its customer-service
retrieval on a graph of past tickets, and Amazon Bedrock offers graph retrieval in its knowledge bases.

The sample is 2WikiMultiHopQA (Ho and others, 2020; Apache-2.0), compositional and inference questions, with the
paragraphs of many questions pooled into one collection.
"""

from __future__ import annotations

import json
import random
import re
import string
from collections import Counter

from .. import config, fetch
from ..bm25 import BM25
from ..tools import Toolset, tool

CHAPTER = "ch18"
DATASET = "framolfese/2WikiMultihopQA"           # a parquet mirror; the license is the original repository's
SOURCE = "https://github.com/Alab-NII/2wikimultihop"
N_ITEMS = 10
N_POOL = 40                                      # more questions whose paragraphs join the collection, unscored
BATCH = 10                                       # paragraphs per extraction request
MAX_REQUESTS = 12
EFFORT = "medium"


# ------------------------------------------------------------------------------------------ the sample

def rows() -> list[dict]:
    """The first 200 validation rows, read once through the Hugging Face rows service and saved."""
    path = fetch.chapter_dir(CHAPTER) / "validation_200.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    out = fetch.hf_rows(DATASET, "default", "validation", 0, 100) + fetch.hf_rows(DATASET, "default", "validation",
                                                                                   100, 100)
    fetch.save_json(CHAPTER, "validation_200.json", out, source=f"https://huggingface.co/datasets/{DATASET}",
                    license="Apache-2.0 (the original repository, Alab-NII/2wikimultihop)",
                    note="the first 200 rows of 2WikiMultiHopQA's validation split")
    return out


def context(row: dict) -> list[tuple[str, str]]:
    c = row["context"] if isinstance(row["context"], dict) else eval_literal(row["context"])
    return [(t, " ".join(s)) for t, s in zip(c["title"], c["sentences"])]


def eval_literal(text: str):
    import ast

    return ast.literal_eval(text)


def sample() -> tuple[list[dict], list[dict]]:
    """The rule, fixed before any paid call: compositional and inference questions among the first 200, drawn with
    seed 0; the first N_ITEMS are scored and the next N_POOL only add their paragraphs to the collection."""
    rs = [r for r in rows() if r["type"] in ("compositional", "inference")]
    picked = random.Random(0).sample(rs, N_ITEMS + N_POOL)
    return picked[:N_ITEMS], picked[N_ITEMS:]


def collection(questions: list[dict]) -> list[dict]:
    """Every paragraph of the given questions, once each, keyed by its title."""
    seen, out = set(), []
    for row in questions:
        for title, text in context(row):
            if title not in seen:
                seen.add(title)
                out.append({"id": title, "text": text})
    return out


# ------------------------------------------------------------------------------------------ the graph, built at index time

EXTRACT = ("You build a knowledge graph from encyclopedia paragraphs. For each paragraph, list the facts it states about "
           "people, works, places and organisations as (subject, relation, object) triples: relations such as "
           "director, mother, father, spouse, child, date of birth, place of birth, date of death, country, founded "
           "by. Use the full names the paragraph uses, the paragraph's title for its own subject, and give each "
           "triple the title of the paragraph it came from.")
EXTRACT_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["triples"],
                  "properties": {"triples": {"type": "array", "items": {
                      "type": "object", "additionalProperties": False,
                      "required": ["subject", "relation", "object", "paragraph"],
                      "properties": {"subject": {"type": "string"}, "relation": {"type": "string"},
                                     "object": {"type": "string"}, "paragraph": {"type": "string"}}}}}}


def norm(name: str) -> str:
    """A name as a key: lower case, without accents' punctuation, parenthetical notes or extra spaces."""
    name = re.sub(r"\s*\([^)]*\)", "", name.lower())
    return " ".join("".join(ch for ch in name if ch not in string.punctuation).split())


def extract(client, paras: list[dict], run: str = "index") -> list[dict]:
    """Triples from the collection, BATCH paragraphs per request, each kept only if its paragraph is in the batch."""
    triples = []
    for i in range(0, len(paras), BATCH):
        batch = paras[i:i + BATCH]
        body = "\n\n".join(f"[{p['id']}] {p['text']}" for p in batch)
        r = client.create({"model": config.HAIKU, "system": EXTRACT, "max_tokens": 16000,
                           "messages": [{"role": "user", "content": body}],
                           "output_config": {"effort": "low", "format": {"type": "json_schema",
                                                                         "schema": EXTRACT_SCHEMA}}},
                          role="extract", run=run)
        ids = {p["id"] for p in batch}
        triples += [t for t in (r.json() or {}).get("triples", []) if t["paragraph"] in ids]
    return triples


class Graph:
    """Entities and the relations between them, each edge linked to the paragraph that states it."""

    def __init__(self, triples: list[dict]):
        self.names, self.edges = {}, []
        for t in triples:
            s, o = norm(t["subject"]), norm(t["object"])
            if s and o:
                self.names.setdefault(s, t["subject"])
                self.names.setdefault(o, t["object"])
                self.edges.append((s, t["relation"].strip().lower(), o, t["paragraph"]))

    def find(self, name: str, k: int = 5) -> list[str]:
        """Entities matching a name: the exact key first, then the most shared words."""
        key, words = norm(name), set(norm(name).split())
        if key in self.names:
            return [self.names[key]]
        scored = sorted(((len(words & set(n.split())) / max(1, len(set(n.split()))), n) for n in self.names),
                        reverse=True)
        return [self.names[n] for s, n in scored[:k] if s > 0]

    def around(self, name: str) -> list[tuple[str, str, str, str]]:
        """Every edge touching an entity, as (subject, relation, object, paragraph)."""
        key = norm(name)
        return [(self.names[s], r, self.names[o], p) for s, r, o, p in self.edges if key in (s, o)]


# ------------------------------------------------------------------------------------------ the two designs

ANSWER = ("Answer the question from the paragraphs given, with a short answer: a name, a date or a place, as the "
          "paragraphs write it. If they do not contain the answer, give your best answer from them.")
ANSWER_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["answer"],
                 "properties": {"answer": {"type": "string"}}}
WALK = ("You answer questions by walking a knowledge graph built from encyclopedia paragraphs. Find the entity the "
        "question names, follow its relations one hop at a time to the entity the question is about, read the "
        "paragraph behind an edge when you need to check it, and finish with a short answer: a name, a date or a "
        "place, as the paragraphs write it.")


def single(client, index: BM25, paras: list[dict], row: dict, n: int, run: str) -> dict:
    """One search with the question's words, n paragraphs, and an answer from them."""
    found = [paras[i] for i in index.top(row["question"], n)]
    body = "\n\n".join(f"[{p['id']}] {p['text']}" for p in found)
    r = client.create({"model": config.HAIKU, "system": ANSWER, "max_tokens": 4000,
                       "messages": [{"role": "user", "content": f"Question: {row['question']}\n\nParagraphs:\n\n{body}"}],
                       "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": ANSWER_SCHEMA}}},
                      role="answer", run=run)
    return {"answer": (r.json() or {}).get("answer", ""), "read": [p["id"] for p in found], "requests": 1,
            "usd": r.list_cost, "seconds": r.latency_s, "calls": []}


def walk(client, graph: Graph, paras: dict[str, str], row: dict, run: str) -> dict:
    """The agent: find the named entity, follow relations, read paragraphs, answer. At most MAX_REQUESTS requests."""
    state = {"answer": None, "read": []}

    @tool
    def find_entity(name: str) -> str:
        """Find entities in the graph by name.

        name: a name from the question, such as a film or a person
        """
        hits = graph.find(name)
        return "\n".join(hits) if hits else "no entity with that name"

    @tool
    def relations(entity: str) -> str:
        """List every relation of one entity, each with the paragraph it comes from.

        entity: an entity's name, as find_entity returned it
        """
        edges = graph.around(entity)
        return "\n".join(f"{s} | {r} | {o}   [paragraph: {p}]" for s, r, o, p in edges[:60]) or "no relations"

    @tool
    def read_paragraph(title: str) -> str:
        """Read one paragraph by its title.

        title: the paragraph's title, as relations showed it
        """
        if title not in paras:
            return "no paragraph with that title"
        state["read"].append(title)
        return paras[title]

    @tool
    def answer(text: str) -> str:
        """Give the final short answer.

        text: a name, a date or a place
        """
        state["answer"] = text
        return "done"

    tools = Toolset([find_entity, relations, read_paragraph, answer])
    msgs, replies, calls = [{"role": "user", "content": row["question"]}], [], []
    for _ in range(MAX_REQUESTS):
        r = client.create({"model": config.HAIKU, "system": WALK, "messages": list(msgs), "max_tokens": 8000,
                           "output_config": {"effort": EFFORT}, "tools": tools.claude(),
                           "cache_control": {"type": "ephemeral"}}, role="walk", run=run)
        replies.append(r)
        msgs.append({"role": "assistant", "content": r.content})
        if r.stop_reason != "tool_use":
            msgs.append({"role": "user", "content": "Use the tools, and give your answer with the answer tool."})
            continue
        results = []
        for call in r.tool_calls:
            text, is_error = tools.run(call["name"], call["arguments"])
            calls.append({"name": call["name"], "args": call["arguments"], "result": text[:300]})
            results.append({"type": "tool_result", "tool_use_id": call["id"], "content": text,
                            **({"is_error": True} if is_error else {})})
        if state["answer"] is not None:
            break
        msgs.append({"role": "user", "content": results})
    return {"answer": state["answer"] or "", "read": state["read"], "requests": len(replies),
            "usd": sum(r.list_cost for r in replies), "seconds": sum(r.latency_s for r in replies), "calls": calls}


# ------------------------------------------------------------------------------------------ the score

def normalize(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em_f1(pred: str, gold: str) -> tuple[int, float]:
    """Exact match and word F1 after the usual normalisation (lower case, no punctuation or articles)."""
    p, g = normalize(pred).split(), normalize(gold).split()
    common = sum((Counter(p) & Counter(g)).values())
    if not p or not g or not common:
        return int(p == g), 0.0
    prec, rec = common / len(p), common / len(g)
    return int(p == g), 2 * prec * rec / (prec + rec)


def cover(pred: str, gold: str) -> int:
    """1 when one normalised answer contains the other ("Germany" for the gold "German"), the lenient match many
    multi-hop papers report beside exact match."""
    p, g = normalize(pred), normalize(gold)
    return int(bool(p) and bool(g) and (g in p or p in g))


SAME = ("You compare an answer to a question with the reference answer. Say whether the answer gives the same answer as "
        "the reference, allowing other wording (a country for a nationality, a fuller name, a city with its country). "
        "An answer that says the information is not there, or names the reference only in passing while answering "
        "otherwise, does not match.")
SAME_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["same"],
               "properties": {"same": {"type": "boolean"}}}


def judged(client, question: str, gold: str, pred: str, run: str = "judge") -> int:
    """Post hoc (D37): Claude Sonnet 5.5 decides if an answer matches the reference, because containment counts a
    hedge that only mentions the reference."""
    r = client.create({"model": config.SONNET, "max_tokens": 1000, "system": SAME, "thinking": {"type": "between_tools"},
                       "messages": [{"role": "user", "content": f"Question: {question}\nReference answer: {gold}\n"
                                                                f"Answer to compare: {pred}"}],
                       "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": SAME_SCHEMA}}},
                      role="judge", run=run)
    return int(bool((r.json() or {}).get("same")))


def run_designs(client, run: str = "main", first_only: bool = False) -> dict:
    """The graph built once, then both designs on the sample, scored, saved to runs/results/ch18.json."""
    scored, pool = sample()
    paras = collection(scored + pool)
    triples = extract(client, paras)
    graph = Graph(triples)
    index = BM25([p["text"] for p in paras])
    by_title = {p["id"]: p["text"] for p in paras}
    out = {}
    for row in scored[:1] if first_only else scored:
        w = walk(client, graph, by_title, row, f"{run}-walk")
        s = single(client, index, paras, row, max(5, len(w["read"])), f"{run}-single")
        out[row["id"]] = {}
        for d, res in (("single", s), ("walk", w)):
            em, f1 = em_f1(res["answer"], row["answer"])
            out[row["id"]][d] = dict(res, em=em, f1=round(f1, 3), cover=cover(res["answer"], row["answer"]),
                                     judged=judged(client, row["question"], row["answer"], res["answer"]))
    res = {"items": out, "paragraphs": len(paras), "triples": len(triples), "entities": len(graph.names)}
    (config.RUNS / "results" / ("ch18_first.json" if first_only else "ch18.json")).write_text(
        json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    return res
