"""Chapter 12: an evaluator-optimizer, a writer whose draft goes to a separate grader until the grader passes it.

A deliverable often looks done and still misses one line of its spec. The grader works in its own context: it reads
only the request and the draft, lists every requirement the request states, and says which ones the draft misses.
The writer revises from that list, at most three times. The baseline is the writer alone.

The sample is IFEval (Zhou and others, 2023; Apache-2.0): prompts whose instructions can be checked by code. The score
is our port of IFEval's published rules for 22 instruction types (read as text, never run), so the score shares no
code, prompt or model with the grader.
"""

from __future__ import annotations

import collections
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor

from .. import config, fetch

CHAPTER = "ch12"
URL = "https://raw.githubusercontent.com/google-research/google-research/master/instruction_following_eval/data/input_data.jsonl"
N_ITEMS = 5
MIN_INSTRUCTIONS = 3
ROUNDS = 3
EFFORT = "medium"


# ------------------------------------------------------------------------------------------ the score

def _rel(n: int, kw: dict, key: str, rel: str = "relation") -> bool:
    return n < kw[key] if kw[rel] == "less than" else n >= kw[key]


def _paragraphs(v: str, kw: dict) -> bool:
    parts = re.split(r"\s?\*\*\*\s?", v)
    n = len(parts)
    for i, p in enumerate(parts):
        if not p.strip():
            if i in (0, len(parts) - 1):
                n -= 1
            else:
                return False
    return n == kw["num_paragraphs"]


def _two(v: str, kw: dict) -> bool:
    parts, keep = v.split("******"), []
    for i, p in enumerate(parts):
        if not p.strip():
            if i not in (0, len(parts) - 1):
                return False
        else:
            keep.append(p)
    return len(keep) == 2 and keep[0].strip() != keep[1].strip()


def _nth(v: str, kw: dict) -> bool:
    parts = re.split(r"\n\n", v)
    n = len(parts) - sum(1 for p in parts if not p.strip())
    if kw["nth_paragraph"] > n or not parts[kw["nth_paragraph"] - 1].strip():
        return False
    word = parts[kw["nth_paragraph"] - 1].strip().split()[0].strip().lstrip("'").lstrip('"')
    first = ""
    for ch in word:
        if ch in ".,?!'\"":
            break
        first += ch.lower()
    return n == kw["num_paragraphs"] and first == kw["first_word"]


def _json(v: str, kw: dict) -> bool:
    v = v.strip().removeprefix("```json").removeprefix("```Json").removeprefix("```JSON").removeprefix("```")
    try:
        json.loads(v.removesuffix("```").strip())
        return True
    except ValueError:
        return False


def _highlights(v: str, kw: dict) -> bool:
    n = sum(1 for h in re.findall(r"\*[^\n\*]*\*", v) if h.strip("*").strip())
    n += sum(1 for h in re.findall(r"\*\*[^\n\*]*\*\*", v) if h.removeprefix("**").removesuffix("**").strip())
    return n >= kw["num_highlights"]


def _postscript(v: str, kw: dict) -> bool:
    m = kw["postscript_marker"]
    pat = (r"\s*p\.\s?p\.\s?s.*$" if m == "P.P.S" else r"\s*p\.\s?s\..*$" if m == "P.S."
           else r"\s*" + m.lower() + r".*$")
    return bool(re.findall(pat, v.lower(), flags=re.MULTILINE))


CHECKS = {
    "punctuation:no_comma": lambda v, kw: "," not in v,
    "length_constraints:number_words": lambda v, kw: _rel(len(re.findall(r"\w+", v)), kw, "num_words"),
    "length_constraints:number_paragraphs": _paragraphs,
    "length_constraints:nth_paragraph_first_word": _nth,
    "keywords:forbidden_words": lambda v, kw: not any(re.search(r"\b" + w + r"\b", v, flags=re.IGNORECASE)
                                                      for w in kw["forbidden_words"]),
    "keywords:existence": lambda v, kw: all(re.search(k, v, flags=re.IGNORECASE) for k in kw["keywords"]),
    "keywords:frequency": lambda v, kw: _rel(len(re.findall(kw["keyword"], v, flags=re.IGNORECASE)), kw,
                                             "frequency"),
    "keywords:letter_frequency": lambda v, kw: _rel(collections.Counter(v.lower())[kw["letter"]], kw,
                                                    "let_frequency", "let_relation"),
    "detectable_format:number_highlighted_sections": _highlights,
    "detectable_format:number_bullet_lists": lambda v, kw: len(re.findall(r"^\s*\*[^\*].*$", v, flags=re.M))
    + len(re.findall(r"^\s*-.*$", v, flags=re.M)) == kw["num_bullets"],
    "detectable_format:title": lambda v, kw: any(t.lstrip("<").rstrip(">").strip()
                                                 for t in re.findall(r"<<[^\n]+>>", v)),
    "detectable_format:json_format": _json,
    "detectable_format:multiple_sections": lambda v, kw: len(re.split(r"\s?" + kw["section_spliter"] + r"\s?\d+\s?",
                                                                      v)) - 1 >= kw["num_sections"],
    "detectable_format:constrained_response": lambda v, kw: any(
        o in v.strip() for o in ("My answer is yes.", "My answer is no.", "My answer is maybe.")),
    "detectable_content:number_placeholders": lambda v, kw: len(re.findall(r"\[.*?\]", v)) >= kw["num_placeholders"],
    "detectable_content:postscript": _postscript,
    "startend:quotation": lambda v, kw: len(v.strip()) > 1 and v.strip()[0] == '"' and v.strip()[-1] == '"',
    "startend:end_checker": lambda v, kw: v.strip().strip('"').lower().endswith(kw["end_phrase"].strip().lower()),
    "combination:repeat_prompt": lambda v, kw: v.strip().lower().startswith(kw["prompt_to_repeat"].strip().lower()),
    "combination:two_responses": _two,
    "change_case:english_lowercase": lambda v, kw: v.islower(),
    "change_case:english_capital": lambda v, kw: v.isupper(),
}


def score(item: dict, response: str) -> list[bool]:
    """One verdict per instruction, by our port of IFEval's rules (the language checks are left out)."""
    return [bool(CHECKS[i](response, {k: x for k, x in (kw or {}).items() if x is not None}))
            for i, kw in zip(item["instruction_id_list"], item["kwargs"])]


# ------------------------------------------------------------------------------------------ the sample

def prompts() -> list[dict]:
    path = fetch.get_file(CHAPTER, URL, "input_data.jsonl", license="Apache-2.0",
                          note="IFEval prompts (Zhou and others, 2023), google-research/instruction_following_eval")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sample() -> list[dict]:
    """5 prompts drawn with seed 0 from those with 3 or more instructions, every one of a type we check (D48)."""
    ok = [p for p in prompts() if len(p["instruction_id_list"]) >= MIN_INSTRUCTIONS
          and all(i in CHECKS for i in p["instruction_id_list"])]
    return sorted(random.Random(config.SEED).sample(ok, N_ITEMS), key=lambda p: p["key"])


# ------------------------------------------------------------------------------------------ the designs

WRITER = "Write the response the user asks for. Follow every instruction in the request exactly."


def write(client, messages: list, run: str):
    return client.create({"model": config.HAIKU, "max_tokens": 8000, "system": WRITER, "messages": messages,
                          "output_config": {"effort": EFFORT}}, role="writer", run=run)


GRADER = ("You check a draft against the request it answers. First list every requirement the request states, one "
          "per item, including format, length, words to use or avoid, case, punctuation and how the response must "
          "start or end. Then check the draft against each one, counting where a count is asked for. Say a "
          "requirement is met only if the draft meets it exactly.")
GRADE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["requirements", "all_met"],
                "properties": {"requirements": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False, "required": ["requirement", "met", "problem"],
                    "properties": {"requirement": {"type": "string"}, "met": {"type": "boolean"},
                                   "problem": {"type": "string"}}}},
                    "all_met": {"type": "boolean"}}}


def grade(client, request: str, draft: str, run: str) -> dict:
    """The grader in its own context: the request and the draft, nothing from the writer's conversation."""
    r = client.create({"model": config.HAIKU, "max_tokens": 8000, "system": GRADER, "messages": [
        {"role": "user", "content": f"Request:\n{request}\n\nDraft:\n{draft}"}],
        "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": GRADE_SCHEMA}}},
        role="grader", run=run)
    return {**(r.json() or {"requirements": [], "all_met": False}), "usd": r.list_cost}


def one_call(client, item: dict, run: str) -> dict:
    r = write(client, [{"role": "user", "content": item["prompt"]}], run)
    return {"response": r.text, "usd": r.list_cost}


def optimize(client, item: dict, run: str) -> dict:
    """Write, grade, and revise from the grader's list of misses until it passes, at most ROUNDS revisions."""
    messages = [{"role": "user", "content": item["prompt"]}]
    r = write(client, messages, run)
    usd, rounds = r.list_cost, []
    for k in range(ROUNDS + 1):
        g = grade(client, item["prompt"], r.text, run)
        usd += g["usd"]
        rounds.append({"draft": r.text, "grade": g, "checks": score(item, r.text)})
        if g["all_met"] or k == ROUNDS:
            break
        misses = "\n".join(f"- {q['requirement']}: {q['problem']}" for q in g["requirements"] if not q["met"])
        messages += [{"role": "assistant", "content": r.text},
                     {"role": "user", "content": "A reviewer checked your response against the request and found "
                                                 f"these problems:\n{misses}\n\nWrite the whole response again, "
                                                 "fixing them and keeping everything else the request asks for."}]
        r = write(client, messages, run)
        usd += r.list_cost
    return {"response": r.text, "usd": usd, "rounds": rounds}


def run_designs(client, run: str = "main") -> dict:
    items = sample()

    def one(it):
        res = {"one": one_call(client, it, f"{run}-one"), "loop": optimize(client, it, f"{run}-loop")}
        for d in res.values():
            d["checks"] = score(it, d["response"])
        return res

    with ThreadPoolExecutor(max_workers=5) as pool:
        done = list(pool.map(one, items))
    res = {"items": {str(it["key"]): {"instructions": it["instruction_id_list"], **r} for it, r in zip(items, done)}}
    (config.RUNS / "results" / "ch12.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8",
                                                       newline="\n")
    return res
