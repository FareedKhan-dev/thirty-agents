"""Chapter 24: an assistant that keeps a memory of a user instead of rereading months of conversation.

A user talks to an assistant across dozens of sessions, and later asks about something said in one of them. Rereading
every session costs a long prompt on every question; remembering nothing loses the answer. The memory agent writes
dated notes about the user after each batch of sessions, rewriting the file as facts change, and answers from the
notes alone.

The sample is LongMemEval (Wu and others, ICLR 2025; MIT): each item is one user's history of about fifty sessions,
over 100,000 tokens, and one question about it. Its file is 277 MB, so only five 3 MB windows of it are read.
"""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor

from .. import config, fetch

CHAPTER = "ch24"
URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json"
WINDOWS = (0, 60_000_000, 120_000_000, 180_000_000, 240_000_000)
N_ITEMS = 5
BATCH = 10                      # sessions the memory writer reads at once
EFFORT = "medium"


# ------------------------------------------------------------------------------------------ the sample

def window_items() -> list[dict]:
    """Every whole item found in five 3 MB windows of the file, read by range, saved once."""
    path = fetch.chapter_dir(CHAPTER) / "window_items.json"
    if path.exists() and path.stat().st_size > 10:
        return json.loads(path.read_text(encoding="utf-8"))
    dec, got = json.JSONDecoder(), {}
    for off in WINDOWS:
        raw = fetch.get_range(URL, off, off + 3_000_000 - 1).decode("utf-8", errors="ignore")
        i = raw.find('"question_id":')
        while i != -1:
            start = raw.rfind("{", 0, i)
            try:
                obj, j = dec.raw_decode(raw, start)
            except json.JSONDecodeError:
                break
            if isinstance(obj, dict) and "haystack_sessions" in obj:
                got[obj["question_id"]] = obj
            i = raw.find('"question_id":', j)
    items = list(got.values())
    fetch.save_json(CHAPTER, "window_items.json", items, source=URL, license="MIT",
                    note="whole items from five 3 MB range reads of longmemeval_s_cleaned.json (offsets 0 to 240 MB)")
    return items


def sample() -> list[dict]:
    """5 items drawn with seed 0 from the window items (D46): one per question type found there (four types),
    then one more from the rest."""
    items = window_items()
    by_type = {}
    for it in sorted(items, key=lambda x: x["question_id"]):
        by_type.setdefault(it["question_type"], []).append(it)
    rng = random.Random(0)
    types = sorted(by_type)[:N_ITEMS] if len(by_type) >= N_ITEMS else sorted(by_type)
    pick = [rng.choice(by_type[t]) for t in types]
    while len(pick) < N_ITEMS:
        pick.append(rng.choice([it for it in items if it not in pick]))
    return [{"id": f"user-{k + 1}", **it} for k, it in enumerate(pick)]


def session_text(date: str, session: list[dict]) -> str:
    return f"Session on {date}:\n" + "\n".join(f"{m['role']}: {m['content']}" for m in session)


# ------------------------------------------------------------------------------------------ the designs

ANSWER = ("You are a personal assistant answering the user's question about your past conversations with them. Answer "
          "in one or two sentences. If what you have does not tell you, say you do not know.")


def _answer(client, context: str, item: dict, role: str, run: str) -> dict:
    r = client.create({"model": config.HAIKU, "max_tokens": 8000, "system": ANSWER,
                       "messages": [{"role": "user", "content": f"{context}\n\nToday is {item['question_date']}. "
                                                                f"Question: {item['question']}"}],
                       "output_config": {"effort": EFFORT}}, role=role, run=run)
    return {"answer": r.text.strip(), "usd": r.list_cost, "input_tokens": (r.usage or {}).get("input_tokens", 0)}


def full_history(client, item: dict, run: str) -> dict:
    """Every session in the prompt, on every question."""
    text = "\n\n".join(session_text(d, s) for d, s in zip(item["haystack_dates"], item["haystack_sessions"]))
    return _answer(client, "Our past conversations:\n" + text, item, "full", run)


def no_memory(client, item: dict, run: str) -> dict:
    return _answer(client, "You remember nothing of past conversations.", item, "none", run)


WRITE = ("You keep a memory file about one user, written for yourself. Read the new conversations and rewrite the "
         "whole file: keep every lasting fact about the user (their life, work, plans, preferences, possessions, "
         "numbers and names), each with the date it was said; when a fact changes, keep the new value with its date "
         "and drop the old. Leave out general knowledge the assistant gave. Stay under 1,500 words.")


def memory_agent(client, item: dict, run: str) -> dict:
    """Notes written after every batch of sessions, then the question answered from the notes alone."""
    memory, cost, writes = "", 0.0, 0
    pairs = list(zip(item["haystack_dates"], item["haystack_sessions"]))
    for k in range(0, len(pairs), BATCH):
        new = "\n\n".join(session_text(d, s) for d, s in pairs[k:k + BATCH])
        r = client.create({"model": config.HAIKU, "max_tokens": 6000, "thinking": {"type": "disabled"},
                           "system": WRITE, "messages": [{"role": "user", "content": (
                               f"Memory file so far:\n{memory or '(empty)'}\n\nNew conversations:\n{new}")}],
                           "output_config": {"effort": "low"}}, role="write", run=run)
        memory, cost, writes = r.text.strip() or memory, cost + r.list_cost, writes + 1
    out = _answer(client, "Your memory file about this user:\n" + memory, item, "memory", run)
    return {**out, "usd": out["usd"] + cost, "write_usd": cost, "writes": writes, "memory": memory}


JUDGE = ("You grade an assistant's answer to a user's question about their own past conversations, against the "
         "reference answer. Mark it correct if it gives the reference answer or an equivalent; for a question whose "
         "reference says the information is not available, it is correct only if it says it does not know.")
JUDGE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["correct", "reason"],
                "properties": {"correct": {"type": "boolean"}, "reason": {"type": "string"}}}


def judge(client, item: dict, answer: str, run: str = "judge") -> dict:
    """Claude Sonnet 5.5, with the question, the reference answer and the answer only."""
    r = client.create({"model": config.SONNET, "max_tokens": 1000, "thinking": {"type": "between_tools"},
                       "system": JUDGE, "messages": [{"role": "user", "content": (
                           f"Question: {item['question']}\nReference answer: {item['answer']}\nAnswer: {answer}")}],
                       "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": JUDGE_SCHEMA}}},
                      role="judge", run=run)
    return r.json() or {"correct": None, "reason": "no verdict"}


def run_designs(client, run: str = "main") -> dict:
    items = sample()

    def one(it):
        res = {"none": no_memory(client, it, f"{run}-none"), "full": full_history(client, it, f"{run}-full"),
               "memory": memory_agent(client, it, f"{run}-memory")}
        for d in res:
            res[d]["judged"] = judge(client, it, res[d]["answer"], f"{run}-judge")
        return res

    with ThreadPoolExecutor(max_workers=5) as pool:
        done = list(pool.map(one, items))
    res = {"items": {it["id"]: {"type": it["question_type"], "question": it["question"], "gold": it["answer"],
                                "sessions": len(it["haystack_sessions"]), **r} for it, r in zip(items, done)}}
    (config.RUNS / "results" / "ch24.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8",
                                                       newline="\n")
    return res
