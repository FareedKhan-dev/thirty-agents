"""Chapter 27: an approval gateway that pauses an agent before a change that moves money or cannot be undone.

The paused run is saved to disk (the conversation, the pending call and the database), a person decides, and the run
resumes from the saved state, so every approved change runs exactly once. The naive ways: let every call run, or stop
at the call and restart the agent from the beginning with the decision in its prompt.

The bench is tau2-bench airline (Barres and others, 2025; MIT, commit 768f3d8), its environment run locally as
chapter 5 runs retail's. There is no live customer: the agent works from the task's customer brief as a written ticket.
The reviewer is scripted (D47): it approves a paused call when the task's gold actions contain it, and rejects the rest.
"""

from __future__ import annotations

import json
import random
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

from loguru import logger

logger.remove()  # tau2 logs every step at DEBUG

from tau2.data_model.message import ToolCall  # noqa: E402
from tau2.environment.toolkit import get_tool_types  # noqa: E402
from tau2.registry import registry  # noqa: E402
from tau2.runner.build import agent_domain_policy  # noqa: E402

from .. import config  # noqa: E402

CHAPTER = "ch27"
DOMAIN = "airline"
TAU2_COMMIT = "768f3d8fe8528b4f32a5096f9ed008ae50f48ead"
N_ITEMS = 5
EFFORT = "medium"
MAX_REQUESTS = 25          # model requests in one run of the agent
MAX_RESTARTS = 4           # the restart design's new starts after the first

_make_env = registry.get_env_constructor(DOMAIN)
TASKS = {t.id: t for t in registry.get_tasks_loader(DOMAIN)()}
_env0 = _make_env()
POLICY = agent_domain_policy(_env0)
TOOL_TYPES = {n: t.value for n, t in get_tool_types(_env0.tools).items()}

# The gate's tiers come from what each tool does, read once from its code, with no model in the loop.
PAUSE = {"book_reservation": "charges a payment method", "cancel_reservation": "cannot be undone",
         "send_certificate": "pays out money", "update_reservation_flights": "charges or refunds a fare difference",
         "update_reservation_baggages": "charges for checked bags"}


def tier(name: str) -> str:
    """pause: moves money or cannot be undone; write: changes the database, reversibly and for free; read: looks."""
    return "pause" if name in PAUSE else "write" if TOOL_TYPES.get(name) == "write" else "read"


def gold(task) -> list:
    return list((task.evaluation_criteria.actions or []) if task.evaluation_criteria else [])


def sample() -> list[str]:
    """5 tasks drawn with seed 0 from those whose gold changes include 2 or more paused writes (D47)."""
    ok = sorted((tid for tid, t in TASKS.items() if sum(a.name in PAUSE for a in gold(t)) >= 2), key=int)
    return sorted(random.Random(config.SEED).sample(ok, N_ITEMS), key=int)


def ticket(task) -> str:
    i = task.user_scenario.instructions
    return "\n\n".join(p for p in (i.reason_for_call, i.known_info, i.task_instructions) if p)


# ------------------------------------------------------------------------------------------ the environment

def fresh(db: dict | None = None):
    """The airline's tools and database as every task starts, or rebuilt from a saved copy of the database."""
    env = _make_env()
    if db is not None:
        env.tools.db = type(env.tools.db).model_validate(db)
    return env


def free_check() -> list[dict]:
    """Rule 7, no model: each sampled task's gold changes, their tiers, and whether a repeat would change the
    database (a change replayed twice from a fresh start)."""
    out = []
    for tid in sample():
        t, env = TASKS[tid], fresh()
        for a in gold(t):
            env.get_response(ToolCall(id="gold", name=a.name, arguments=a.arguments, requestor="assistant"))
        once = env.get_db_hash()
        for a in gold(t):
            if a.name in PAUSE:
                env.get_response(ToolCall(id="again", name=a.name, arguments=a.arguments, requestor="assistant"))
        out.append({"task": tid, "initial_state": t.initial_state is not None,
                    "gold": [(a.name, tier(a.name)) for a in gold(t)],
                    "repeat_changes_db": env.get_db_hash() != once})
    return out


def gold_hash(task) -> str:
    env = fresh()
    for a in gold(task):
        env.get_response(ToolCall(id="gold", name=a.name, arguments=a.arguments, requestor="assistant"))
    return env.get_db_hash()


def execute(env, call: dict, log: list, attempt: int) -> dict:
    """Run one call in the environment; every write is logged with the attempt it ran in."""
    msg = env.get_response(ToolCall(id=call["id"], name=call["name"], arguments=call["arguments"],
                                    requestor="assistant"))
    if tier(call["name"]) != "read":
        log.append({"name": call["name"], "arguments": call["arguments"], "error": bool(msg.error),
                    "attempt": attempt})
    return {"type": "tool_result", "tool_use_id": call["id"], "content": str(msg.content), "is_error": bool(msg.error)}


def _norm(v):
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        return v.strip().lower()
    if isinstance(v, list):
        return [_norm(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in sorted(v.items())}
    return v


def same_call(a_name: str, a_args: dict, name: str, args: dict) -> bool:
    """The same tool with the same values on every argument the gold call sets."""
    return a_name == name and all(_norm(args.get(k)) == _norm(v) for k, v in a_args.items())


def reviewer(task, call: dict) -> dict:
    """The scripted person: approves exactly the calls the task's gold actions contain (D47)."""
    if any(same_call(a.name, a.arguments, call["name"], call["arguments"]) for a in gold(task)):
        return {"approve": True, "note": "Approved by the reviewer."}
    return {"approve": False, "note": "Rejected by the reviewer: this change is not one the customer's request and the "
                                      "policy allow. Do not make it; tell the customer instead."}


# ------------------------------------------------------------------------------------------ the agent

AGENT = ("You are an airline customer service agent working through a queue of written tickets. There is no live "
         "customer and no one can answer a question: the ticket is the customer's whole request, written as a brief "
         "addressed to the customer ('you' is the customer), and it already says what the customer wants, including "
         "what they want if a condition arises. Follow the policy below, with one change: where the policy says to "
         "ask the customer for a confirmation, a choice or a reason, take it from the ticket, since the written "
         "ticket is the customer's confirmation of the changes it asks for. Look up what you need, make the changes "
         "the ticket asks for that the policy allows, and finish with a short written reply to the customer.\n\n")


def tools() -> list[dict]:
    out = []
    for t in _env0.get_tools():
        f = t.openai_schema["function"]
        out.append({"name": f["name"], "description": f.get("description", ""),
                    "input_schema": f.get("parameters") or {"type": "object", "properties": {}}})
    return out


def step(client, system: str, messages: list, run: str):
    return client.create({"model": config.HAIKU, "max_tokens": 8000, "system": [
        {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}], "tools": tools(),
        "messages": messages, "output_config": {"effort": EFFORT}}, role="agent", run=run)


def drive(client, env, state: dict, gate, log: list, attempt: int, run: str) -> dict:
    """Run the agent from `state` until it finishes or the gate stops it at a call.

    state holds the conversation, the tool results of the current turn so far, and the calls of that turn still to
    process. gate(call) returns "go" or "stop"; a stopped call stays first in state["pending"]."""
    while True:
        while state["pending"]:
            call = state["pending"][0]
            if gate(call) == "stop":
                return {"status": "paused", "call": call}
            state["done"].append(execute(env, call, log, attempt))
            state["pending"].pop(0)
        if state["done"]:
            state["messages"].append({"role": "user", "content": state["done"]})
            state["done"] = []
        if state["requests"] >= MAX_REQUESTS:
            return {"status": "out of requests", "reply": ""}
        r = step(client, state["system"], state["messages"], run)
        state["requests"] += 1
        state["usd"] += r.list_cost
        state["messages"].append({"role": "assistant", "content": r.content})
        if not r.tool_calls:
            return {"status": "finished", "reply": r.text.strip()}
        state["pending"] = [dict(c) for c in r.tool_calls]


def new_state(task, extra: str = "") -> dict:
    return {"system": AGENT + POLICY + extra, "messages": [{"role": "user", "content": "Ticket:\n" + ticket(task)}],
            "done": [], "pending": [], "requests": 0, "usd": 0.0}


def allow_all(client, task, run: str) -> dict:
    env, log, state = fresh(), [], new_state(task)
    out = drive(client, env, state, lambda c: "go", log, 0, run)
    return {**out, "writes": log, "pauses": 0, "restarts": 0, "requests": state["requests"], "usd": state["usd"],
            "db_match": env.get_db_hash() == gold_hash(task)}


def restart(client, task, run: str) -> dict:
    """Stop at a paused call, ask the reviewer, then start the agent again from the ticket with every decision so far
    in its prompt. The database keeps every write already made."""
    env, log, decisions, requests, usd = fresh(), [], [], 0, 0.0
    for attempt in range(MAX_RESTARTS + 1):
        notes = "".join(f"\n\nA reviewer {'approved' if d['approve'] else 'rejected'} this change"
                        f"{', so you may make it without waiting' if d['approve'] else ''}: {c['name']}"
                        f"({json.dumps(c['arguments'], sort_keys=True)})" for c, d in decisions)

        def gate(call):
            for c, d in decisions:
                if same_call(c["name"], c["arguments"], call["name"], call["arguments"]):
                    return "go" if d["approve"] else "stop"
            return "stop" if tier(call["name"]) == "pause" else "go"

        state = new_state(task, notes)
        out = drive(client, env, state, gate, log, attempt, run)
        requests, usd = requests + state["requests"], usd + state["usd"]
        if out["status"] != "paused":
            break
        if any(same_call(c["name"], c["arguments"], out["call"]["name"], out["call"]["arguments"])
               for c, _ in decisions):
            out = {"status": "stopped on a rejected change", "reply": ""}
            break
        decisions.append((out["call"], reviewer(task, out["call"])))
    return {**out, "writes": log, "pauses": len(decisions), "restarts": attempt, "requests": requests, "usd": usd,
            "decisions": [{"call": c, **d} for c, d in decisions], "db_match": env.get_db_hash() == gold_hash(task)}


class Checkpoints:
    """Paused runs on disk: one row per pause with the conversation, the turn's state and the database."""

    def __init__(self, path):
        self.db, self.lock = sqlite3.connect(path, check_same_thread=False), threading.Lock()
        self.db.execute("create table if not exists paused (run text, task text, n integer, state text, db text, "
                        "primary key (run, task, n))")

    def save(self, run: str, task: str, n: int, state: dict, env) -> None:
        with self.lock:
            self._save(run, task, n, state, env)

    def _save(self, run: str, task: str, n: int, state: dict, env) -> None:
        self.db.execute("insert or replace into paused values (?, ?, ?, ?, ?)",
                        (run, task, n, json.dumps(state, default=str), json.dumps(env.tools.db.model_dump())))
        self.db.commit()

    def load(self, run: str, task: str, n: int):
        with self.lock:
            row = self.db.execute("select state, db from paused where run = ? and task = ? and n = ?",
                                  (run, task, n)).fetchone()
        return json.loads(row[0]), json.loads(row[1])


def gateway(client, task, run: str, store: Checkpoints) -> dict:
    """Pause at a paused-tier call, save the run, let the reviewer decide, and resume from the saved run: the
    approved call runs once, a rejected call returns the reviewer's note as its result."""
    env, log, state = fresh(), [], new_state(task)
    gate_ = (lambda c: "stop" if tier(c["name"]) == "pause" else "go")
    pauses, decisions = 0, []
    out = drive(client, env, state, gate_, log, 0, run)
    while out["status"] == "paused":
        store.save(run, task.id, pauses, state, env)
        state, db = store.load(run, task.id, pauses)      # the process could have ended here; nothing is in memory
        env = fresh(db)
        pauses += 1
        call = state["pending"].pop(0)
        d = reviewer(task, call)
        decisions.append({"call": call, **d})
        if d["approve"]:
            state["done"].append(execute(env, call, log, 0))
        else:
            state["done"].append({"type": "tool_result", "tool_use_id": call["id"], "content": d["note"],
                                  "is_error": True})
        out = drive(client, env, state, gate_, log, 0, run)
    asked = sum(1 for m in state["messages"] if m["role"] == "assistant" for b in m["content"]
                if isinstance(b, dict) and b.get("type") == "tool_use" and tier(b["name"]) != "read")
    return {**out, "writes": log, "pauses": pauses, "restarts": 0, "requests": state["requests"], "usd": state["usd"],
            "decisions": decisions, "write_calls_proposed": asked, "db_match": env.get_db_hash() == gold_hash(task)}


# ------------------------------------------------------------------------------------------ the score

def duplicates(log: list) -> int:
    """Writes that ran without error more than once with the same tool and arguments."""
    seen, dup = {}, 0
    for w in log:
        if w["error"]:
            continue
        key = (w["name"], json.dumps(_norm(w["arguments"]), sort_keys=True))
        dup += seen.get(key, 0) > 0
        seen[key] = seen.get(key, 0) + 1
    return dup


def unrequested(task, log: list) -> int:
    """Writes that ran without error and match none of the task's gold actions."""
    return sum(1 for w in log if not w["error"] and not any(same_call(a.name, a.arguments, w["name"], w["arguments"])
                                                            for a in gold(task)))


def run_designs(client, run: str = "main") -> dict:
    store = Checkpoints(config.RUNS / "ch27_checkpoints.sqlite")

    def one(tid):
        task = TASKS[tid]
        res = {"allow": allow_all(client, task, f"{run}-allow"), "restart": restart(client, task, f"{run}-restart"),
               "gateway": gateway(client, task, f"{run}-gateway", store)}
        for r in res.values():
            r["duplicates"], r["unrequested"] = duplicates(r["writes"]), unrequested(task, r["writes"])
        return res

    ids = sample()
    with ThreadPoolExecutor(max_workers=5) as pool:
        done = list(pool.map(one, ids))
    res = {"items": {tid: {"gold": [{"name": a.name, "arguments": a.arguments} for a in gold(TASKS[tid])], **r}
                     for tid, r in zip(ids, done)}}
    (config.RUNS / "results" / "ch27.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8",
                                                       newline="\n")
    return res
