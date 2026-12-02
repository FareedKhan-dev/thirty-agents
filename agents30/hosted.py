"""Hosted agents on Managed Agents: environments, memory stores, agents, sessions and scheduled deployments.

Used by the hosted chapters (12, 19 and 30). The platform prices everything a session consumes at list rates (model
tokens, plus $0.08 per running hour) and reports it as `usage.list_cost`. We record that in the shared ledger as Claude
spend, so the course cap covers hosted work too. Every session is created with a platform budget, and before it is
created the kit's guard checks that this budget still fits under the course cap and the chapter's sub-cap.

The ids of the objects we create are kept in runs/hosted/ids.json, so a rerun finds them instead of making new ones.
Every finished session's events are saved under runs/hosted/<chapter>/, so the notebook replays it from files.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import anthropic

from . import config
from .clients import guard_paid
from .store import Ledger

HOSTED = config.RUNS / "hosted"
IDS = HOSTED / "ids.json"
_sdk = None


def sdk() -> anthropic.Anthropic:
    """The SDK client, with the key read once at the first hosted call and never printed."""
    global _sdk
    if _sdk is None:
        _sdk = anthropic.Anthropic(api_key=config.CLAUDE_KEY_FILE.read_text(encoding="utf-8").strip(), max_retries=4)
    return _sdk


def _ids() -> dict:
    return json.loads(IDS.read_text(encoding="utf-8")) if IDS.exists() else {}


def _save_ids(ids: dict) -> None:
    IDS.parent.mkdir(parents=True, exist_ok=True)
    IDS.write_text(json.dumps(ids, indent=1), encoding="utf-8", newline="\n")


def _spec_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def _paid_ok() -> None:
    """Object setup is free, but it is still a call to the paid service, so it obeys the same switches."""
    if config.CACHE_ONLY or not config.SPEND_OK or config.STOP_FILE.exists():
        raise RuntimeError("hosted setup needs AGENTS30_SPEND_OK=1, cache-only off and no STOP file")


# ------------------------------------------------------------------------------------------ objects, made once

def ensure_environment(name: str, allowed_hosts: list[str]) -> str:
    """A cloud environment whose sandbox may reach only `allowed_hosts`."""
    ids, key = _ids(), f"environment:{name}"
    spec = {"allowed_hosts": sorted(allowed_hosts)}
    if key in ids and ids[key]["spec"] == _spec_hash(spec):
        return ids[key]["id"]
    _paid_ok()
    env = sdk().beta.environments.create(name=name, config={
        "type": "cloud", "networking": {"type": "limited", "allowed_hosts": sorted(allowed_hosts)}})
    ids[key] = {"id": env.id, "spec": _spec_hash(spec)}
    _save_ids(ids)
    return env.id


def ensure_memory_store(name: str, description: str) -> str:
    ids, key = _ids(), f"memory_store:{name}"
    if key in ids:
        return ids[key]["id"]
    _paid_ok()
    store = sdk().beta.memory_stores.create(name=name, description=description)
    ids[key] = {"id": store.id}
    _save_ids(ids)
    return store.id


def memories(store_id: str, prefix: str = "/") -> list[dict]:
    """Every memory in a store under `prefix`, with its content."""
    out = []
    for m in sdk().beta.memory_stores.memories.list(store_id, path_prefix=prefix, view="full"):
        d = m.model_dump(mode="json")
        if d.get("type") == "memory":
            out.append(d)
    return out


def put_memory(store_id: str, path: str, content: str) -> str:
    """Write one memory at `path`: create it, or update the one already there."""
    _paid_ok()
    existing = [m for m in memories(store_id, prefix=path.rsplit("/", 1)[0] + "/") if m["path"] == path]
    if existing:
        if existing[0]["content"] == content:
            return existing[0]["id"]
        return sdk().beta.memory_stores.memories.update(existing[0]["id"], memory_store_id=store_id,
                                                        content=content).id
    return sdk().beta.memory_stores.memories.create(store_id, path=path, content=content).id


def memory_versions(store_id: str) -> list[dict]:
    """Every version of every memory in a store, oldest first: what changed, when, and by which session."""
    vs = [v.model_dump(mode="json") for v in sdk().beta.memory_stores.memory_versions.list(store_id, view="full")]
    return sorted(vs, key=lambda v: v["created_at"])


def ensure_agent(name: str, *, model: dict, system: str, tools: list[dict]) -> tuple[str, int]:
    """Create the agent once; when its spec changes, update it, which makes a new version."""
    ids, key = _ids(), f"agent:{name}"
    spec = {"model": model, "system": system, "tools": tools}
    h = _spec_hash(spec)
    if key in ids and ids[key]["spec"] == h:
        return ids[key]["id"], ids[key]["version"]
    _paid_ok()
    if key in ids:
        a = sdk().beta.agents.update(ids[key]["id"], name=name, **spec)
    else:
        a = sdk().beta.agents.create(name=name, **spec)
    ids[key] = {"id": a.id, "version": a.version, "spec": h}
    _save_ids(ids)
    return a.id, a.version


# ------------------------------------------------------------------------------------------ sessions

def usd(list_cost) -> float:
    """A list cost {amount, currency}: the amount is an integer string in cents."""
    if not list_cost:
        return 0.0
    d = list_cost if isinstance(list_cost, dict) else list_cost.model_dump()
    assert d.get("currency", "USD") == "USD", d
    return int(d["amount"]) / 100


def events(session_id: str) -> list[dict]:
    return [e.model_dump(mode="json") for e in sdk().beta.sessions.events.list(session_id=session_id)]


def wait(session_id: str, timeout_s: float = 900, poll_s: float = 5) -> dict:
    """Poll until the session is idle at the end of its turn, or terminated. A session that waits on us (a tool
    asking for approval) or on its budget is reported as such; nothing here answers for it."""
    t0 = time.monotonic()
    while True:
        s = sdk().beta.sessions.retrieve(session_id)
        if s.status == "terminated":
            return {"session": s.model_dump(mode="json"), "events": events(session_id), "stop": "terminated"}
        if s.status == "idle":
            evs = events(session_id)
            idles = [e for e in evs if e.get("type") == "session.status_idle"]
            if idles:   # the idle event can trail the status by a moment
                stop = (idles[-1].get("stop_reason") or {}).get("type")
                return {"session": s.model_dump(mode="json"), "events": evs, "stop": stop}
        if time.monotonic() - t0 > timeout_s:
            return {"session": s.model_dump(mode="json"), "events": events(session_id), "stop": "timeout"}
        time.sleep(poll_s)


def session_usd(usage: dict, model: str = config.HAIKU) -> float:
    """A session's cost from its own usage, at list rates: tokens, plus running time at $0.08 an hour.

    The platform's `list_cost` is rounded to the nearest cent, so a session that costs a third of a cent reports 0.
    The usage sums every model request of the session, and each of them is far below Haiku's 100K price step,
    so the standard rates apply."""
    p_in, p_out = config.CLAUDE_PRICE[model]
    split = usage.get("cache_creation") or {}
    tokens = ((usage.get("input_tokens") or 0) * p_in
              + (split.get("ephemeral_5m_input_tokens") or 0) * p_in * config.CACHE_WRITE["5m"]
              + (split.get("ephemeral_1h_input_tokens") or 0) * p_in * config.CACHE_WRITE["1h"]
              + (usage.get("cache_read_input_tokens") or 0) * p_in * config.CACHE_READ[model]
              + (usage.get("output_tokens") or 0) * p_out) / 1e6
    return tokens + (usage.get("active_seconds") or 0) / 3600 * config.SESSION_HOUR_USD


def record(chapter: str, run: str, done: dict, *, model: str = config.HAIKU, role: str = "hosted session") -> float:
    """Put a finished session's cost and tokens in the ledger, and save its events for replay. The ledger takes
    our own price of the usage, or the platform's list cost when that is higher."""
    s = done["session"]
    u = s.get("usage") or {}
    listed = usd(u.get("list_cost"))
    cost = max(listed, session_usd(u, model))
    split = u.get("cache_creation") or {}
    Ledger.at().record(chapter=chapter, provider="claude", model=model,
                       role=role, run=run, status=done["stop"] or s["status"], cached=0, cost=cost,
                       latency_s=u.get("active_seconds"), input_tokens=u.get("input_tokens"),
                       output_tokens=u.get("output_tokens"), cache_read_tokens=u.get("cache_read_input_tokens"),
                       cache_write_tokens=(split.get("ephemeral_5m_input_tokens") or 0)
                       + (split.get("ephemeral_1h_input_tokens") or 0),
                       note=f"{s['id']}; platform list cost ${listed:.2f}")
    dest = HOSTED / chapter / f"{s['id']}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(done, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    return cost


def run_session(chapter: str, run: str, *, agent: tuple[str, int], environment_id: str, resources: list[dict],
                text: str, budget_usd: float, title: str, timeout_s: float = 900) -> dict:
    """One hosted session from start to finish: guard, create with a budget, wait, record."""
    guard_paid("claude", chapter, budget_usd)
    s = sdk().beta.sessions.create(
        agent={"type": "agent", "id": agent[0], "version": agent[1]}, environment_id=environment_id, title=title,
        resources=resources, budget={"type": "limit", "max_list_cost": {"amount": str(round(budget_usd * 100)),
                                                                       "currency": "USD"}},
        initial_events=[{"type": "user.message", "content": [{"type": "text", "text": text}]}])
    done = wait(s.id, timeout_s=timeout_s)
    done["cost"] = record(chapter, run, done)
    return done


def saved_sessions(chapter: str) -> list[dict]:
    """Every session recorded for a chapter, oldest first, read from disk (no call to the service)."""
    out = [json.loads(p.read_text(encoding="utf-8")) for p in (HOSTED / chapter).glob("sesn_*.json")]
    return sorted(out, key=lambda d: d["session"]["created_at"])


def tool_calls(done: dict) -> list[dict]:
    """The agent's tool calls in a saved session, in order, with their inputs."""
    return [{"name": e.get("name"), "input": e.get("input")} for e in done["events"] if e.get("type") == "agent.tool_use"]


def final_text(done: dict) -> str:
    msgs = [e for e in done["events"] if e.get("type") == "agent.message"]
    if not msgs:
        return ""
    return "".join(b.get("text", "") for b in msgs[-1].get("content") or [] if b.get("type") == "text")


def saved_path(chapter: str, session_id: str) -> Path:
    return HOSTED / chapter / f"{session_id}.json"
