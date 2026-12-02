"""Chapter 21: specialists that hand a live conversation to one another when the customer's issue changes.

A support line has written procedures per kind of issue. One agent can hold every procedure at once; specialists each
hold one, and when the customer raises a second issue, the owner hands the conversation, with a note of what is
already done, to the specialist for the new issue. The question is which picks the right next action more often.

The sample is ABCD (Chen and others, NAACL 2021; MIT): customer-service conversations with gold agent actions and a
written guideline per flow. Each test item joins two real conversations from different flows into one, with the second
customer's identity replaced by the first's, so the issue changes mid-conversation. Scored turn by turn: at every gold
action, given the conversation so far, the design names the next action and its values.
"""

from __future__ import annotations

import gzip
import json
import random
from concurrent.futures import ThreadPoolExecutor

from .. import config, fetch

CHAPTER = "ch21"
N_ITEMS = 5
EFFORT = "medium"
PERSONAL = ("customer_name", "email", "username", "phone")


def _load(name: str):
    return json.loads((fetch.chapter_dir(CHAPTER) / name).read_text(encoding="utf-8"))


def flows() -> list[str]:
    return _load("ontology.json")["intents"]["flows"]


def actions() -> list[str]:
    acts = _load("ontology.json")["actions"]
    return sorted({a for group in acts.values() for a in group}) if isinstance(acts, dict) else sorted(acts)


def guideline(flow: str) -> str:
    """One flow's written procedure, as text: its subflows and the steps of each."""
    g = _load("guidelines.json")
    name = {f.lower().replace(" ", "_").replace("-", "_"): f for f in g}[flow]
    lines = [f"Flow: {name} ({g[name].get('description', '')})"]
    for sub, body in g[name].get("subflows", {}).items():
        lines.append(f"  Subflow {sub}:")
        for step in body.get("actions", []):
            lines.append(f"    [{step.get('button')}] {step.get('text', '')} " + " ".join(step.get("subtext", [])))
    return "\n".join(lines)


def _turns(c: dict, swap: dict) -> list[dict]:
    out = []
    for (speaker, text), d in zip(c["original"], c["delexed"]):
        for old, new in swap.items():
            text = text.replace(old, new)
        turn = {"speaker": speaker, "text": text, "flow": c["scenario"]["flow"]}
        if speaker == "action" and d["targets"][1] == "take_action":
            vals = [str(v) for v in d["targets"][3]]
            for old, new in swap.items():
                vals = [v.replace(old, new) for v in vals]
            turn["gold"] = {"action": d["targets"][2], "values": vals}
        out.append(turn)
    return out


def sample() -> list[dict]:
    """5 test items, each two test conversations of different flows joined, the second customer's name, email,
    username and phone replaced by the first's (D45). Drawn with seed 0 from conversations with 2 or more actions."""
    path = fetch.chapter_dir(CHAPTER) / "joined_sample.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    data = json.load(gzip.open(fetch.chapter_dir(CHAPTER) / "abcd_v1.1.json.gz", "rt", encoding="utf-8"))["test"]
    ok = [c for c in data if sum(d["speaker"] == "action" and d["targets"][1] == "take_action"
                                 for d in c["delexed"]) >= 2]
    rng, items = random.Random(0), []
    while len(items) < N_ITEMS:
        a, b = rng.sample(ok, 2)
        if a["scenario"]["flow"] == b["scenario"]["flow"]:
            continue
        pa, pb = a["scenario"]["personal"], b["scenario"]["personal"]
        swap = {str(pb[k]): str(pa[k]) for k in PERSONAL if pb.get(k) and pa.get(k)}
        swap.update({str(pb[k]).title(): str(pa[k]).title() for k in ("customer_name",) if pb.get(k) and pa.get(k)})
        items.append({"id": f"joined-{len(items) + 1}", "convos": [a["convo_id"], b["convo_id"]],
                      "flows": [a["scenario"]["flow"], b["scenario"]["flow"]],
                      "turns": _turns(a, {}) + _turns(b, swap)})
    fetch.save_json(CHAPTER, "joined_sample.json", items, source="https://github.com/asappresearch/abcd",
                    license="MIT", note="5 joined test conversations (seed 0), built from abcd_v1.1.json.gz")
    return items


def history(turns: list[dict]) -> str:
    return "\n".join(f"[{t['speaker']}] {t['text']}" for t in turns)


def act_schema() -> dict:
    return {"type": "object", "additionalProperties": False, "required": ["action", "values"],
            "properties": {"action": {"type": "string", "enum": actions()},
                           "values": {"type": "array", "items": {"type": "string"}}}}


AGENT = ("You are a customer-service agent for an online clothing store. Follow the written procedures below. Given "
         "the conversation so far, name the next action you take in the store's system and its values, exactly as "
         "the procedure's buttons expect them (names, emails, order IDs and so on, taken from the conversation).")


def one_agent(client, turns: list[dict], run: str) -> dict:
    """The baseline: one agent holding every flow's procedure, reading the whole conversation."""
    book = "\n\n".join(guideline(f) for f in flows())
    r = client.create({"model": config.HAIKU, "max_tokens": 3000, "system": [
        {"type": "text", "text": AGENT + "\n\n" + book, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": "Conversation so far:\n" + history(turns)}],
        "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": act_schema()}}},
        role="one", run=run)
    return {**(r.json() or {"action": "", "values": []}), "usd": r.list_cost}


TRIAGE = ("You route a customer-service conversation. Name the flow of the issue the customer is talking about now, "
          "from the latest turns; it may differ from the issue at the start.")


def triage(client, turns: list[dict], run: str) -> str:
    r = client.create({"model": config.HAIKU, "max_tokens": 1000, "thinking": {"type": "disabled"}, "system": TRIAGE,
                       "messages": [{"role": "user", "content": "Conversation:\n" + history(turns[-12:])}],
                       "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": {
                           "type": "object", "additionalProperties": False, "required": ["flow"],
                           "properties": {"flow": {"type": "string", "enum": flows()}}}}}},
                      role="triage", run=run)
    return (r.json() or {}).get("flow", "")


def specialist(client, flow: str, note: str, recent: list[dict], run: str) -> dict:
    """The owner for one flow: only its procedure, the handoff note, and the turns since it took over."""
    r = client.create({"model": config.HAIKU, "max_tokens": 3000, "system": [
        {"type": "text", "text": AGENT + "\n\n" + guideline(flow), "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": f"Handoff note: {note or 'none, you started this conversation'}\n\n"
                                                 f"Conversation since you took over:\n{history(recent)}"}],
        "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": act_schema()}}},
        role="specialist", run=run)
    return {**(r.json() or {"action": "", "values": []}), "usd": r.list_cost}


def handoffs(client, turns: list[dict], state: dict, run: str) -> dict:
    """The agent: triage names the current flow; if it differs from the owner's, ownership moves with a note of every
    action already taken; the owner sees its procedure, the note and the turns since it took over."""
    flow = triage(client, turns, run)
    if flow != state.get("owner"):
        done = [t for t in turns if t["speaker"] == "action"]
        moved = "owner" in state                        # the first owner takes over from nobody
        state.update(owner=flow, since=len(turns), note="; ".join(t["text"] for t in done),
                     switches=state.get("switches", 0) + moved)
    recent = turns[max(0, state["since"] - 6):]
    return {**specialist(client, flow, state["note"], recent, run), "flow": flow}


def same(pred: dict, gold: dict) -> tuple[bool, bool]:
    """(right action, right action and values), values compared as lower-case sets."""
    a = pred.get("action") == gold["action"]
    v = {str(x).strip().lower() for x in pred.get("values") or []} == {x.strip().lower() for x in gold["values"]}
    return a, a and v


def score_item(client, item: dict, run: str) -> dict:
    out = {"one": [], "handoffs": [], "switches": 0}
    state = {}
    for k, t in enumerate(item["turns"]):
        if "gold" not in t:
            continue
        seen = item["turns"][:k]
        o = one_agent(client, seen, f"{run}-one")
        h = handoffs(client, seen, state, f"{run}-handoffs")
        for d, p in (("one", o), ("handoffs", h)):
            ra, rv = same(p, t["gold"])
            out[d].append({"turn": k, "issue": t["flow"], "gold": t["gold"], "pred": {"action": p.get("action"),
                           "values": p.get("values")}, "action_ok": ra, "full_ok": rv, "usd": p["usd"],
                           **({"flow": p["flow"]} if d == "handoffs" else {})})
    out["switches"] = state.get("switches", 0)
    return out


def run_designs(client, run: str = "main") -> dict:
    items = sample()
    with ThreadPoolExecutor(max_workers=5) as pool:
        done = list(pool.map(lambda it: score_item(client, it, run), items))
    res = {"items": {it["id"]: {"flows": it["flows"], **r} for it, r in zip(items, done)}}
    (config.RUNS / "results" / "ch21.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8",
                                                       newline="\n")
    return res
