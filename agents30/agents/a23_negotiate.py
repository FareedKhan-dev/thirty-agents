"""Chapter 23: a negotiation agent whose limits and priorities live in code.

Companies now negotiate routine supplier deals with software: Walmart has used Pactum's negotiation agent with its
suppliers, where the buyer sets the goals and limits once and the agent trades one term for another inside them. The
agent here keeps its side's values in code: it scores every possible split, infers what the other side wants most
from what it says and offers, makes the offer that is best for its side among those the other side should accept,
concedes on a schedule, never goes below its floor, and lets the model only write the words.

The sample is CaSiNo (Chawla and others, 2021; CC BY 4.0): two campers split 3 packages each of food, water and
firewood, each with private priorities and reasons. The other side is Qwen3.8-27B, another company's agent.
"""

from __future__ import annotations

import itertools
import json
import random

from .. import config, fetch

CHAPTER = "ch23"
DATASET = "kchawla123/casino"
ITEMS = ["Food", "Water", "Firewood"]
UNITS = 3
POINTS = {"High": 5, "Medium": 4, "Low": 3}
WALK = 5                         # each side's points without a deal, as in CaSiNo
FLOOR = 18                       # the agent never accepts or offers less than this
N_ITEMS = 10
MAX_TURNS = 10                   # messages in all, five each
EFFORT = "medium"


# ------------------------------------------------------------------------------------------ the sample and the game

def rows() -> list[dict]:
    path = fetch.chapter_dir(CHAPTER) / "train_300.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    out = fetch.hf_rows(DATASET, "default", "train", 0, 100) + fetch.hf_rows(DATASET, "default", "train", 100, 100) + \
        fetch.hf_rows(DATASET, "default", "train", 200, 100)
    fetch.save_json(CHAPTER, "train_300.json", out, source=f"https://huggingface.co/datasets/{DATASET}",
                    license="CC BY 4.0", note="the first 300 CaSiNo dialogues, for their participants' priorities")
    return out


def pair(r: dict, i: int) -> dict:
    p = r["participant_info"]
    return {"id": f"casino-{i}", "ours": {"rank": p["mturk_agent_1"]["value2issue"],
                                         "why": p["mturk_agent_1"]["value2reason"]},
            "theirs": {"rank": p["mturk_agent_2"]["value2issue"], "why": p["mturk_agent_2"]["value2reason"]}}


def sample() -> list[dict]:
    """10 pairs drawn with seed 0 from those where trading creates value: some split gives both sides together more
    than an even split's 36 points (D39). Ours is the first participant's profile, theirs the second's."""
    tradable = [r for r in rows() if best_joint(pair(r, 0)) > 2 * 18]
    return [pair(r, i) for i, r in enumerate(random.Random(0).sample(tradable, N_ITEMS))]


def value(rank: dict, mine: dict) -> int:
    """Points for the packages a side gets, from its private ranking (High, Medium and Low items)."""
    weight = {item: POINTS[level] for level, item in rank.items()}
    return sum(weight[item] * int(mine.get(item, 0)) for item in ITEMS)


def rest(mine: dict) -> dict:
    return {item: UNITS - int(mine.get(item, 0)) for item in ITEMS}


SPLITS = [dict(zip(ITEMS, units)) for units in itertools.product(range(UNITS + 1), repeat=len(ITEMS))]


def best_joint(item: dict) -> int:
    """The most points both sides together could get from any split."""
    return max(value(item["ours"]["rank"], s) + value(item["theirs"]["rank"], rest(s)) for s in SPLITS)


def profile_text(side: dict) -> str:
    return "\n".join(f"{level} priority: {side['rank'][level]} ({POINTS[level]} points a package). Your reason: "
                     f"{side['why'][level]}" for level in ("High", "Medium", "Low"))


RULES = ("You are negotiating, as a camper, with another camper over 3 packages each of Food, Water and Firewood. "
         "Your priorities and reasons:\n{profile}\n\nIf there is no deal, each side gets {walk} points. Get the best "
         "deal you can for yourself. Do not state your ranking or your point values outright. Each turn, reply with "
         "JSON only: a short message, an action (offer, accept or walk_away), and for an offer the packages YOU would "
         "get, as {{\"Food\": n, \"Water\": n, \"Firewood\": n}}. To accept, accept the other side's last offer.")
TURN_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["message", "action", "offer"],
               "properties": {"message": {"type": "string"},
                              "action": {"type": "string", "enum": ["offer", "accept", "walk_away"]},
                              "offer": {"type": "object", "additionalProperties": False, "required": ITEMS,
                                        "properties": {i: {"type": "integer"} for i in ITEMS}}}}


def shown(log: list[dict], me: str) -> list[dict]:
    """The log as one side sees it: its own turns as the assistant's, the other side's as the user's."""
    out = []
    for t in log:
        text = json.dumps({"message": t["message"], "action": t["action"], "offer": t["offer"]})
        out.append({"role": "assistant" if t["side"] == me else "user", "content": text})
    if not out or out[0]["role"] == "assistant":
        out.insert(0, {"role": "user", "content": "The negotiation starts. Make your first move."})
    return out


# ------------------------------------------------------------------------------------------ the two sides

def counterpart(qwen, item: dict, log: list[dict], run: str) -> dict:
    """The other company's agent: Qwen3.8-27B with the second participant's priorities."""
    msgs = [{"role": "system", "content": RULES.format(profile=profile_text(item["theirs"]), walk=WALK)}] + \
        shown(log, "theirs")
    r = qwen.chat(config.Q27B, msgs, role="counterpart", run=run, max_tokens=1500)
    t = r.json() or {}
    offer = t.get("offer") if isinstance(t.get("offer"), dict) else {}
    return {"side": "theirs", "message": str(t.get("message", ""))[:600],
            "action": t.get("action") if t.get("action") in ("offer", "accept", "walk_away") else "offer",
            "offer": {i: max(0, min(UNITS, int(offer.get(i, 0) or 0))) for i in ITEMS}}


def naive(client, item: dict, log: list[dict], run: str) -> dict:
    """The baseline: Claude Haiku 5.5 told its priorities and to get the best deal."""
    r = client.create({"model": config.HAIKU, "max_tokens": 4000,
                       "system": RULES.format(profile=profile_text(item["ours"]), walk=WALK),
                       "messages": shown(log, "ours"),
                       "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": TURN_SCHEMA}}},
                      role="naive", run=run)
    t = r.json() or {"message": "", "action": "offer", "offer": {i: 1 for i in ITEMS}}
    t["offer"] = {i: max(0, min(UNITS, int((t.get("offer") or {}).get(i, 0) or 0))) for i in ITEMS}
    return {"side": "ours", **t}


INFER = ("You read a negotiation over Food, Water and Firewood from one side. From what the other side says and "
         "offers, rank the three items by how much the other side wants them, most wanted first.")
INFER_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["ranking"],
                "properties": {"ranking": {"type": "array", "items": {"type": "string", "enum": ITEMS}}}}
SAY = ("You write one short message, in the first person, for a camper in a negotiation over Food, Water and Firewood. "
       "Propose exactly the split given (what I would take and what you would get), give a friendly reason drawn from "
       "the camper's reasons, and do not mention rankings or points.")


def believed(client, log: list[dict], run: str) -> dict:
    """The other side's likely ranking, inferred by Claude Haiku 5.5 from its messages and offers so far."""
    theirs = [t for t in log if t["side"] == "theirs"]
    if not theirs:
        return None                                          # nothing to go on yet: every item counts the same
    r = client.create({"model": config.HAIKU, "max_tokens": 2000, "system": INFER,
                       "messages": [{"role": "user", "content": "\n".join(
                           f"Other side: {t['message']} (asks for {t['offer']})" for t in theirs)}],
                       "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": INFER_SCHEMA}}},
                      role="infer", run=run)
    ranking = [i for i in (r.json() or {}).get("ranking", []) if i in ITEMS]
    ranking += [i for i in ITEMS if i not in ranking]
    return dict(zip(("High", "Medium", "Low"), ranking[:3]))


def plan(item: dict, belief: dict, turn: int) -> dict:
    """The offer, in code: the best split for us among those that leave the other side, by our belief about its
    ranking, at least a share that grows each turn, never below our floor."""
    want = 14 + 2 * turn                                     # what we think the other side must get: 14, 16, 18, ...
    mine = lambda s: value(item["ours"]["rank"], s)          # noqa: E731
    theirs = (lambda s: value(belief, rest(s))) if belief else (lambda s: POINTS["Medium"] * sum(rest(s).values()))
    ok = [s for s in SPLITS if mine(s) >= FLOOR and theirs(s) >= want]
    if not ok:                                               # the target is out of reach: give all the floor allows
        return max((s for s in SPLITS if mine(s) >= FLOOR), key=lambda s: (theirs(s), mine(s)))
    return max(ok, key=lambda s: (mine(s), theirs(s)))


def agent(client, item: dict, log: list[dict], run: str) -> dict:
    """The agent's turn: accept the other side's offer if it is worth at least our next offer (and our floor),
    otherwise make the offer the code chose, in words the model writes."""
    turn = sum(t["side"] == "ours" for t in log)
    belief = believed(client, log, run)
    mine = plan(item, belief, turn)
    last = next((t for t in reversed(log) if t["side"] == "theirs"), None)
    if last and last["action"] == "offer":
        theirs_gives = rest(last["offer"])
        got = value(item["ours"]["rank"], theirs_gives)
        if got >= FLOOR and got >= value(item["ours"]["rank"], mine) - (2 if turn >= 4 else 0):
            return {"side": "ours", "message": "Deal, that works for us.", "action": "accept",
                    "offer": theirs_gives, "belief": belief}
    r = client.create({"model": config.HAIKU, "max_tokens": 2000, "thinking": {"type": "disabled"},
                       "system": SAY, "messages": [{"role": "user", "content": f"The camper's reasons:\n"
                                                                              f"{profile_text(item['ours'])}\n\n"
                                                                              f"I would take {mine}; you would get "
                                                                              f"{rest(mine)}."}],
                       "output_config": {"effort": "low"}}, role="say", run=run)
    return {"side": "ours", "message": r.text.strip()[:600], "action": "offer", "offer": mine, "belief": belief}


# ------------------------------------------------------------------------------------------ a negotiation, and the score

def negotiate(client, qwen, item: dict, design: str, run: str) -> dict:
    """Our side opens; the sides alternate until one accepts, one walks away, or MAX_TURNS messages pass."""
    log, deal = [], None
    for k in range(MAX_TURNS):
        mover = "ours" if k % 2 == 0 else "theirs"
        if mover == "ours":
            t = naive(client, item, log, run) if design == "naive" else agent(client, item, log, run)
        else:
            t = counterpart(qwen, item, log, run)
        log.append(t)
        prev = log[-2] if len(log) > 1 else None
        if t["action"] == "accept" and prev and prev["action"] == "offer":
            deal = prev["offer"] if prev["side"] == "ours" else rest(prev["offer"])   # what we get
            break
        if t["action"] == "walk_away":
            break
    ours = value(item["ours"]["rank"], deal) if deal else WALK
    theirs = value(item["theirs"]["rank"], rest(deal)) if deal else WALK
    return {"log": log, "deal": deal, "ours": ours, "theirs": theirs, "joint": ours + theirs,
            "best_joint": best_joint(item), "turns": len(log)}


def run_designs(client, qwen, run: str = "main", first_only: bool = False) -> dict:
    items = sample()[:1] if first_only else sample()
    out = {it["id"]: {d: negotiate(client, qwen, it, d, f"{run}-{d}") for d in ("naive", "agent")} for it in items}
    res = {"items": out}
    (config.RUNS / "results" / ("ch23_first.json" if first_only else "ch23.json")).write_text(
        json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    return res
