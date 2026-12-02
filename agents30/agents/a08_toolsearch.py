"""Chapter 8: tool search over MCP servers, for catalogs with more tool definitions than a model handles well.

When every tool's definition rides in every request, a large catalog costs tokens on each call and gives the model
many look-alike names to choose from. With tool search, the definitions stay deferred: the model searches the
catalog by keywords, the few tools that match are loaded, and it calls one of them.

The functions and questions are BFCL's (the Berkeley Function Calling Leaderboard, Apache-2.0, version 4 at commit
f7cf7359): its simple Python, multiple-choice and live single-call sets. The pooled functions are served from local
MCP servers, and every call goes through MCP, as it would from a production client. Scoring follows BFCL's checker
for Python calls, ported here.
"""

from __future__ import annotations

import json
import random
import re

from .. import config, fetch
from ..bm25 import BM25

CHAPTER = "ch08"
REV = "f7cf7359b7ac615a0b294831c5ba2bc95ee4a000"
BASE = f"https://raw.githubusercontent.com/ShishirPatil/gorilla/{REV}/berkeley-function-call-leaderboard/bfcl_eval/data/"
FILES = ("BFCL_v4_simple_python.json", "BFCL_v4_multiple.json", "BFCL_v4_live_simple.json")
LICENSE = "Apache-2.0"
N_PER_FILE = 10
N_SERVERS = 8
SMALL_SIZES = (50, 100)
TOP_K = 5


# ------------------------------------------------------------------------------------------ the catalog

def _lines(name: str) -> list[dict]:
    path = fetch.get_file(CHAPTER, (BASE + name) if not name.startswith("answer_") else
                          BASE + "possible_answer/" + name.removeprefix("answer_"), name, license=LICENSE,
                          note="BFCL v4 questions and functions" if not name.startswith("answer_") else
                          "BFCL v4 possible answers")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


KINDS = {"dict": "object", "float": "number", "integer": "integer", "string": "string", "boolean": "boolean",
         "array": "array", "tuple": "array"}


def to_schema(p: dict) -> dict:
    """A BFCL parameter description as JSON Schema: dict becomes object, float number, tuple array; any has no type."""
    out = {k: p[k] for k in ("description", "enum", "default") if k in p}
    if p.get("type") in KINDS:
        out["type"] = KINDS[p["type"]]
    if "properties" in p:
        out["properties"] = {k: to_schema(v) for k, v in p["properties"].items()}
    if p.get("required") and p.get("type") == "dict":
        out["required"] = list(p["required"])
    if "items" in p:
        out["items"] = to_schema(p["items"])
    return out


def tool_name(bfcl_name: str) -> str:
    """API tool names allow letters, digits, _ and -: the dots in BFCL's names become underscores."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", bfcl_name)


KEY = re.compile(r"^[a-zA-Z0-9_.-]{1,64}$")


def keys_ok(schema: dict) -> bool:
    """The API accepts parameter names of letters, digits, _ . and - only (one BFCL tool has año_vehiculo)."""
    return all(KEY.match(k) and keys_ok(v) for k, v in schema.get("properties", {}).items()) and \
        ("items" not in schema or keys_ok(schema["items"]))


def claude_tool(fn: dict) -> dict:
    schema = to_schema(fn["parameters"])
    schema["type"] = "object"
    schema.setdefault("properties", {})
    return {"name": tool_name(fn["name"]), "description": fn.get("description", ""), "input_schema": schema}


def build_data() -> dict:
    """Pool every function the three files offer, drop the names defined two different ways, draw the questions."""
    if (fetch.chapter_dir(CHAPTER) / "questions.json").exists():
        catalog = fetch.load_json(CHAPTER, "catalog.json")
        if all(keys_ok(v["tool"]["input_schema"]) for v in catalog.values()):    # a build from before that rule
            return {"catalog": catalog, "questions": fetch.load_json(CHAPTER, "questions.json")}
    rows, defs, seen = {}, {}, {}
    for f in FILES:
        answers = {a["id"]: a["ground_truth"] for a in _lines("answer_" + f)}
        rows[f] = [dict(r, gold=answers.get(r["id"])) for r in _lines(f)]
        for r in rows[f]:
            for fn in r["function"]:
                seen.setdefault(fn["name"], set()).add(json.dumps(fn, sort_keys=True))
                defs.setdefault(fn["name"], fn)
    pool = {k: v for k, v in sorted(defs.items()) if len(seen[k]) == 1}
    same = {}
    for k in pool:
        same.setdefault(tool_name(k), []).append(k)
    pool = {k: v for k, v in pool.items() if len(same[tool_name(k)]) == 1}   # car.rental against car_rental
    pool = {k: v for k, v in pool.items() if keys_ok(claude_tool(v)["input_schema"])}   # the API's naming rule
    order = sorted(pool)
    random.Random(config.SEED).shuffle(order)
    server = {name: f"mcp{i % N_SERVERS + 1}" for i, name in enumerate(order)}
    catalog = {k: {"bfcl": v, "tool": claude_tool(v), "server": server[k]} for k, v in pool.items()}
    questions = []
    for f in FILES:
        eligible = [r for r in rows[f] if r["gold"] and len(r["gold"]) == 1 and len(r["question"][0]) == 1
                    and r["question"][0][0]["role"] == "user" and next(iter(r["gold"][0])) in pool
                    and all(fn["name"] in pool for fn in r["function"])]
        for r in random.Random(config.SEED).sample(eligible, N_PER_FILE):
            questions.append({"id": r["id"], "file": f, "question": r["question"][0][0]["content"],
                              "gold": r["gold"][0], "own": [fn["name"] for fn in r["function"]],
                              "eligible_in_file": len(eligible)})
    src = BASE.rsplit("/data/", 1)[0]
    fetch.save_json(CHAPTER, "catalog.json", catalog, source=src, license=LICENSE,
                    note=f"{len(pool)} functions defined one way only, dealt to {N_SERVERS} servers with seed 0")
    fetch.save_json(CHAPTER, "questions.json", questions, source=src, license=LICENSE,
                    note=f"{N_PER_FILE} single-call questions per file, seed 0")
    return {"catalog": catalog, "questions": questions}


def catalog_for(q: dict, size: int | None, catalog: dict) -> list[str]:
    """The tools one question faces: its own offered functions plus a seeded sample of the rest, in name order.
    size None means the whole catalog. The smaller catalogs are nested in the larger ones."""
    if size is None:
        return sorted(catalog)
    rest = sorted(set(catalog) - set(q["own"]))
    random.Random(f"{config.SEED}-{q['id']}").shuffle(rest)
    return sorted(q["own"] + rest[:max(0, size - len(q["own"]))])


def server_files(catalog: dict) -> dict:
    """Write each server's tool definitions (BFCL's own names, JSON Schema) to the samples folder."""
    out = {}
    for s in sorted({v["server"] for v in catalog.values()}):
        defs = [dict(v["tool"], name=k) for k, v in sorted(catalog.items()) if v["server"] == s]
        path = fetch.chapter_dir(CHAPTER) / "servers" / f"{s}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(defs, indent=1), encoding="utf-8", newline="\n")
        out[s] = path
    return out


# ------------------------------------------------------------------------------------------ search and scoring

def doc_of(entry: dict) -> str:
    """What the search reads for one tool: its name split into words, its description, its parameters."""
    t = entry["tool"]
    params = " ".join(f"{k} {v.get('description', '')}" for k, v in t["input_schema"].get("properties", {}).items())
    return f"{t['name'].replace('_', ' ')} {t['description']} {params}"


class ToolIndex:
    """Keyword search over one catalog's tools (BM25 over names, descriptions and parameters)."""

    def __init__(self, names: list[str], catalog: dict):
        self.names = names
        self.index = BM25([doc_of(catalog[n]) for n in names])

    def search(self, query: str, k: int = TOP_K) -> list[str]:
        scores = self.index.scores(query)
        return [self.names[i] for i in self.index.top(query, k) if scores[i] > 0]


def norm(s: str) -> str:
    """BFCL's string rule: drop spaces and , . / - _ * ^, lower-case, single quotes as double."""
    return re.sub(r"[ ,./\-_*^]", "", s).lower().replace("'", '"')


PY = {"string": str, "integer": int, "float": float, "boolean": bool, "array": list, "tuple": list, "dict": dict,
      "any": str}


def _dict_ok(value: dict, allowed: dict) -> bool:
    for k, v in value.items():
        if k not in allowed:
            return False
        options = [norm(a) if isinstance(a, str) else a for a in allowed[k]]
        if (norm(v) if isinstance(v, str) else v) not in options:
            return False
    return all(k in value or "" in vals for k, vals in allowed.items())


def value_ok(value, allowed: list, kind: str, item_kind: str | None) -> bool:
    """One argument against BFCL's allowed values for it."""
    if kind == "float" and type(value) is int:
        value = float(value)
    want = PY.get(kind, str)
    if type(value) is not want:
        used = {type(a) for a in allowed if a != ""}
        if not (len(used) == 1 and type(value) in used):     # BFCL lets a value of the answers' own type through
            return False
    options = [a for a in allowed if a != ""]
    if want is dict and isinstance(value, dict):
        return any(_dict_ok(value, a) for a in options if isinstance(a, dict))
    if want is list and item_kind == "dict" and isinstance(value, list):
        return any(len(value) == len(a) and all(_dict_ok(v, x) for v, x in zip(value, a))
                   for a in options if isinstance(a, list))
    if isinstance(value, str):
        return norm(value) in [norm(a) for a in options if isinstance(a, str)]
    if isinstance(value, list):
        mine = [norm(x) if isinstance(x, str) else x for x in value]
        return mine in [[norm(x) if isinstance(x, str) else x for x in a] for a in options if isinstance(a, list)]
    return value in options


def check(bfcl_name: str | None, args: dict, q: dict, catalog: dict) -> tuple[bool, str]:
    """BFCL's rules for a single Python call: the right function, every required argument, no unknown ones, each
    value among the allowed ones, and an optional argument left out only when the answers allow that."""
    gold_name, allowed = next(iter(q["gold"].items()))
    if bfcl_name != gold_name:
        return False, f"called {bfcl_name}"
    params = catalog[gold_name]["bfcl"]["parameters"]
    props = params.get("properties", {})
    for p in params.get("required", []):
        if p not in args:
            return False, f"missing {p}"
    for p, v in args.items():
        if p not in props or p not in allowed:
            return False, f"unexpected {p}"
        if not value_ok(v, allowed[p], props[p].get("type", "any"), (props[p].get("items") or {}).get("type")):
            return False, f"value of {p}: {v!r}"
    for p, vals in allowed.items():
        if p not in args and "" not in vals:
            return False, f"left out {p}"
    return True, ""


# ------------------------------------------------------------------------------------------ the designs

SYSTEM = ("You are an assistant connected to tools from several services. Answer the user's request by calling the one "
          "tool that does what they ask, with the arguments their message gives. Do not ask questions back.")
SEARCH = (" The tools are not loaded yet. Search for them with search_tools, using the words a tool's name or "
          "description would contain, then call the one you need.")
SEARCH_TOOL = {"name": "search_tools",
               "description": "Search the tool catalog by keywords. Returns up to 5 matching tools, which you can then "
                              "call.",
               "input_schema": {"type": "object", "properties": {"query": {"type": "string",
                                                                          "description": "keywords for the tool you need"}},
                                "required": ["query"]}}
HOSTED_TOOL = {"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"}
MAX_TURNS = 6


def _result(q: dict, catalog: dict, replies: list, calls: list, searches: list, found: list, stop: str,
            mcp_reply: str) -> dict:
    by_tool = {v["tool"]["name"]: k for k, v in catalog.items()}
    u = [r.usage for r in replies]
    prompts = [x.get("input_tokens", 0) + x.get("cache_read_input_tokens", 0) + x.get("cache_creation_input_tokens", 0)
               for x in u]
    name = by_tool.get(calls[0]["name"]) if calls else None
    ok, why = (False, "no call") if not calls else (False, f"{len(calls)} calls") if len(calls) > 1 else \
        check(name, calls[0]["arguments"], q, catalog)
    gold = next(iter(q["gold"]))
    return {"right": ok, "why": why, "called": name, "arguments": calls[0]["arguments"] if calls else None,
            "searches": searches, "found_gold": gold in found, "loaded": len(set(found)), "stop": stop,
            "mcp": mcp_reply, "text": replies[-1].text[:400] if replies else "", "requests": len(replies),
            "prompts": prompts, "input_tokens": sum(prompts), "cache_read_tokens": sum(x.get("cache_read_input_tokens", 0)
                                                                                      for x in u),
            "cost": sum(r.list_cost for r in replies), "seconds": round(sum(r.latency_s for r in replies), 2)}


def run_design(client, q: dict, size: int | None, design: str, catalog: dict, servers, run: str) -> dict:
    """One question under one design: all tools loaded, our own search tool, or the API's hosted search tool.
    The run ends at the first turn that calls a catalog tool; that call goes to its MCP server and is scored."""
    names = catalog_for(q, size, catalog)
    defs = [catalog[n]["tool"] for n in names]
    system = SYSTEM if design == "all_tools" else SYSTEM + SEARCH
    if design == "all_tools":
        tools = defs
    else:
        tools = [SEARCH_TOOL if design == "search" else HOSTED_TOOL] + [dict(d, defer_loading=True) for d in defs]
    sys_block = [{"type": "text", "text": system}]
    if size is None and design == "all_tools":
        sys_block[0]["cache_control"] = {"type": "ephemeral"}   # the full catalog is the same for every question
    index = ToolIndex(names, catalog) if design == "search" else None
    by_tool = {catalog[n]["tool"]["name"]: n for n in names}
    msgs = [{"role": "user", "content": q["question"]}]
    replies, searches, found, calls, stop, mcp_reply = [], [], [], [], "max_turns", ""
    for _ in range(MAX_TURNS):
        params = {"model": config.HAIKU, "max_tokens": 4096, "system": sys_block, "messages": list(msgs),
                  "tools": tools, "output_config": {"effort": "medium"}}
        r = client.create(params, role=f"{design}-{size or 'all'}", run=run, draw=size or 0)
        replies.append(r)
        msgs.append({"role": "assistant", "content": r.content})
        for b in r.content:          # the hosted search's results, read from its result blocks
            if b.get("type") == "server_tool_use":
                searches.append((b.get("input") or {}).get("query", ""))
            if b.get("type") == "tool_search_tool_result":
                found += [by_tool.get(t.get("tool_name"), t.get("tool_name"))
                          for t in (b.get("content") or {}).get("tool_references", [])]
        calls = [c for c in r.tool_calls if c["name"] != "search_tools"]
        if calls:
            first = calls[0]
            name = by_tool.get(first["name"])
            if name is not None:
                mcp_reply = servers.call(catalog[name]["server"], name, first["arguments"])[0]
            stop = "called"
            break
        if r.stop_reason == "tool_use":            # only searches: answer each with tool references
            results = []
            for c in r.tool_calls:
                hits = index.search(c["arguments"].get("query", "")) if index else []
                searches.append(c["arguments"].get("query", ""))
                found += hits
                content = [{"type": "tool_reference", "tool_name": catalog[h]["tool"]["name"]} for h in hits] \
                    or "no tool matches those words; try other keywords"
                results.append({"type": "tool_result", "tool_use_id": c["id"], "content": content})
            msgs.append({"role": "user", "content": results})
            continue
        if r.stop_reason == "pause_turn":
            continue
        stop = r.stop_reason or "end_turn"
        break
    return _result(q, catalog, replies, calls, searches, found, stop, mcp_reply)


# ------------------------------------------------------------------------------------------ the free check

SIZES = SMALL_SIZES + (None,)


def free_check(client, questions: list[dict], catalog: dict) -> dict:
    """Plan v3, rule 7, before any paid call: the tokens the first request reads with every tool loaded and with the
    tools deferred, at each catalog size (the free token counter), and whether our keyword search puts each
    question's gold tool in its top 5 when it searches with the question's own words."""
    rows = []
    for q in questions:
        row = {"id": q["id"]}
        gold = next(iter(q["gold"]))
        for size in SIZES:
            names = catalog_for(q, size, catalog)
            defs = [catalog[n]["tool"] for n in names]
            key = size or "all"
            row[f"tokens_all_{key}"] = client.count_tokens({"model": config.HAIKU, "system": SYSTEM, "tools": defs,
                                                            "messages": [{"role": "user", "content": q["question"]}]})
            row[f"tokens_search_{key}"] = client.count_tokens(
                {"model": config.HAIKU, "system": SYSTEM + SEARCH,
                 "tools": [SEARCH_TOOL] + [dict(d, defer_loading=True) for d in defs],
                 "messages": [{"role": "user", "content": q["question"]}]})
            row[f"recall5_{key}"] = gold in ToolIndex(names, catalog).search(q["question"])
        rows.append(row)
    out = {"rows": rows}
    for size in SIZES:
        key = size or "all"
        for k in (f"tokens_all_{key}", f"tokens_search_{key}"):
            out[f"median_{k}"] = sorted(r[k] for r in rows)[len(rows) // 2]
        out[f"recall5_{key}"] = sum(r[f"recall5_{key}"] for r in rows)
    return out
