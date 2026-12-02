"""Chapter 19: wide research, the same facts gathered for many entities, one isolated worker per entity.

One agent working down a long list keeps every page it has read in one context, and late rows get less care. A wide
research team gives each entity its own worker with a clean context; code assembles the typed rows into one table,
and every cell carries a quote that must appear on the page it came from.

The list is the Nobel Prize in Physics laureates of 2020 to 2024, from Wikidata (CC0), which also gives the gold
date and place of birth. Each person's English Wikipedia article (CC BY-SA 4.0) is saved at a pinned revision and
read locally, so every run replays.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from .. import config, fetch

CHAPTER = "ch19"
YEARS = (2020, 2024)
PAGE_CHARS = 30_000         # each page as the tools return it: its first 30,000 characters
EFFORT = "medium"
MAX_SINGLE = 30             # model requests for the one agent
MAX_WORKER = 6              # model requests for each worker
SPARQL = """SELECT ?p ?pLabel ?article ?dob ?pobLabel ?year WHERE {
  ?p p:P166 ?st . ?st ps:P166 wd:Q38104 ; pq:P585 ?t .
  BIND(YEAR(?t) AS ?year) FILTER(?year >= %d && ?year <= %d)
  ?p wdt:P569 ?dob . OPTIONAL { ?p wdt:P19 ?pob . }
  ?article schema:about ?p ; schema:isPartOf <https://en.wikipedia.org/> .
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}"""


# ------------------------------------------------------------------------------------------ the sample

def gold() -> list[dict]:
    """Laureates with their gold date and place of birth, from Wikidata, saved once."""
    path = fetch.chapter_dir(CHAPTER) / "gold.json"
    if path.exists():
        # a person with no English label comes back as its Q-number: name them by their page title
        return [{**g, "name": g["title"] if re.fullmatch(r"Q\d+", g["name"]) else g["name"]}
                for g in json.loads(path.read_text(encoding="utf-8"))]
    r = httpx.get("https://query.wikidata.org/sparql", params={"query": SPARQL % YEARS, "format": "json"},
                  headers=fetch.UA, timeout=120)
    r.raise_for_status()
    rows = {}
    for b in r.json()["results"]["bindings"]:
        title = b["article"]["value"].rsplit("/", 1)[1].replace("_", " ")
        title = httpx.URL("https://x/" + title).path[1:]          # undo the percent-encoding
        rows.setdefault(b["p"]["value"], {"name": b["pLabel"]["value"], "title": title, "year": int(b["year"]["value"]),
                                          "dob": b["dob"]["value"][:10], "pob": b.get("pobLabel", {}).get("value", "")})
    out = sorted(rows.values(), key=lambda x: (x["year"], x["name"]))
    fetch.save_json(CHAPTER, "gold.json", out, source="https://query.wikidata.org/sparql", license="CC0-1.0",
                    note=f"Nobel Prize in Physics laureates {YEARS[0]} to {YEARS[1]} with P569 and P19")
    return gold()


def pages() -> dict:
    """Each laureate's English Wikipedia article as plain text, with its revision id, saved once."""
    path = fetch.chapter_dir(CHAPTER) / "pages.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for g in gold():
        time.sleep(2.0)                                   # the API asks clients to go slowly
        r = fetch._http_get("https://en.wikipedia.org/w/api.php", params={
            "action": "query", "prop": "extracts|revisions", "explaintext": 1, "rvprop": "ids", "titles": g["title"],
            "redirects": 1, "format": "json", "formatversion": 2})
        p = r.json()["query"]["pages"][0]
        out[g["title"]] = {"revid": p["revisions"][0]["revid"], "text": p["extract"]}
    fetch.save_json(CHAPTER, "pages.json", out, source="https://en.wikipedia.org/w/api.php", license="CC BY-SA 4.0",
                    note="English Wikipedia articles (plain-text extracts) at the revision ids stored with each; "
                         "text by Wikipedia contributors")
    return out


MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]


def date_forms(iso: str) -> list[str]:
    y, m, d = iso.split("-")
    return [f"{int(d)} {MONTHS[int(m) - 1]} {y}", f"{MONTHS[int(m) - 1]} {int(d)}, {y}"]


def free_check() -> list[dict]:
    """Rule 7, no model: is each gold fact written on the part of the page the tools return?"""
    ps = pages()
    out = []
    for g in gold():
        text = ps[g["title"]]["text"][:PAGE_CHARS]
        out.append({**g, "dob_on_page": any(f in text for f in date_forms(g["dob"])),
                    "pob_on_page": bool(g["pob"]) and g["pob"] in text, "chars": len(ps[g["title"]]["text"])})
    return out


def sample() -> list[dict]:
    """The laureates whose two gold facts are both on their page (D49)."""
    return [r for r in free_check() if r["dob_on_page"] and r["pob_on_page"]]


# ------------------------------------------------------------------------------------------ the tools

def read_page(title: str) -> str:
    p = pages().get(title)
    return p["text"][:PAGE_CHARS] if p else f"No saved page is titled {title!r}."


READ = {"name": "read_page", "description": "Read a person's saved Wikipedia article by its exact title.",
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["title"],
                         "properties": {"title": {"type": "string"}}}}
CELL = {"type": "object", "additionalProperties": False,
        "required": ["name", "date_of_birth", "date_quote", "place_of_birth", "place_quote"],
        "properties": {"name": {"type": "string"},
                       "date_of_birth": {"type": "string", "description": "YYYY-MM-DD"},
                       "date_quote": {"type": "string", "description": "the words on the page that give the date"},
                       "place_of_birth": {"type": "string", "description": "the town or city"},
                       "place_quote": {"type": "string", "description": "the words on the page that give the place"}}}
SUBMIT = {"name": "submit_table", "description": "Submit the finished table, one row per person.",
          "input_schema": {"type": "object", "additionalProperties": False, "required": ["rows"],
                           "properties": {"rows": {"type": "array", "items": CELL}}}}
SUBMIT_ROW = {"name": "submit_row", "description": "Submit the finished row for your person.",
              "input_schema": CELL}

TASK = ("Fill a research table. For each person, give the date of birth and the town or city of birth, each with a "
        "short quote copied exactly from that person's page. Read the pages with read_page and use only what they "
        "say. Submit when every row is done.")


def _loop(client, system: str, prompt: str, tools: list, done_tool: str, budget: int, run: str) -> dict:
    messages, requests, usd, reads = [{"role": "user", "content": prompt}], 0, 0.0, []
    while requests < budget:
        r = client.create({"model": config.HAIKU, "max_tokens": 16000, "system": system, "tools": tools,
                           "messages": messages, "output_config": {"effort": EFFORT}}, role="agent", run=run)
        requests, usd = requests + 1, usd + r.list_cost
        messages.append({"role": "assistant", "content": r.content})
        results = []
        for c in r.tool_calls:
            if c["name"] == done_tool:
                return {"submitted": c["arguments"], "requests": requests, "usd": usd, "reads": reads,
                        "prompt_tokens": (r.usage or {}).get("input_tokens", 0)}
            reads.append(c["arguments"].get("title", ""))
            results.append({"type": "tool_result", "tool_use_id": c["id"], "content": read_page(c["arguments"]["title"])})
        if not results:
            messages.append({"role": "user", "content": f"Submit with {done_tool} when you are done."})
            continue
        messages.append({"role": "user", "content": results})
    return {"submitted": None, "requests": requests, "usd": usd, "reads": reads, "prompt_tokens": 0}


def people_list(rows: list[dict]) -> str:
    return "\n".join(f"- {r['name']} (page title: {r['title']}), Nobel Prize in Physics {r['year']}" for r in rows)


def single(client, rows: list[dict], run: str) -> dict:
    """The baseline: one agent researches every person in one context and submits the table."""
    out = _loop(client, TASK, "The people:\n" + people_list(rows), [READ, SUBMIT], "submit_table", MAX_SINGLE, run)
    return {**out, "rows": (out["submitted"] or {}).get("rows", [])}


def worker(client, row: dict, run: str) -> dict:
    return _loop(client, TASK, "Your one person:\n" + people_list([row]), [READ, SUBMIT_ROW], "submit_row",
                 MAX_WORKER, run)


def team(client, rows: list[dict], run: str) -> dict:
    """One worker per person in its own context, in parallel; code assembles the rows into the table."""
    with ThreadPoolExecutor(max_workers=8) as pool:
        outs = list(pool.map(lambda r: worker(client, r, run), rows))
    return {"rows": [o["submitted"] for o in outs if o["submitted"]], "requests": sum(o["requests"] for o in outs),
            "usd": sum(o["usd"] for o in outs), "reads": [t for o in outs for t in o["reads"]],
            "prompt_tokens": max(o["prompt_tokens"] for o in outs)}


# ------------------------------------------------------------------------------------------ the score

def _squash(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


def score(rows: list[dict], table: list[dict]) -> list[dict]:
    """Per person: row present, date right, place right, and each quote found on that person's page."""
    ps, out = pages(), []
    for g in rows:
        hit = next((t for t in table if _squash(t.get("name")) == _squash(g["name"])
                    or _squash(g["name"]).split()[-1] in _squash(t.get("name"))), None)
        page = _squash(ps[g["title"]]["text"])
        place = _squash((hit or {}).get("place_of_birth", "")).split(",")[0]
        out.append({"name": g["name"], "row": hit is not None,
                    "date": bool(hit) and (hit.get("date_of_birth") or "")[:10] == g["dob"],
                    "place": bool(hit) and bool(place) and (place in _squash(g["pob"]) or _squash(g["pob"]) in place),
                    "quotes": bool(hit) and all(_squash(hit.get(k)) and _squash(hit.get(k)) in page
                                                for k in ("date_quote", "place_quote"))})
    return out


def run_designs(client, run: str = "main") -> dict:
    rows = sample()
    res = {"single": single(client, rows, f"{run}-single"), "team": team(client, rows, f"{run}-team")}
    for d in res.values():
        d["score"] = score(rows, d["rows"])
    res["people"] = rows
    (config.RUNS / "results" / "ch19.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8",
                                                       newline="\n")
    return res
