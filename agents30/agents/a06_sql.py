"""Chapter 6: a text-to-SQL analyst, for plain questions over tables whose names and stored values do not match how
people talk.

People ask "how much did the club spend on food in October"; the database stores the category as a code, the month
inside a text date, and the club's members in a table called member with a link column named link_to_member. One SQL
call with the schema writes a query that runs and answers the wrong thing. A grounded analyst looks things up first:
which tables hold the terms, what the column notes say, how the values are stored, and how similar questions were
answered before. It runs its query read-only, reads the result, and repairs it.

The sample is BIRD's Mini-Dev (Li and others, 2023), in its 2026 revision on Hugging Face (CC BY-SA 4.0), with the
three databases it uses read from the official archive. The dataset's evidence hints are hidden from both designs,
because the people who ask such questions do not type them.
"""

from __future__ import annotations

import csv
import io
import json
import random
import re
import sqlite3

from .. import config, fetch
from ..bm25 import BM25, tokens
from ..loop import run_claude_agent
from ..tools import Toolset, tool

CHAPTER = "ch06"
DBS = ("student_club", "toxicology", "superhero")
ARCHIVE = "https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip"
QUESTIONS_REPO, QUESTIONS_REV = "birdsql/bird_mini_dev", "5b256b5a9c17478f06ed6912612e9a14d17065c8"
LICENSE = "CC BY-SA 4.0"
N_EACH = 10
ROW_CAP = 50
# The work limit counts SQLite's own progress steps (10,000 instructions each), about five seconds on this laptop.
# A wall-clock limit made replays depend on how busy the machine was (decision D23).
MAX_STEPS = 30_000


# ------------------------------------------------------------------------------------------ the data

def _member(db: str, rest: str) -> str:
    return f"minidev/MINIDEV/dev_databases/{db}/{rest}"


def build_data() -> dict:
    """The three databases and their column notes from the archive, the questions from the 2026 revision, and a
    seeded split into 30 test questions (10 per database) and the rest as past queries."""
    d = fetch.chapter_dir(CHAPTER)
    if (d / "questions.json").exists():
        return {"test": fetch.load_json(CHAPTER, "test.json"), "past": fetch.load_json(CHAPTER, "past.json"),
                "notes": fetch.load_json(CHAPTER, "notes.json")}
    zf, _ = fetch.zip_members(ARCHIVE)
    wanted = {_member(db, f"{db}.sqlite"): f"{db}.sqlite" for db in DBS}
    for info in zf.infolist():
        for db in DBS:
            if info.filename.startswith(_member(db, "database_description/")) and info.filename.endswith(".csv"):
                wanted[info.filename] = f"desc/{db}/{info.filename.rsplit('/', 1)[1]}"
    fetch.get_zip_members(CHAPTER, ARCHIVE, wanted, license=LICENSE, note="BIRD Mini-Dev archive member")
    notes = {}
    for member, name in wanted.items():
        if name.startswith("desc/"):
            db, table = name.split("/")[1], name.split("/")[2][:-4]
            notes.setdefault(db, {})[table.lower()] = read_notes((d / name).read_bytes())
    url = fetch.hf_resolve(QUESTIONS_REPO, "data/mini_dev_sqlite.jsonl", revision=QUESTIONS_REV)
    body = fetch._http_get(url).content
    rows = [json.loads(line) for line in body.decode("utf-8").splitlines() if line.strip()]
    mine = [r for r in rows if r["db_id"] in DBS]
    rng = random.Random(config.SEED)
    test = []
    for db in DBS:
        test += sorted(rng.sample([r for r in mine if r["db_id"] == db], N_EACH), key=lambda r: r["question_id"])
    ids = {r["question_id"] for r in test}
    past = [r for r in mine if r["question_id"] not in ids]
    src = f"https://huggingface.co/datasets/{QUESTIONS_REPO}"
    fetch.save_json(CHAPTER, "questions.json", mine, source=url, license=LICENSE,
                    note=f"the {len(mine)} questions on {', '.join(DBS)}, from {fetch.sha256_bytes(body)[:12]}")
    fetch.save_json(CHAPTER, "test.json", test, source=src, license=LICENSE, note="10 per database, seed 0")
    fetch.save_json(CHAPTER, "past.json", past, source=src, license=LICENSE, note="every other question: past queries")
    fetch.save_json(CHAPTER, "notes.json", notes, source=ARCHIVE, license=LICENSE, note="BIRD's column notes")
    return {"test": test, "past": past, "notes": notes}


def read_notes(raw: bytes) -> dict:
    """One table's column notes from BIRD's description file: {column: {"name", "description", "values"}}."""
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    out = {}
    for r in csv.DictReader(io.StringIO(text)):
        r = {(k or "").strip().lower(): (v or "").strip() for k, v in r.items()}
        col = r.get("original_column_name", "")
        if col:
            out[col.lower()] = {"name": r.get("column_name", ""), "description": r.get("column_description", ""),
                                "values": r.get("value_description", "")}
    return out


# ------------------------------------------------------------------------------------------ the catalog, read-only

READ_ONLY = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}


def connect() -> sqlite3.Connection:
    """The three databases as one catalog: opened read-only, attached under their own names, and guarded by an
    authorizer that allows reading and nothing else (no writes, no ATTACH, no PRAGMA)."""
    d = fetch.chapter_dir(CHAPTER)
    conn = sqlite3.connect(f"file:{(d / f'{DBS[0]}.sqlite').as_posix()}?mode=ro", uri=True, check_same_thread=False)
    for db in DBS[1:]:
        conn.execute("ATTACH DATABASE ? AS " + db, (f"file:{(d / f'{db}.sqlite').as_posix()}?mode=ro",))
    return guard(conn)


def guard(conn: sqlite3.Connection) -> sqlite3.Connection:
    """Allow reading and nothing else: every other action (writes, ATTACH, PRAGMA, schema changes) is refused."""
    conn.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in READ_ONLY else sqlite3.SQLITE_DENY)
    return conn


def run_sql(conn: sqlite3.Connection, sql: str, cap: int = ROW_CAP, max_steps: int = MAX_STEPS) -> dict:
    """Run one query under the read-only guard, with a work limit and a row cap. Errors come back as text. The
    limit counts SQLite's own steps, so the same queries are stopped on every machine and in every replay."""
    steps = [0]

    def tick():
        steps[0] += 1
        return int(steps[0] > max_steps)
    conn.set_progress_handler(tick, 10_000)
    try:
        cur = conn.execute(sql)
        rows = cur.fetchmany(cap + 1)
        cols = [c[0] for c in cur.description or []]
        return {"ok": True, "columns": cols, "rows": [list(r) for r in rows[:cap]], "truncated": len(rows) > cap}
    except sqlite3.Error as e:
        msg = "the query took longer than the time limit" if "interrupted" in str(e) else str(e)
        return {"ok": False, "error": msg}
    finally:
        conn.set_progress_handler(None, 0)


def all_rows(conn: sqlite3.Connection, sql: str | None, max_steps: int = 6 * MAX_STEPS) -> list | None:
    """Every row of a query, for scoring only (no row cap, a work limit six times the model's); None if it fails or
    is missing."""
    if not sql:
        return None
    steps = [0]

    def tick():
        steps[0] += 1
        return int(steps[0] > max_steps)
    conn.set_progress_handler(tick, 10_000)
    try:
        return conn.execute(sql).fetchall()
    except sqlite3.Error:
        return None
    finally:
        conn.set_progress_handler(None, 0)


def same_result(pred: list | None, gold: list | None) -> bool:
    """BIRD's own rule: the two result sets are equal as sets of rows."""
    return pred is not None and gold is not None and set(map(tuple, pred)) == set(map(tuple, gold))


def tables_of(sql: str) -> set[str]:
    """The tables a query reads, from its FROM and JOIN clauses (lower case, schema names dropped)."""
    names = re.findall(r"\b(?:from|join)\s+(?:[`\"\[]?\w+[`\"\]]?\.)?[`\"\[]?(\w+)", sql, flags=re.I)
    return {n.lower() for n in names}


# ------------------------------------------------------------------------------------------ the catalog

def internal() -> sqlite3.Connection:
    """The same three databases for our own code (cards, value lookups, scoring), read-only but without the
    authorizer, since it needs PRAGMA. The model's SQL never runs here."""
    d = fetch.chapter_dir(CHAPTER)
    conn = sqlite3.connect(f"file:{(d / f'{DBS[0]}.sqlite').as_posix()}?mode=ro", uri=True, check_same_thread=False)
    for db in DBS[1:]:
        conn.execute("ATTACH DATABASE ? AS " + db, (f"file:{(d / f'{db}.sqlite').as_posix()}?mode=ro",))
    return conn


def schema(db: str) -> str:
    return "main" if db == DBS[0] else db


def catalog(conn: sqlite3.Connection) -> list[dict]:
    """Every table: its database, name, CREATE statement, columns, foreign keys and row count."""
    out = []
    for db in DBS:
        for name, ddl in conn.execute(f"SELECT name, sql FROM {schema(db)}.sqlite_master WHERE type = 'table' "
                                      f"ORDER BY name").fetchall():
            cols = [(c[1], c[2], bool(c[5])) for c in conn.execute(f"PRAGMA {schema(db)}.table_info(`{name}`)")]
            fks = [(f[3], f[2], f[4]) for f in conn.execute(f"PRAGMA {schema(db)}.foreign_key_list(`{name}`)")]
            n = conn.execute(f"SELECT COUNT(*) FROM {schema(db)}.`{name}`").fetchone()[0]
            out.append({"db": db, "table": name, "ddl": ddl, "columns": cols, "fks": fks, "rows": n})
    return out


def note(notes: dict, t: dict, col: str) -> str:
    """BIRD's note for one column, as one line: its description, then what its values mean."""
    n = notes.get(t["db"], {}).get(t["table"].lower(), {}).get(col.lower(), {})
    parts = [n.get("description", ""), n.get("values", "")]
    return "; ".join(" ".join(p.split()) for p in parts if p and p.strip())


def card(t: dict, notes: dict) -> str:
    """The text a table is searched by: its name, its columns and their notes."""
    return f"{t['table']} " + " ".join(f"{c} {note(notes, t, c)}" for c, _, _ in t["columns"])


def catalog_text(tables: list[dict], notes: dict) -> str:
    """The whole catalog for the one-call design: every CREATE statement with BIRD's column notes."""
    out = []
    for t in tables:
        out.append(f"-- database {t['db']}, table {t['table']} ({t['rows']:,} rows)\n{t['ddl'].strip()}")
        out += [f"--   {c}: {note(notes, t, c)}" for c, _, _ in t["columns"] if note(notes, t, c)]
    return "\n".join(out)


# ------------------------------------------------------------------------------------------ the analyst's tools

def show(rows: list, cols: list[str], limit: int = ROW_CAP) -> str:
    """Rows as plain text, one per line, long values cut at 80 characters."""
    def cut(v):
        return (str(v)[:80] + "...") if len(str(v)) > 80 else str(v)
    return "\n".join([" | ".join(cols)] + [" | ".join(cut(v) for v in r) for r in rows[:limit]])


def make_tools(guarded, inner, tables: list[dict], notes: dict, past: list[dict]):
    """The five tools of one analyst. They read the catalog, the notes, stored values and past queries through our
    own read-only connection, and run the model's SQL on the guarded one."""
    by_name = {t["table"].lower(): t for t in tables}
    table_index = BM25([card(t, notes) for t in tables])
    past_index = BM25([p["question"] for p in past])

    @tool
    def search_tables(query: str) -> str:
        """Find the tables that hold what a question is about, by keyword search over table and column names and
        their notes. Returns the 5 best tables, best first.

        query: words from the question, such as the things and people it names
        """
        hits = [tables[i] for i in table_index.top(query, 5)]
        return "\n".join(f"{t['db']}.{t['table']}: columns {', '.join(c for c, _, _ in t['columns'])}" for t in hits)

    @tool
    def describe_table(table: str) -> str:
        """A table's columns with their types, BIRD's notes on what each column means and how its values are
        written, three stored values of each, its foreign keys and its row count.

        table: the table name, such as member or superhero
        """
        t = by_name.get(table.split(".")[-1].lower())
        if t is None:
            return f"no table named {table!r}; search_tables lists the tables"
        lines = [f"{t['db']}.{t['table']} ({t['rows']:,} rows)"]
        for c, typ, pk in t["columns"]:
            vals = [str(v[0]) for v in inner.execute(f"SELECT DISTINCT `{c}` FROM {schema(t['db'])}.`{t['table']}` "
                                                     f"WHERE `{c}` IS NOT NULL LIMIT 3")]
            extra = f"; e.g. {', '.join(v[:40] for v in vals)}" if vals else ""
            lines.append(f"- {c} {typ}{' primary key' if pk else ''}: {note(notes, t, c) or 'no note'}{extra}")
        lines += [f"foreign key: {a} references {b}.{c}" for a, b, c in t["fks"]]
        return "\n".join(lines)

    @tool
    def find_values(table: str, column: str, text: str) -> str:
        """How a value is actually stored in a column: up to 10 stored values that contain the text, or the
        closest ones when none does. Use it before filtering on a name, a code or a date.

        table: the table name
        column: the column name
        text: the value as the question says it
        """
        t = by_name.get(table.split(".")[-1].lower())
        if t is None or column.lower() not in {c.lower() for c, _, _ in t["columns"]}:
            return f"no column {column!r} in table {table!r}; describe_table lists the columns"
        col = next(c for c, _, _ in t["columns"] if c.lower() == column.lower())
        src = f"{schema(t['db'])}.`{t['table']}`"
        hits = [r[0] for r in inner.execute(f"SELECT DISTINCT `{col}` FROM {src} WHERE CAST(`{col}` AS TEXT) LIKE ? "
                                            f"LIMIT 10", (f"%{text}%",))]
        if hits:
            return f"stored values containing {text!r}: " + "; ".join(repr(h) for h in hits)
        from difflib import get_close_matches

        pool = [str(r[0]) for r in inner.execute(f"SELECT DISTINCT `{col}` FROM {src} WHERE `{col}` IS NOT NULL "
                                                 f"LIMIT 5000")]
        close = get_close_matches(text, pool, n=5, cutoff=0.4)
        if close:
            return f"no stored value contains {text!r}; the closest are: " + "; ".join(repr(c) for c in close)
        return f"no stored value in {t['table']}.{col} is close to {text!r}"

    @tool
    def similar_questions(question: str) -> str:
        """Past questions on these databases with the checked SQL that answered them, the 3 most similar first.

        question: the question you are answering
        """
        return "\n\n".join(f"past question: {past[i]['question']}\nchecked SQL: {past[i]['SQL']}"
                           for i in past_index.top(question, 3))

    @tool(name="run_sql")
    def run_query(sql: str) -> str:
        """Run one read-only SQLite query on the catalog and see its first 50 rows, or the error. Tables from all
        three databases can be named directly.

        sql: one SELECT statement
        """
        r = run_sql(guarded, sql)
        if not r["ok"]:
            return f"error: {r['error']}"
        more = " (more rows exist)" if r["truncated"] else ""
        return f"{len(r['rows'])} rows{more}\n" + show(r["rows"], r["columns"])

    return Toolset([search_tables, describe_table, find_values, similar_questions, run_query])


# ------------------------------------------------------------------------------------------ the free check

def literals(sql: str) -> list[str]:
    """The quoted values a query filters on, such as 'Fundraising' or '2019-09-14'."""
    return [m for m in re.findall(r"'((?:[^']|'')*)'", sql) if m.strip() and not m.strip("%_").isdigit()]


def unstated(q: dict) -> list[str]:
    """The gold query's quoted values that the question does not contain, ignoring case: what a model has to look
    up, because the question words it differently or not at all."""
    text = q["question"].lower()
    return [v for v in literals(q["SQL"]) if v.strip("%").lower() not in text]


def overlap(a: str, b: str) -> float:
    """Word overlap of two questions (shared words over all words), for flagging near copies."""
    x, y = set(tokens(a)), set(tokens(b))
    return len(x & y) / max(1, len(x | y))


def free_check(test: list[dict], past: list[dict], tables: list[dict], notes: dict) -> dict:
    """Plan v3, rule 7: how many questions need a value the question does not state, how often keyword search
    finds every table a question needs in its top 5, and how close each question's nearest past question is."""
    index = BM25([card(t, notes) for t in tables])
    names = {t["table"].lower() for t in tables}     # drops the names of a query's own WITH clauses
    found = []
    for q in test:
        top = {tables[i]["table"].lower() for i in index.top(q["question"], 5)}
        found.append(tables_of(q["SQL"]) & names <= top)
    near = [max(overlap(q["question"], p["question"]) for p in past) for q in test]
    return {"questions": len(test), "need_an_unstated_value": sum(bool(unstated(q)) for q in test),
            "tables_found_in_top5": sum(found), "nearest_past_overlap": [round(x, 2) for x in near]}


# ------------------------------------------------------------------------------------------ the two designs

TASK = ("You answer questions about a SQLite catalog that holds three databases: student_club (a university club's "
        "members, events, budget, income and expenses), toxicology (molecules, their atoms and bonds) and superhero "
        "(heroes, their powers, attributes and publishers). Table names are unique, so a query can name any table "
        "directly. Write one SQLite query. Return exactly the columns the question asks for, in the order it asks, "
        "and nothing else. When you are done, reply with the final query in a ```sql block and nothing more.")
ONE_CALL = TASK + "\n\nThe catalog, with every table's CREATE statement and notes on its columns:\n\n{catalog}"
ANALYST = (TASK + "\n\nUse the tools before you answer: find the tables, read their columns and notes, check how the "
           "values you filter on are actually stored, look at similar past questions and their checked queries, and "
           "run your query to see that its result answers the question. Fix it when it does not.")


def extract_sql(text: str) -> str | None:
    """The last ```sql block in a reply (or the last plain ``` block), or None."""
    blocks = re.findall(r"```(?:sql|sqlite)?\s*\n(.*?)```", text or "", flags=re.S | re.I)
    return blocks[-1].strip() if blocks else None


def one_call(client, q: dict, catalog_txt: str, run: str) -> dict:
    """The naive design: one request with the whole catalog, its query taken as the answer."""
    params = {"model": config.HAIKU, "max_tokens": 4096, "system": ONE_CALL.format(catalog=catalog_txt),
              "messages": [{"role": "user", "content": q["question"]}], "output_config": {"effort": "medium"}}
    r = client.create(params, role="one-call", run=run)
    return {"sql": extract_sql(r.text), "cost": r.list_cost, "usage": [r.usage], "turns": 1, "tools": [],
            "seconds": round(r.latency_s, 2)}


def analyst(client, q: dict, tools, run: str, max_turns: int = 14) -> dict:
    """The grounded analyst: the same model with the five tools, in a loop, until it replies with a query."""
    ep = run_claude_agent(client, model=config.HAIKU, system=ANALYST, user=q["question"], tools=tools,
                          effort="medium", role="analyst", run=run, max_turns=max_turns, max_tokens=4096)
    sql = extract_sql(ep.final_text)
    ran = [e.arguments.get("sql") for e in ep.events if e.name == "run_sql" and not e.result.startswith("error")]
    if not sql and ran:            # no final block: fall back to the last query that ran
        sql = ran[-1]
    return {"sql": sql, "cost": ep.list_cost, "usage": [r.usage for r in ep.replies], "turns": ep.turns,
            "stop": ep.stop, "tools": [(e.name, e.arguments, e.result[:400], e.is_error) for e in ep.events],
            "seconds": round(sum(r.latency_s for r in ep.replies), 2)}


def judge(inner, q: dict, sql: str | None) -> dict:
    """The answer against the gold query, by BIRD's rule, on our own connection."""
    gold, got = all_rows(inner, q["SQL"]), all_rows(inner, sql)
    return {"right": same_result(got, gold), "ran": got is not None, "rows": None if got is None else len(got),
            "gold_rows": len(gold) if gold is not None else None}


def run_question(client, q: dict, catalog_txt: str, tools, inner, run: str) -> dict:
    naive, agent = one_call(client, q, catalog_txt, run), analyst(client, q, tools, run)
    return {"question_id": q["question_id"], "db": q["db_id"], "difficulty": q["difficulty"],
            "naive": {**naive, **judge(inner, q, naive["sql"])}, "agent": {**agent, **judge(inner, q, agent["sql"])}}


def score(rows: list[dict]) -> dict:
    out = {}
    for arm in ("naive", "agent"):
        out[arm] = {"right": sum(r[arm]["right"] for r in rows), "ran": sum(r[arm]["ran"] for r in rows),
                    "n": len(rows), "cost": sum(r[arm]["cost"] for r in rows),
                    "turns": sum(r[arm]["turns"] for r in rows)}
    tools = [t[0] for r in rows for t in r["agent"]["tools"]]
    out["tool_calls"] = {n: tools.count(n) for n in sorted(set(tools))}
    return out
