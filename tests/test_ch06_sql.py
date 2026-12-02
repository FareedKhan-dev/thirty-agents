"""Chapter 6's code parts on a hand-made database: the read-only guard, limits, scoring rule and parsing."""

import sqlite3

from agents30.agents import a06_sql as ch


def db():
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.executescript("CREATE TABLE member (id TEXT, name TEXT, major TEXT);"
                       "INSERT INTO member VALUES ('m1', 'Elijah Allen', 'Business'), ('m2', 'Ada Li', 'Physics');")
    return conn


def test_the_guard_allows_reading_and_refuses_everything_else():
    conn = ch.guard(db())
    ok = ch.run_sql(conn, "WITH x AS (SELECT name FROM member) SELECT * FROM x ORDER BY name")
    assert ok["ok"] and ok["rows"] == [["Ada Li"], ["Elijah Allen"]]
    for bad in ("DELETE FROM member", "UPDATE member SET name = 'x'", "DROP TABLE member",
                "ATTACH DATABASE 'other.db' AS other", "PRAGMA table_info(member)", "CREATE TABLE t (a)"):
        r = ch.run_sql(conn, bad)
        assert not r["ok"] and "not authorized" in r["error"], bad


def test_the_row_cap_and_the_time_limit():
    conn = ch.guard(db())
    r = ch.run_sql(conn, "SELECT * FROM member", cap=1)
    assert r["truncated"] and len(r["rows"]) == 1
    slow = ("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 100000000) "
            "SELECT COUNT(*) FROM n")
    r = ch.run_sql(conn, slow, max_steps=50)
    assert not r["ok"] and "time limit" in r["error"]


def test_bird_scores_results_as_sets_of_rows():
    assert ch.same_result([(1, "a"), (2, "b")], [(2, "b"), (1, "a")])
    assert ch.same_result([(1,), (1,)], [(1,)])            # BIRD compares sets, so duplicates do not count
    assert not ch.same_result([(1, "a")], [(1, "a"), (2, "b")])
    assert not ch.same_result(None, [(1,)])


def test_parsing_queries():
    assert ch.tables_of("SELECT * FROM member m JOIN main.`event` e ON 1 LEFT JOIN zip_code") == {"member", "event",
                                                                                               "zip_code"}
    assert ch.literals("SELECT 1 FROM t WHERE a = 'cl' AND b LIKE '%Fund%' AND c = '2019' AND d = 'it''s'") == \
        ["cl", "%Fund%", "it''s"]
    q = {"question": "How many chlorine atoms? Count Fund raising too.", "SQL": "SELECT 1 WHERE e = 'cl' AND s = 'Fund'"}
    assert ch.unstated(q) == ["cl"]
    reply = "Here it is:\n```sql\nSELECT 1;\n```\nand finally\n```sql\nSELECT name FROM member\n```"
    assert ch.extract_sql(reply) == "SELECT name FROM member" and ch.extract_sql("no query") is None


def test_word_overlap():
    assert ch.overlap("the number of members in the club", "number of club members") == 1.0
    assert ch.overlap("atoms in molecule", "heroes with powers") == 0.0
