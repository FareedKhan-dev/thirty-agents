"""Chapter 16: a coding agent that turns an issue into a tested fix.

A bug report has to become a correct change in code the agent has never seen. GitHub's Copilot coding agent takes an
assigned issue and opens a pull request, and Claude Code and Codex run the same loop: search the repository, read the
code, change it, run the tests. The sample is more-itertools' own history (MIT, standard library only): bug fixes
merged in 2026, each with the tests its fix added. Every design starts from the repository at the commit before the
fix, with the issue as it was reported, and no design ever sees the fix's tests.

Nothing from more-itertools runs on this machine (D29). The files are read out of git as text, and every test runs in
Anthropic's code execution container through chapter 13's runner.
"""

from __future__ import annotations

import ast
import base64
import difflib
import functools
import gzip
import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

from .. import config, fetch
from ..tools import Toolset, tool
from .a13_review import _usage, run_command      # chapter 13's runner and its usage tally
from .a14_tests import PLUGIN                    # chapter 14's pytest plugin: one outcome per test, 5 s per test

CHAPTER = "ch16"
REPO_URL = "https://github.com/more-itertools/more-itertools"
SINCE = "2025-05-01"
N_ITEMS = 10                     # the fast track (D33): ten real fixes
MAX_REQUESTS = 40
GATE_ROUNDS = 6
MAX_TOKENS = 16000
CACHING = {"type": "ephemeral"}      # the API's automatic prompt caching, on in every design as in production
DOCTESTS = ["more_itertools/more.py", "more_itertools/recipes.py"]
ISSUE_FILE = "tests/test_issue.py"
FAILED = ("failed", "error")

# Merges since May 2025 that change both the package and its tests but fix no reported misbehaviour: releases,
# documentation, refactoring and new features (a new function, method, option or class). Read from their titles.
NOT_FIXES = {
    "pr1314": "release (version 11.2.0)", "pr1116": "new functions", "pr1242": "documentation",
    "pr1166": "new function", "pr1158": "new method, asked for in a feature request",
    "pr1157": "new capability (generators in serialize)", "pr1154": "new capability (typing subscripts)",
    "pr1142": "release (version 11.0.1, restores a removed function)", "pr1136": "release (version 11.0.0)",
    "pr1135": "new function", "pr1127": "new function", "pr1101": "new option", "pr1099": "new function",
    "pr1097": "new function", "pr1095": "new function", "pr1085": "new option", "pr1080": "new function",
    "pr1076": "maintenance (minimum Python version)", "pr1065": "tests and refactoring for coverage",
    "pr1062": "new option", "pr1048": "new function", "pr1056": "new function", "pr1040": "new option",
    "pr1039": "new function", "pr998": "refactoring", "pr988": "new functions", "pr985": "new function",
    "assaf127-feature/sized_iterator": "new class",
}


# ------------------------------------------------------------------------------------------ the repository, as text

def repo() -> Path:
    path = fetch.chapter_dir(CHAPTER) / "more-itertools"
    if not path.exists():   # the repository ships the clone as one git bundle, and git rebuilds it on first use
        subprocess.run(["git", "clone", "--quiet", str(path.with_name("more-itertools.bundle")), str(path)],
                       check=True, capture_output=True)
    return path


def git(*args: str) -> str:
    """git over the local clone, reading objects as text: no checkout, no hooks, no filters; nothing runs."""
    return subprocess.run(["git", "-C", str(repo()), *args], capture_output=True, text=True, encoding="utf-8",
                          check=True).stdout


@functools.lru_cache(maxsize=None)
def snapshot(commit: str) -> dict[str, str]:
    """The package and its tests at one commit: path to text."""
    names = git("ls-tree", "-r", "--name-only", commit, "more_itertools", "tests").split()
    return {n: git("cat-file", "-p", f"{commit}:{n}") for n in names if n.endswith((".py", ".pyi"))}


def source_files(tree: dict[str, str]) -> dict[str, str]:
    """The package's Python source, the part a patch may change."""
    return {p: t for p, t in tree.items() if p.startswith("more_itertools/") and p.endswith(".py")}


def tests_in(text: str) -> dict[str, str]:
    """Test functions in a test module, as Class::name or name, each with its source normalised by ast (read as
    text), so a changed test can be told from an unchanged one."""
    out = {}
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return out
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test"):
            out[node.name] = ast.unparse(node)
        elif isinstance(node, ast.ClassDef):
            out.update({f"{node.name}::{f.name}": ast.unparse(f) for f in node.body
                        if isinstance(f, ast.FunctionDef) and f.name.startswith("test")})
    return out


def merges() -> list[dict]:
    """Every change merged into master since SINCE that touches both the package and a test file: pull request
    merges, branch merges and squashed pull requests, newest first, with the test functions each adds or changes."""
    rows = []
    log = git("log", "master", "--first-parent", f"--since={SINCE}", "--format=%H%x1f%cs%x1f%s%x1f%b%x1e")
    for rec in log.split("\x1e"):
        if not rec.strip():
            continue
        sha, date, subject, body = rec.strip("\n").split("\x1f")
        m = re.match(r"Merge pull request #(\d+) from (\S+)", subject)
        b = re.match(r"Merge branch '([^']+)'", subject)
        q = re.search(r"\(#(\d+)\)$", subject)
        if not (m or b or q):
            continue
        parent = git("rev-parse", f"{sha}^1").strip()
        changed = git("diff", "--name-only", parent, sha).split()
        src = [f for f in changed if f.startswith("more_itertools/") and f.endswith(".py")]
        tst = [f for f in changed if f.startswith("tests/test_") and f.endswith(".py")]
        if not src or not tst:
            continue
        if m:
            key, pr, title = f"pr{m.group(1)}", int(m.group(1)), body.strip().split("\n")[0] or subject
        elif q:
            key, pr, title = f"pr{q.group(1)}", int(q.group(1)), subject
        else:
            key, pr, title = b.group(1), None, subject
        added = []
        for f in tst:
            old = tests_in(git("cat-file", "-p", f"{parent}:{f}")) if f in snapshot(parent) else {}
            new = tests_in(git("cat-file", "-p", f"{sha}:{f}"))
            added += [f"{f}::{t}" for t, body in sorted(new.items()) if old.get(t) != body]
        rows.append({"key": key, "pr": pr, "merged": date, "title": title, "parent": parent, "merge": sha,
                     "source": src, "tests": tst, "fix_tests": added})
    return rows


# ------------------------------------------------------------------------------------------ the issue as reported

CLOSING = [re.compile(r"(?i)\b(?:fix(?:es|ed)?|close[sd]?|resolve[sd]?|addresses(?: issue)?)\s*:?\s+"
                      r"(?:more-itertools/more-itertools)?#(\d{2,5})"),
           re.compile(r"(?i)^issue\s+#?(\d{2,5})\b"),
           re.compile(r"(?i)issue reference\s*[:\s]*(?:more-itertools/more-itertools)?#(\d{2,5})"),
           re.compile(r"(?i)\[issue (\d{2,5})\]\(https://github\.com/more-itertools/more-itertools/issues/\d+\)"),
           re.compile(r"\(#(\d{2,5})\)\s*$")]                    # a title ending "(#1308)" that names an issue


def linked_issue(title: str, body: str, issues: dict) -> int | None:
    """The issue a pull request says it fixes (closes, addresses, or names in its title), if it is an issue."""
    for rx in CLOSING:
        for text in (title, body or ""):
            for m in rx.finditer(text):
                n = m.group(1)
                if n in issues and not issues[n]["is_pull"]:
                    return int(n)
    return None


def issue_text(item: dict) -> str:
    """What every design is given: the issue's title and body, as the reporter wrote them."""
    head = f"Issue: {item['issue']['title']}"
    return head + ("\n\n" + item["issue"]["body"].strip() if item["issue"]["body"].strip() else "")


def github() -> tuple[dict, dict, dict]:
    """The pull requests and issues read from GitHub's public API (Nov 30 2026), and the two branch merges whose pull
    requests were looked up by their branch."""
    pulls, issues, branches = {}, {}, {}
    for name in ("github_prs.json", "github_prs_older.json", "github_prs_extra.json"):
        d = json.loads((fetch.chapter_dir(CHAPTER) / name).read_text(encoding="utf-8"))
        pulls.update(d["pulls"])
        issues.update(d["issues"])
        branches.update(d.get("branches", {}))
    return pulls, issues, branches


def candidates() -> list[dict]:
    """Bug fixes merged in 2026 that close an issue, newest first: the merges that change the package and its tests,
    minus NOT_FIXES, whose pull request names an issue it fixes. Each carries that issue's text."""
    pulls, issues, branches = github()
    out = []
    for row in merges():
        if row["key"] in NOT_FIXES or not row["merged"].startswith("2026"):
            continue
        pr = row["pr"] or branches.get(row["key"])
        p = pulls.get(str(pr))
        n = linked_issue(p["title"], p["body"], issues) if p else None
        if n is None:
            continue
        i = issues[str(n)]
        out.append(dict(row, pr=pr, issue={"number": n, "title": i["title"], "body": i["body"],
                                           "opened": i["created_at"][:10]}))
    return out


# ------------------------------------------------------------------------------------------ the container

RUNNER16 = '''import base64, glob, gzip, json, os, shutil, subprocess, sys

PLUGIN = PLUGIN_TEXT
INPUT = os.environ.get("CH16_INPUT", "/files/input")
W = os.environ.get("CH16_WORK", "/tmp/w")
DOCTESTS = ["more_itertools/more.py", "more_itertools/recipes.py"]


def find(name):
    return glob.glob(os.path.join(INPUT, "**", name), recursive=True)[0]


def write(path, text):
    full = os.path.join(W, path)
    os.makedirs(os.path.dirname(full) or W, exist_ok=True)
    with open(full, "w", encoding="utf-8") as f:
        f.write(text)


job = json.load(open(find(sys.argv[1]), encoding="utf-8"))
packed = json.load(open(find(job["bundle"]), encoding="utf-8"))["gz"]
snap = json.loads(gzip.decompress(base64.b64decode(packed)))
TREES = {"parent": snap["parent"],
         "merge": {p: t for p, t in dict(snap["parent"], **snap["merge"]).items() if p not in snap["deleted"]}}
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")


def layout(source, tests, files):
    """A fresh folder: the package from one tree, the tests from another, then the changed files on top."""
    shutil.rmtree(W, ignore_errors=True)
    os.makedirs(W)
    for path, text in TREES[source].items():
        if path.startswith("more_itertools/"):
            write(path, text)
    for path, text in TREES[tests].items():
        if path.startswith("tests/"):
            write(path, text)
    for path, text in files.items():
        write(path, text)
    write("conftest.py", PLUGIN)
    write("pytest.ini", "[pytest]\\naddopts = -p no:cacheprovider\\n")


def pytest(args, tb, timeout):
    """One fresh pytest process: each test's outcome, pytest's own report, and whether it ran past its limit."""
    log = os.path.join(W, "outcomes.jsonl")
    cmd = [sys.executable, "-m", "pytest", "-q", "--tb=short" if tb else "--tb=no",
           "--continue-on-collection-errors", *args]
    try:
        p = subprocess.run(cmd, cwd=W, env=dict(ENV, CH14_LOG=log), capture_output=True, text=True, timeout=timeout)
        report, stopped = p.stdout + p.stderr, False
    except subprocess.TimeoutExpired:
        report, stopped = "", True
    out = {}
    for line in (open(log, encoding="utf-8") if os.path.exists(log) else []):
        r = json.loads(line)
        if r["outcome"] == "passed":
            out.setdefault(r["node"], "passed")
        elif r["outcome"] == "skipped":
            if out.get(r["node"]) not in ("failed", "error"):
                out[r["node"]] = "skipped"
        else:
            out[r["node"]] = "error" if r["when"] in ("collect", "setup") else "failed"
    return out, report, stopped


for i, r in enumerate(job["runs"]):
    layout(r["source"], r["tests"], r.get("files") or {})
    mods = [d for d in DOCTESTS if os.path.exists(os.path.join(W, d))]
    args = list(r["paths"]) + (["--doctest-modules", *mods] if r.get("doctests") and mods else [])
    args += ["-k", r["keyword"]] if r.get("keyword") else []
    outcomes, report, stopped = pytest(args, r.get("tb", False), r.get("timeout", 900))
    blob = base64.b64encode(gzip.compress(json.dumps(outcomes, sort_keys=True).encode(), mtime=0)).decode()
    print(json.dumps({"kind": "run", "i": i, "stopped": stopped, "outcomes": blob,
                      "report": report[-6000:] if r.get("tb") else ""}), flush=True)
'''.replace("PLUGIN_TEXT", repr(PLUGIN))


def bundle_name(item: dict) -> str:
    return f"mi16_{item['parent'][:12]}_{item['merge'][:12]}.json"


@functools.lru_cache(maxsize=None)
def _bundle(parent: str, merge: str) -> bytes:
    changed = git("diff", "--name-only", parent, merge, "--", "more_itertools", "tests").split()
    after = snapshot(merge)
    body = {"parent": snapshot(parent), "merge": {p: after[p] for p in changed if p in after},
            "deleted": [p for p in changed if p not in after and p.endswith((".py", ".pyi"))]}
    gz = gzip.compress(json.dumps(body, sort_keys=True).encode(), mtime=0)
    return json.dumps({"gz": base64.b64encode(gz).decode()}).encode()


def bundle(item: dict) -> bytes:
    """The repository before the fix, and the files the fix changed, as one compressed file: uploaded once and laid
    out fresh in every container."""
    return _bundle(item["parent"], item["merge"])


def prepare(client, items: list[dict]) -> None:
    """Upload the runner and every bundle once, before threads run side by side, so every request names the same
    file ids and replays from the cache."""
    client.upload("runner16.py", RUNNER16.encode())
    for item in items:
        client.upload(bundle_name(item), bundle(item))


def container(client, item: dict, runs: list[dict], run: str, role: str = "container") -> list[dict]:
    """One job in a fresh container: each run lays out the package and tests from the named trees (parent or
    merge), puts the given files on top, and runs pytest. The job file is named by its content, so the same job
    always makes the same request, whichever run asks for it."""
    body = json.dumps({"bundle": bundle_name(item), "runs": runs}, sort_keys=True).encode()
    name = f"job16_{hashlib.sha256(body).hexdigest()[:16]}.json"
    command = f"python3 $(find /files/input -name runner16.py | head -1) {name}"
    files = {"runner16.py": RUNNER16.encode(), bundle_name(item): bundle(item), name: body}
    text, exact, error = run_command(client, command, files, run, role=role)
    if not exact:
        raise RuntimeError(f"the model did not run the command as written for {name}")
    got = [json.loads(line) for line in text.splitlines() if line.startswith("{")]
    if len(got) != len(runs):
        raise RuntimeError(f"{len(got)} of {len(runs)} results for {name}: {error or 'output cut short'}")
    for g in got:
        g["outcomes"] = json.loads(gzip.decompress(base64.b64decode(g["outcomes"])))
    return got


def full(source: str, tests: str, files: dict | None = None) -> dict:
    """A run of the whole suite: every test file and the docstring examples of the two modules."""
    return {"source": source, "tests": tests, "files": files or {}, "paths": ["tests"], "doctests": True}


def lost(before: list[str], now: dict[str, str]) -> list[str]:
    """Tests that passed before and do not pass now. A test-file test that is missing now (its module no longer
    imports) is lost too; a docstring example that is gone is not."""
    return [n for n in before if now.get(n) != "passed" and (n in now or not n.startswith("more_itertools/"))]


# ------------------------------------------------------------------------------------------ the free check

def check_item(client, item: dict, run: str = "free") -> dict:
    """Three runs of the whole suite: the old suite on the old code (what passed before the fix), the fix's tests on
    the old code (they must fail), and the fix's tests on the fixed code (they must pass)."""
    a, b, c = container(client, item, [full("parent", "parent"), full("parent", "merge"), full("merge", "merge")],
                        run, role="free")
    A, B, C = a["outcomes"], b["outcomes"], c["outcomes"]
    f2p = sorted(n for n, v in C.items() if v == "passed" and B.get(n) in FAILED)
    p2p = sorted(n for n, v in C.items() if v == "passed" and B.get(n) == "passed")
    return {"key": item["key"], "f2p": f2p, "p2p_count": len(p2p),
            "old_pass_count": sum(v == "passed" for v in A.values()),
            "gold_broke": sorted(n for n, v in B.items() if v == "passed" and C.get(n) != "passed"),
            "fail_both": sorted(n for n, v in C.items() if v in FAILED and B.get(n) in FAILED),
            "counts": {k: dict(Counter(v.values())) for k, v in (("old", A), ("before", B), ("after", C))},
            "stopped": [a["stopped"], b["stopped"], c["stopped"]],
            "qualifies": bool(f2p) and not any((a["stopped"], b["stopped"], c["stopped"])),
            "outcomes": {k: base64.b64encode(gzip.compress(json.dumps(v, sort_keys=True).encode(), mtime=0)).decode()
                         for k, v in (("old", A), ("before", B), ("after", C))}}


def outcomes(check: dict, which: str) -> dict[str, str]:
    """One of a free check's three outcome maps: old, before or after."""
    return json.loads(gzip.decompress(base64.b64decode(check["outcomes"][which])))


def baseline(check: dict) -> dict[str, list[str]]:
    """What a patch is held to: the fix's failing tests, the tests that pass before and after the fix, and the old
    suite's passing tests."""
    before, after, old = outcomes(check, "before"), outcomes(check, "after"), outcomes(check, "old")
    return {"f2p": check["f2p"],
            "p2p": sorted(n for n, v in after.items() if v == "passed" and before.get(n) == "passed"),
            "old_pass": sorted(n for n, v in old.items() if v == "passed")}


def patch_lines(old: dict[str, str], new: dict[str, str]) -> int:
    """Lines added plus lines removed across the package's source."""
    n = 0
    for p in sorted(set(old) | set(new)):
        a, b = old.get(p, "").split("\n"), new.get(p, "").split("\n")
        n += sum(1 for line in difflib.unified_diff(a, b, lineterm="", n=0)
                 if line[:1] in "+-" and not line.startswith(("+++", "---")))
    return n


def diff_text(old: dict[str, str], new: dict[str, str]) -> str:
    out = []
    for p in sorted(set(old) | set(new)):
        if old.get(p) != new.get(p):
            out += difflib.unified_diff(old.get(p, "").split("\n"), new.get(p, "").split("\n"), f"a/{p}", f"b/{p}",
                                        lineterm="", n=2)
    return "\n".join(out)


def load_candidates() -> list[dict]:
    """The candidates, built once from the clone and the GitHub texts, then read from the saved file."""
    path = fetch.chapter_dir(CHAPTER) / "candidates.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    rows = candidates()
    fetch.save_json(CHAPTER, "candidates.json", rows, source=REPO_URL, license="MIT (code); issue texts belong to "
                    "their authors", note="bug fixes merged in 2026 that close an issue, with the issue's text, read "
                    "from the clone with git and from GitHub's public API")
    return rows


def free_check(client, n: int = N_ITEMS, workers: int = 4, run: str = "free") -> dict:
    """The sample rule (D35): the newest bug fixes, in order, until n of them have tests that fail before the fix
    and pass after it in the container. Saved, with every checked fix's three outcome maps."""
    path = fetch.chapter_dir(CHAPTER) / "free_check.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    from concurrent.futures import ThreadPoolExecutor

    rows, checked = load_candidates(), {}
    prepare(client, rows)
    i = 0
    while sum(c["qualifies"] for c in checked.values()) < n and i < len(rows):
        need = n - sum(c["qualifies"] for c in checked.values())
        batch = rows[i:i + need]
        with ThreadPoolExecutor(workers) as pool:
            for item, c in zip(batch, pool.map(lambda it: check_item(client, it, run), batch)):
                checked[item["key"]] = c
        i += len(batch)
    sample = [r["key"] for r in rows if checked.get(r["key"], {}).get("qualifies")][:n]
    out = {"sample": sample, "checked": checked}
    fetch.save_json(CHAPTER, "free_check.json", out, source=REPO_URL, license="MIT",
                    note="the newest bug fixes' own tests run in Anthropic's code execution container before and "
                         "after each fix; computed here")
    return out


# ------------------------------------------------------------------------------------------ design 1: one call

ONE_SHOT = ("You fix reported issues in more-itertools, a Python library of iterator tools. You get an issue and the "
            "package's source files. Reply with the changes that fix the issue, as exact text replacements: each "
            "edit names a file, the exact text to replace, which must appear exactly once in that file, and the new "
            "text. Change only what the fix needs.")


def one_shot_schema(paths: list[str]) -> dict:
    edit = {"type": "object", "additionalProperties": False, "required": ["path", "old", "new"],
            "properties": {"path": {"type": "string", "enum": paths}, "old": {"type": "string"},
                           "new": {"type": "string"}}}
    return {"type": "object", "additionalProperties": False, "required": ["edits", "summary"],
            "properties": {"edits": {"type": "array", "items": edit}, "summary": {"type": "string"}}}


def apply_edits(files: dict[str, str], edits: list[dict]) -> tuple[dict[str, str], list[str]]:
    """Exact-text replacements, each applied only when its old text appears exactly once."""
    out, problems = dict(files), []
    for e in edits:
        n = out.get(e["path"], "").count(e["old"]) if e["old"] else 0
        if n != 1:
            problems.append(f"{e['path']}: the old text appears {n} times")
            continue
        out[e["path"]] = out[e["path"]].replace(e["old"], e["new"], 1)
    return out, problems


def one_shot(client, item: dict, run: str) -> dict:
    """One call with the issue and the whole package source writes the patch. Nothing runs."""
    src = source_files(snapshot(item["parent"]))
    body = "\n\n".join(f"=== {p} ===\n{t}" for p, t in sorted(src.items()))
    r = client.create({"model": config.HAIKU, "system": ONE_SHOT, "max_tokens": MAX_TOKENS,
                       "messages": [{"role": "user",
                                     "content": f"{issue_text(item)}\n\nThe package's source:\n\n{body}"}],
                       "output_config": {"effort": "medium", "format": {"type": "json_schema",
                                                                        "schema": one_shot_schema(sorted(src))}}},
                      role="one_shot", run=run)
    reply = r.json() or {"edits": [], "summary": ""}
    after, problems = apply_edits(src, reply.get("edits") or [])
    return {"source": after, "edits": len(reply.get("edits") or []), "edit_problems": problems,
            "summary": reply.get("summary", ""), "calls": [], **_usage([r])}


# ------------------------------------------------------------------------------------------ designs 2 and 3: agents

BASE = ("You fix reported issues in more-itertools, a Python library of iterator tools: the package is in "
        "more_itertools/ and its tests are in tests/. The repository is checked out at the commit where the issue was "
        "reported. Find the code responsible and change it so the issue is fixed, keeping every existing test "
        "passing. Use list_files, grep and read_file to find the code, edit_file to change it, and run_tests to run "
        "tests with pytest in a sandbox. The existing test files cannot be changed, but you may add new test files "
        "under tests/. Call finish when the fix is complete.")
REPRO = BASE + (" Work in two steps. First reproduce the issue: write a test in tests/test_issue.py that fails "
                 "because of the issue, and run it to see it fail. The package's files stay locked until a run of "
                 "that test fails. Then fix the package. When you call finish, the fix is checked: your test must "
                 "fail on the original code and pass on yours, and every test that passed before must still pass. If "
                 "the check fails, you get the problems back and can keep working, up to 6 checks.")
CUT = ("Your reply reached the output limit of {n:,} tokens before this call was complete, so it did not run. Make "
       "the call again with less in it.")


def changed(item: dict, copy: dict[str, str]) -> dict[str, str]:
    """The working copy's files that differ from the repository before the fix, new test files included."""
    base = snapshot(item["parent"])
    return {p: t for p, t in copy.items() if base.get(p) != t}


def summary(outcomes: dict[str, str], report: str, limit: int = 2500) -> str:
    """A test run as the agent sees it: counts, the tests not passing, and pytest's short tracebacks."""
    c = Counter(outcomes.values())
    bad = sorted(n for n, v in outcomes.items() if v in FAILED)
    head = (f"{c.get('passed', 0)} passed, {c.get('failed', 0)} failed, {c.get('error', 0)} errors, "
            f"{c.get('skipped', 0)} skipped") if outcomes else "no tests ran"
    more = ("\nNot passing: " + ", ".join(bad[:15]) + (f" and {len(bad) - 15} more" if len(bad) > 15 else "")
            if bad else "")
    return head + more + (("\n\n" + report[-limit:]) if (bad or not outcomes) and report else "")


def agent_tools(client, item: dict, copy: dict[str, str], state: dict, run: str, gate=None) -> Toolset:
    """list_files, grep, read_file, edit_file, run_tests and finish over one working copy. With a gate, the package
    stays locked until tests/test_issue.py fails on the original code, and finish runs the gate."""
    base = snapshot(item["parent"])

    @tool
    def list_files() -> str:
        """List the repository's files with their line counts."""
        return "\n".join(f"{p} ({t.count(chr(10)) + 1} lines)" for p, t in sorted(copy.items()))

    @tool
    def grep(pattern: str, path: str = "") -> str:
        """Search files for a regular expression and show the matching lines with their numbers.

        pattern: a Python regular expression
        path: one file to search, or empty to search every file
        """
        try:
            rx = re.compile(pattern)
        except re.error as e:
            return f"bad pattern: {e}"
        hits = [f"{p}:{i}: {line.strip()[:160]}" for p in sorted(copy) if not path or p == path
                for i, line in enumerate(copy[p].split("\n"), 1) if rx.search(line)]
        more = f"\n[{len(hits) - 60} more matches]" if len(hits) > 60 else ""
        return "\n".join(hits[:60]) + more if hits else "no matches"

    @tool
    def read_file(path: str, start: int = 1, end: int = 0) -> str:
        """Read part of a file, with line numbers.

        path: a file, such as more_itertools/more.py
        start: first line to show (default 1)
        end: last line to show (default and at most: 300 lines from start)
        """
        if path not in copy:
            return f"no such file: {path}"
        rows = copy[path].split("\n")
        first = max(1, start)
        last = min(len(rows), end if end else first + 299, first + 299)
        body = "\n".join(f"{i:>5}  {rows[i - 1]}" for i in range(first, last + 1))
        return body + f"\n[lines {first} to {last} of {len(rows)}]"

    @tool
    def edit_file(path: str, old: str, new: str) -> str:
        """Replace one exact piece of a file's text with new text. To create a new test file, give its path under
        tests/ and an empty old text.

        path: the file to change, such as more_itertools/more.py
        old: the exact text to replace, which must appear exactly once in the file (empty for a new file)
        new: the text to put in its place
        """
        mine = path.startswith("tests/") and path not in base and path.endswith(".py")
        if not (path in base and path.startswith("more_itertools/")) and not mine:
            return f"refused: {path} cannot be changed (existing test files are read-only)"
        if gate and path.startswith("more_itertools/") and not state["reproduced"]:
            return "refused: the package stays locked until a run of tests/test_issue.py fails on the original code"
        if not old:
            if path in copy:
                return f"refused: {path} exists, so give the exact text to replace"
            text = new
        else:
            n = copy.get(path, "").count(old)
            if n != 1:
                return f"refused: the old text appears {n} times in {path}, and it must appear exactly once"
            text = copy[path].replace(old, new, 1)
        if path.endswith(".py"):
            try:
                ast.parse(text)
            except SyntaxError as e:
                return f"refused: the file would not parse ({e.msg} on line {e.lineno})"
        copy[path] = text
        return f"edited {path}"

    @tool
    def run_tests(tests: str = "tests", keyword: str = "", doctests: bool = False) -> str:
        """Run tests with pytest in a sandbox, on the files as they now read.

        tests: test paths or test ids under tests/, separated by spaces, such as tests/test_issue.py or tests/test_more.py::ChunkedTests (default: every test)
        keyword: an optional pytest -k expression
        doctests: also run the examples in the package's docstrings
        """
        paths = tests.split() or ["tests"]
        if any(not (p == "tests" or p.startswith("tests/")) for p in paths):
            return "refused: give test paths or test ids under tests/"
        files = changed(item, copy)
        got = container(client, item, [{"source": "parent", "tests": "parent", "files": files, "paths": paths,
                                         "keyword": keyword, "doctests": doctests, "tb": True}], run,
                        role="run_tests")[0]
        state["test_runs"] += 1
        out = summary(got["outcomes"], got["report"]) + (" (stopped at the time limit)" if got["stopped"] else "")
        if gate and not state["reproduced"] and not any(p.startswith("more_itertools/") for p in files):
            mine = [v for n, v in got["outcomes"].items() if n.startswith(ISSUE_FILE)]
            if "failed" in mine:
                state["reproduced"] = True
                out += "\n\nReproduced: a test in tests/test_issue.py fails on the original code. The package is open."
            elif any(p.startswith(ISSUE_FILE) or p == "tests" for p in paths):
                out += ("\n\nThe package stays locked: no test in tests/test_issue.py failed on the original code "
                        "(a test file that does not import does not count).")
        return out

    @tool
    def finish(summary: str) -> str:
        """Say the fix is complete.

        summary: one or two sentences on what was wrong and what you changed
        """
        state["summary"] = summary
        if gate is None:
            state["done"] = True
            return "accepted"
        return gate(copy)

    return Toolset([list_files, grep, read_file, edit_file, run_tests, finish])


def make_gate(client, item: dict, old_pass: list[str], state: dict, run: str):
    """The acceptance check of design 3: the reproduction test fails on the original code and passes on the fixed
    code, and every test that passed before still passes. At most GATE_ROUNDS checks."""

    def gate(copy: dict[str, str]) -> str:
        if not state["reproduced"]:
            return "refused: reproduce the issue first (a failing test in tests/test_issue.py)"
        test = copy.get(ISSUE_FILE, "")
        src = {p: t for p, t in changed(item, copy).items() if p.startswith("more_itertools/")}
        r1, r2 = container(client, item, [
            {"source": "parent", "tests": "parent", "files": {ISSUE_FILE: test}, "paths": [ISSUE_FILE]},
            dict(full("parent", "parent", dict(src, **{ISSUE_FILE: test})), tb=True)], run, role="gate")
        mine = {n: v for n, v in r2["outcomes"].items() if n.startswith(ISSUE_FILE)}
        problems = []
        if "failed" not in [v for n, v in r1["outcomes"].items() if n.startswith(ISSUE_FILE)]:
            problems.append("your test does not fail on the original code, so it does not reproduce the issue")
        if not mine or any(v != "passed" for v in mine.values()):
            problems.append("your test does not pass on your code: " +
                            ", ".join(n for n, v in sorted(mine.items()) if v != "passed"))
        gone = lost(old_pass, r2["outcomes"])
        if gone:
            problems.append(f"{len(gone)} tests that passed before now fail: " + ", ".join(gone[:10]))
        state["rounds"] += 1
        state["checks"].append(problems)
        if not problems:
            state["done"] = state["accepted"] = True
            return "accepted: the check passed"
        if state["rounds"] >= GATE_ROUNDS:
            state["done"] = True
            return "The check failed for the last time:\n- " + "\n- ".join(problems)
        tail = r2["report"][-2000:] if gone or any(v != "passed" for v in mine.values()) else ""
        return "The check failed:\n- " + "\n- ".join(problems) + ("\n\n" + tail if tail else "")

    return gate


def agent(client, item: dict, run: str, reproduce: bool, old_pass: list[str]) -> dict:
    """One session of design 2 (reproduce False) or design 3 (reproduce True), until finish is accepted, the gate
    runs out, or MAX_REQUESTS requests are used."""
    copy = dict(snapshot(item["parent"]))
    state = {"reproduced": False, "done": False, "accepted": False, "rounds": 0, "checks": [], "test_runs": 0,
             "summary": ""}
    gate = make_gate(client, item, old_pass, state, run) if reproduce else None
    tools = agent_tools(client, item, copy, state, run, gate)
    msgs, replies, calls, nudges = [{"role": "user", "content": issue_text(item)}], [], [], 0
    for _ in range(MAX_REQUESTS):
        r = client.create({"model": config.HAIKU, "system": REPRO if reproduce else BASE, "messages": list(msgs),
                           "max_tokens": MAX_TOKENS, "output_config": {"effort": "medium"}, "tools": tools.claude(),
                           "cache_control": CACHING}, role="repro" if reproduce else "agent", run=run)
        replies.append(r)
        msgs.append({"role": "assistant", "content": r.content})
        cut = [b for b in r.content if b.get("type") == "tool_use"] if r.stop_reason == "max_tokens" else []
        if cut:
            calls += [{"request": len(replies), "name": b.get("name"), "args": {}, "result": "cut off"} for b in cut]
            msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": b["id"], "is_error": True,
                                                      "content": CUT.format(n=MAX_TOKENS)} for b in cut]})
            continue
        if r.stop_reason == "tool_use":
            results = []
            for call in r.tool_calls:
                text, is_error = tools.run(call["name"], call["arguments"])
                args = {k: (v if len(str(v)) < 200 else str(v)[:200] + "...")
                        for k, v in (call["arguments"] or {}).items()}
                calls.append({"request": len(replies), "name": call["name"], "args": args, "result": text[:400]})
                results.append({"type": "tool_result", "tool_use_id": call["id"], "content": text,
                                **({"is_error": True} if is_error else {})})
            if state["done"]:
                break
            msgs.append({"role": "user", "content": results})
            continue
        if r.stop_reason == "pause_turn":
            continue
        nudges += 1
        if nudges > 3:
            break
        msgs.append({"role": "user", "content": "Keep going with the tools, and call finish when the fix is complete."})
    return {"source": source_files(copy), "test": copy.get(ISSUE_FILE, ""), "calls": calls,
            "accepted": state["accepted"], "finished": state["done"], "rounds": state["rounds"],
            "checks": state["checks"], "reproduced": state["reproduced"], "test_runs": state["test_runs"],
            "summary": state["summary"], **_usage(replies)}


# ------------------------------------------------------------------------------------------ the score

def score(client, item: dict, base: dict, out: dict, run: str = "score") -> dict:
    """Independent of every design: the fix's own tests, never shown to any design, run on the patched package, as
    SWE-bench scores. Resolved when every test the fix made pass now passes and no test that passed before and after
    the fix fails. For design 3, its reproduction test is also run on the real fix, to see if it failed for the
    issue's reason."""
    src = source_files(snapshot(item["parent"]))
    edits = {p: t for p, t in out["source"].items() if src.get(p) != t}
    runs = [full("parent", "merge", edits)]
    if out.get("test"):
        runs.append({"source": "merge", "tests": "parent", "files": {ISSUE_FILE: out["test"]}, "paths": [ISSUE_FILE]})
    got = container(client, item, runs, run, role="score")
    s = got[0]["outcomes"]
    f2p_pass = [n for n in base["f2p"] if s.get(n) == "passed"]
    gone = lost(base["p2p"], s)
    res = {"resolved": len(f2p_pass) == len(base["f2p"]) and not gone, "f2p_passed": len(f2p_pass),
           "f2p": len(base["f2p"]), "p2p_lost": gone, "patch_lines": patch_lines(src, out["source"]),
           "files_changed": sorted(edits)}
    if out.get("test"):
        mine = [v for n, v in got[1]["outcomes"].items() if n.startswith(ISSUE_FILE)]
        res["repro_passes_on_fix"] = bool(mine) and all(v == "passed" for v in mine)
    return res


# ------------------------------------------------------------------------------------------ the run

DESIGNS = ["one_shot", "agent", "repro"]


def run_designs(client, run: str = "main", first_only: bool = False, workers: int = 4) -> dict:
    """The three designs on every fix in the sample, each patch scored, saved to runs/results/ch16.json (or
    ch16_first.json for item 1 alone)."""
    from concurrent.futures import ThreadPoolExecutor

    check = free_check(client)
    rows = {r["key"]: r for r in load_candidates()}
    sample = [rows[k] for k in check["sample"]][:1 if first_only else None]
    prepare(client, sample)

    def one(item):
        base = baseline(check["checked"][item["key"]])
        out = {}
        for d in DESIGNS:
            label = f"{run}-{d}"                     # a ledger label only: the cache key ignores it
            r = one_shot(client, item, label) if d == "one_shot" else \
                agent(client, item, label, d == "repro", base["old_pass"])
            r["score"] = score(client, item, base, r, run=f"{label}-score")
            r["diff"] = diff_text(source_files(snapshot(item["parent"])), r["source"])
            r.pop("source")
            out[d] = r
        return item["key"], out

    with ThreadPoolExecutor(workers) as pool:
        items = dict(pool.map(one, sample))
    res = {"items": items, "sample": [i["key"] for i in sample]}
    name = "ch16_first.json" if first_only else "ch16.json"
    (config.RUNS / "results" / name).write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    return res


def spent(run: str = "main") -> dict[str, dict[str, float]]:
    """What each design spent when it ran, by role, from the ledger: model requests, test runs, gate checks and
    scoring. Replays cost nothing and are not counted."""
    import sqlite3

    db = sqlite3.connect(config.RUNS / "ledger.sqlite")
    out: dict[str, dict[str, float]] = {}
    for label, role, usd in db.execute("select run, role, sum(cost) from ledger where chapter = ? and cached = 0 "
                                       "and run like ? group by run, role", (CHAPTER, f"{run}-%")):
        design = label[len(run) + 1:].removesuffix("-score")
        out.setdefault(design, {})[role] = round(usd, 6)
    return out
