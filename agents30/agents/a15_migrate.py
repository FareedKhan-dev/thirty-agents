"""Chapter 15: a migration harness across sessions, for a change too long for one session.

Moving a test suite from unittest to pytest touches every test file, and one long session has to carry all of them:
its context passes the point where a cheap model's price rises, it gets compacted, and a crash loses everything done
so far. The harness keeps the state outside the model, as Anthropic's harness for long-running agents and Airbnb's
migration pipeline do: a backlog with a status for every file, a progress file of short notes, a fresh session per
file, gates a file must pass before it is committed, and a commit log a restart reads to resume.

The suite is bottle 0.13.5's (Marcel Hellkamp and contributors, MIT): 25 unittest test files. Nothing from bottle
runs on this machine: every test runs in Anthropic's code execution container, through chapter 13's runner.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import random
import tarfile
import textwrap
import tokenize
from pathlib import Path

from .. import config, fetch
from ..tools import Toolset, tool
from .a13_review import _usage, run_command      # chapter 13's runner and its usage tally
from .a14_tests import PLUGIN, mutate            # chapter 14's pytest plugin and mutator

CHAPTER = "ch15"
VERSION = "0.13.5"
ARCHIVE = f"https://codeload.github.com/bottlepy/bottle/tar.gz/refs/tags/{VERSION}"
WHEELS = {
    "unittest2pytest-0.6-py3-none-any.whl": "https://files.pythonhosted.org/packages/9f/36/4fe28a2e9b6618245761d9cd4e"
                                            "13e6c9d1aa6c8019ae5d6d7a492f8027b2/unittest2pytest-0.6-py3-none-any.whl",
    "fissix-26.10.29-py3-none-any.whl": "https://files.pythonhosted.org/packages/78/62/088c808a2fc4a9f1b6499aee5e3c3c04"
                                        "bcada4a08caaa549f5d6843a676f/fissix-26.10.29-py3-none-any.whl",
}
N_MUTANTS = 40
COMPACT_AT = 100_000
HARNESS_TURNS = 16
LONG_TURNS = 300
GATE_ROUNDS = 3
GUIDE_CHARS = 2500
MAX_TOKENS = 32000


# ------------------------------------------------------------------------------------------ the suite

def files() -> dict[str, str]:
    """bottle.py and its test folder, read from the release archive as text. Nothing here imports or runs them."""
    path = fetch.get_file(CHAPTER, ARCHIVE, f"bottle-{VERSION}.tar.gz", license="MIT",
                          note=f"bottle {VERSION} (commit e76044bced5e, released Nov 28 2026), GitHub source archive; "
                               "read as text, run only in Anthropic's code execution container")
    root = f"bottle-{VERSION}/"
    out = {}
    with tarfile.open(path) as t:
        for m in t.getmembers():
            name = m.name[len(root):]
            if m.isfile() and (name == "bottle.py" or (name.startswith("test/") and name.endswith((".py", ".tpl")))):
                out[name] = t.extractfile(m).read().decode("utf-8")
    return out


def test_files(fs: dict[str, str]) -> list[str]:
    return sorted(p for p in fs if p.startswith("test/test_"))


def unittest_calls(text: str) -> int:
    """unittest assertion calls in a file: self.assert..., self.fail... and the like."""
    return sum(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and
               n.func.attr.startswith(("assert", "fail")) for n in ast.walk(ast.parse(text)))


# ------------------------------------------------------------------------------------------ running tests in the container

RUNNER15 = '''import glob, json, os, shutil, subprocess, sys

PLUGIN = PLUGIN_TEXT
INPUT = os.environ.get("CH15_INPUT", "/files/input")
W = os.environ.get("CH15_WORK", "/tmp/w")


def find(name):
    return glob.glob(os.path.join(INPUT, "**", name), recursive=True)[0]


def write(path, text):
    full = os.path.join(W, path)
    os.makedirs(os.path.dirname(full) or W, exist_ok=True)
    with open(full, "w", encoding="utf-8") as f:
        f.write(text)


job = json.load(open(find(sys.argv[1]), encoding="utf-8"))
shutil.rmtree(W, ignore_errors=True)
for path, text in json.load(open(find("bottle_bundle.json"), encoding="utf-8")).items():
    write(path, text)
for path, text in job["files"].items():
    write(path, text)
write("conftest.py", PLUGIN)
write("pytest.ini", "[pytest]\\naddopts = -p no:cacheprovider\\n")
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
deps = glob.glob(os.path.join(INPUT, "**", "deps15.json"), recursive=True)
if deps:                                         # test-only packages the container lacks, installed offline
    import base64
    os.makedirs("/tmp/deps-wheels", exist_ok=True)
    wheels = []
    for name, blob in json.load(open(deps[0], encoding="utf-8")).items():
        wheels.append(os.path.join("/tmp/deps-wheels", name))
        with open(wheels[-1], "wb") as f:
            f.write(base64.b64decode(blob))
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--target", "/tmp/deps",
                    *wheels], capture_output=True, text=True, timeout=300)
    ENV["PYTHONPATH"] = "/tmp/deps"
BOTTLE = open(os.path.join(W, "bottle.py"), encoding="utf-8").read()


def pytest(args, cov=False, tb=False, timeout=600):
    """One fresh pytest process: each test's outcome, pytest's own report, and whether it ran past its limit."""
    log = os.path.join(W, "outcomes.jsonl")
    if os.path.exists(log):
        os.remove(log)
    cmd = [sys.executable, "-m"]
    if cov:
        cmd += ["coverage", "run", "--data-file", ".cov", "--include", "bottle.py", "-m"]
    cmd += ["pytest", "-q", "--tb=short" if tb else "--tb=no", "--continue-on-collection-errors", *args]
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


if job["phase"] == "run":
    outcomes, report, stopped = pytest(job["paths"], tb=True)
    print(json.dumps({"kind": "run", "outcomes": outcomes, "stopped": stopped, "report": report[-6000:]}),
          flush=True)
elif job["phase"] == "coverage":
    outcomes, report, stopped = pytest(job["paths"], cov=True)
    subprocess.run([sys.executable, "-m", "coverage", "json", "--data-file", ".cov", "-o", "cov.json"], cwd=W,
                   env=ENV, capture_output=True, text=True, timeout=300)
    lines = json.load(open(os.path.join(W, "cov.json"), encoding="utf-8"))["files"]["bottle.py"]["executed_lines"]
    print(json.dumps({"kind": "coverage", "outcomes": outcomes, "stopped": stopped, "lines": lines}), flush=True)
elif job["phase"] == "mutants":
    lines = BOTTLE.split("\\n")
    for m in job["mutants"]:
        write("bottle.py", "\\n".join(lines[:m["start"] - 1] + [m["text"]] + lines[m["end"]:]))
        outcomes, report, stopped = pytest(job["paths"], timeout=240)
        print(json.dumps({"kind": "mutant", "id": m["id"], "stopped": stopped,
                          "failed": sorted(n for n, v in outcomes.items() if v in ("failed", "error"))}), flush=True)
    write("bottle.py", BOTTLE)
elif job["phase"] == "codemod":
    import base64
    os.makedirs("/tmp/wheels", exist_ok=True)
    wheels = []
    for name, blob in json.load(open(find("wheels15.json"), encoding="utf-8")).items():
        wheels.append(os.path.join("/tmp/wheels", name))
        with open(wheels[-1], "wb") as f:
            f.write(base64.b64decode(blob))
    p = subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--target", "/tmp/u2p",
                        *wheels], capture_output=True, text=True, timeout=300)
    print(json.dumps({"kind": "install", "code": p.returncode, "report": (p.stdout + p.stderr)[-1500:]}), flush=True)
    p = subprocess.run([sys.executable, "-m", "unittest2pytest", "-w", "-n", *job["paths"]], cwd=W,
                       env=dict(ENV, PYTHONPATH="/tmp/u2p"), capture_output=True, text=True, timeout=600)
    print(json.dumps({"kind": "codemod", "code": p.returncode, "report": (p.stdout + p.stderr)[-3000:]}), flush=True)
    for path in job["paths"]:
        print(json.dumps({"kind": "file", "path": path, "text": open(os.path.join(W, path), encoding="utf-8").read()}),
              flush=True)
'''.replace("PLUGIN_TEXT", repr(PLUGIN))


def bundle(fs: dict[str, str]) -> bytes:
    """bottle.py and the original test folder as one JSON file, uploaded once and laid out fresh in every container."""
    return json.dumps(fs, sort_keys=True).encode()


DEPS = {"mako-1.4.3-py3-none-any.whl": "https://files.pythonhosted.org/packages/6d/a0/053d6af3e8f871e0073b4a36732d9e"
                                       "65be77a72e5434c31b94f6af78a6bb/mako-1.4.3-py3-none-any.whl"}


def deps() -> bytes:
    """mako, which test/test_mako.py needs and the container lacks, as one JSON file of base64 wheels."""
    import base64

    return json.dumps({name: base64.b64encode(fetch.get_file(CHAPTER, url, name, license="MIT",
                                                             note="installed only inside the container").read_bytes())
                       .decode() for name, url in DEPS.items()}, sort_keys=True).encode()


def prepare(client, fs: dict[str, str]) -> None:
    """Upload the runner, the bundle and the test-only packages once, before sessions run side by side, so every
    request names the same file ids and replays from the cache."""
    client.upload("runner15.py", RUNNER15.encode())
    client.upload("bottle_bundle.json", bundle(fs))
    client.upload("deps15.json", deps())


def container(client, fs: dict[str, str], spec: dict, run: str, role: str = "container",
              extra: dict[str, bytes] | None = None) -> list[dict]:
    """One job in a fresh container. The job file is named by its content, so the same job always makes the same
    request, whichever run asks for it."""
    body = json.dumps(spec, sort_keys=True).encode()
    name = f"job15_{hashlib.sha256(body).hexdigest()[:16]}.json"
    command = f"python3 $(find /files/input -name runner15.py | head -1) {name}"
    files = {"runner15.py": RUNNER15.encode(), "bottle_bundle.json": bundle(fs), "deps15.json": deps(), name: body,
             **(extra or {})}
    text, exact, error = run_command(client, command, files, run, role=role)
    if not exact:
        raise RuntimeError(f"the model did not run the command as written for {name}")
    got = [json.loads(line) for line in text.splitlines() if line.startswith("{")]
    if not got:
        raise RuntimeError(f"no result for {name}: {error or 'empty output'}")
    return got


def counts(outcomes: dict[str, str], path: str) -> dict:
    """One test file's results in a run: tests collected, passed, failed, skipped, and errors (collection or setup)."""
    mine = [v for n, v in outcomes.items() if n == path or n.startswith(path + "::")]
    collect_error = outcomes.get(path) == "error"
    return {"collected": 0 if collect_error else len(mine), "passed": mine.count("passed"),
            "failed": mine.count("failed"), "skipped": mine.count("skipped"),
            "errors": mine.count("error")}


def run_file(client, fs: dict[str, str], path: str, text: str, run: str) -> dict:
    """One test file, as it now reads, run in the container: its counts, and pytest's short tracebacks."""
    got = container(client, fs, {"phase": "run", "files": {path: text}, "paths": [path]}, run, role="run_tests")[0]
    return {"counts": counts(got["outcomes"], path), "stopped": got["stopped"], "report": got["report"]}


# ------------------------------------------------------------------------------------------ mutants of bottle.py

def bottle_mutants(text: str, covered: set[int], n: int = N_MUTANTS) -> list[dict]:
    """n one-change mutants of bottle.py from chapter 14's mutator, each on a line the original suite runs, at most
    two per function or method, drawn with seed 0."""
    tree, lines, sites = ast.parse(text), text.split("\n"), []
    owners = [tree] + [c for c in ast.walk(tree) if isinstance(c, ast.ClassDef)]
    for fn in [f for o in owners for f in o.body if isinstance(f, ast.FunctionDef)]:
        start = min([fn.lineno] + [d.lineno for d in fn.decorator_list])
        src = textwrap.dedent("\n".join(lines[start - 1:fn.end_lineno]))
        try:
            base = ast.unparse(ast.parse(src))
        except SyntaxError:
            continue                                   # a string that dedent cannot shift; leave the function out
        seen, k = {base}, 0
        while (m := mutate(src, k)) is not None:
            what, line, new = m
            if start + line - 1 in covered and new not in seen:
                seen.add(new)
                sites.append({"function": fn.name, "start": start, "end": fn.end_lineno, "line": start + line - 1,
                              "change": what, "text": textwrap.indent(new, " " * fn.col_offset)})
            k += 1
    random.Random(config.SEED).shuffle(sites)
    out, per = [], {}
    for s in sites:
        key = (s["start"], s["end"])
        if per.get(key, 0) < 2 and len(out) < n:
            per[key] = per.get(key, 0) + 1
            out.append(dict(s, id=f"bottle-m{len(out) + 1}"))
    return out


# ------------------------------------------------------------------------------------------ the tools every model design gets

RULES = ("You are migrating the test suite of bottle, a Python web framework, from unittest to pytest. Rewrite each "
         "test file in pytest style: plain functions or plain classes, plain assert statements, pytest.raises for "
         "expected errors, and pytest fixtures in place of setUp and tearDown. A migrated file must not import "
         "unittest or define classes that derive from unittest.TestCase or from tools.ServerTestBase. It may import "
         "bottle and the plain helpers in test/tools.py, and it must stand alone: change no other file. Keep every "
         "test and every check: pytest must collect as many tests as from the original, every test that passed must "
         "still pass, and every skipped test must still be skipped. Use read_file to read files, write_file to save a "
         "migrated file, and run_tests to run a test file in a sandbox where bottle is installed.")


def workspace_tools(client, fs: dict[str, str], copy: dict[str, str], writable: set[str], run: str,
                    finish_fn) -> Toolset:
    """read_file, write_file, run_tests and finish over one working copy of the test folder."""

    @tool
    def read_file(path: str, start: int = 1, end: int = 0) -> str:
        """Read a file from the repository, with line numbers.

        path: bottle.py or a file under test/, such as test/tools.py
        start: first line to show (default 1)
        end: last line to show (default: up to 400 lines from start)
        """
        if path not in copy:
            return f"no such file: {path}. Test files: {', '.join(p for p in sorted(copy) if p.startswith('test/'))}"
        rows = copy[path].split("\n")
        last = min(len(rows), end if end else start + 399)
        body = "\n".join(f"{i:>5}  {rows[i - 1]}" for i in range(max(1, start), last + 1))
        more = f"\n[lines {start} to {last} of {len(rows)}]" if last < len(rows) or start > 1 else ""
        return body + more

    @tool
    def write_file(path: str, content: str) -> str:
        """Save the whole new content of a test file you are migrating.

        path: the test file, such as test/test_mdict.py
        content: the complete migrated file
        """
        if path not in writable:
            return f"refused: {path} is not a file you may change here"
        try:
            ast.parse(content)
        except SyntaxError as e:
            return f"refused: the content does not parse ({e.msg} on line {e.lineno})"
        copy[path] = content
        return f"saved {path}: {content.count(chr(10)) + 1} lines"

    @tool
    def run_tests(path: str) -> str:
        """Run one test file with pytest in the sandbox, as the file now reads, and see its results.

        path: the test file, such as test/test_mdict.py
        """
        if path not in copy or not path.startswith("test/test_"):
            return f"no such test file: {path}"
        r = run_file(client, fs, path, copy[path], run)
        c = r["counts"]
        head = (f"{path}: collected {c['collected']}, passed {c['passed']}, failed {c['failed']}, "
                f"skipped {c['skipped']}, errors {c['errors']}" + (" (stopped at the time limit)" if r["stopped"] else ""))
        return head + ("\n\n" + r["report"][-3000:] if c["failed"] or c["errors"] or not c["collected"] else "")

    @tool
    def finish(note: str) -> str:
        """Say you are done, with one short note for whoever works on the next files.

        note: one or two sentences: what you did and anything the next sessions should know
        """
        return finish_fn(note)

    return Toolset([read_file, write_file, run_tests, finish])


# ------------------------------------------------------------------------------------------ a session

def prompt_tokens(usage: dict) -> int:
    """Every input token a response read, cached or not, summed over its steps (a compaction is a step of its own)."""
    steps = usage.get("iterations") or [usage]
    return sum((s.get("input_tokens") or 0) + (s.get("cache_read_input_tokens") or 0) +
               (s.get("cache_creation_input_tokens") or 0) for s in steps)


def compacted(usage: dict) -> bool:
    return any(s.get("type") == "compaction" for s in usage.get("iterations") or [])


CUT = ("Your reply reached the output limit of {n:,} tokens before this call was complete, so it did not run. "
       "Make the call again with less in it.")


def session(client, *, user: str, tools: Toolset, run: str, role: str, max_turns: int, done, extra: dict | None = None):
    """One conversation: the model works with the tools until `done()` turns true, the turns run out, or it stops
    three times without finishing. A tool call cut off at the output limit is answered with an error, since it cannot
    run. Returns the replies and the tool calls, in order."""
    msgs, replies, calls, nudges = [{"role": "user", "content": user}], [], [], 0
    for _ in range(max_turns):
        params = {"model": config.HAIKU, "system": RULES, "messages": list(msgs), "max_tokens": MAX_TOKENS,
                  "output_config": {"effort": "medium"}, "tools": tools.claude(), **(extra or {})}
        r = client.create(params, role=role, run=run)
        replies.append(r)
        msgs.append({"role": "assistant", "content": r.content})
        cut = [b for b in r.content if b.get("type") == "tool_use"] if r.stop_reason == "max_tokens" else []
        if cut:
            calls += [{"request": len(replies), "name": b.get("name"), "path": None, "result": "cut off"} for b in cut]
            msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": b["id"], "is_error": True,
                                                      "content": CUT.format(n=MAX_TOKENS)} for b in cut]})
            continue
        if r.stop_reason == "tool_use":
            results = []
            for call in r.tool_calls:
                text, is_error = tools.run(call["name"], call["arguments"])
                calls.append({"request": len(replies), "name": call["name"],
                              "path": (call["arguments"] or {}).get("path"), "result": text[:300]})
                results.append({"type": "tool_result", "tool_use_id": call["id"], "content": text,
                                **({"is_error": True} if is_error else {})})
            if done():
                break
            msgs.append({"role": "user", "content": results})
            continue
        if r.stop_reason == "pause_turn":
            continue
        nudges += 1
        if nudges > 3:
            break
        msgs.append({"role": "user", "content": "Keep going with the tools, and call finish when you are done."})
    return replies, calls


# ------------------------------------------------------------------------------------------ the harness

class Crash(RuntimeError):
    """The crash the harness is built to survive."""


def _save(path: Path, text: str) -> None:
    """Write a file whole or not at all: a crash mid-write leaves the old version."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    tmp.replace(path)


def unittest_left(text: str) -> list[str]:
    """The gate's check: imports of unittest, and classes derived from TestCase or from tools.ServerTestBase."""
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        return [f"the file does not parse ({e.msg})"]
    old = {"TestCase", "unittest.TestCase", "ServerTestBase", "tools.ServerTestBase"}
    left = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import) and any(a.name.split(".")[0] == "unittest" for a in n.names):
            left.append(f"import unittest on line {n.lineno}")
        elif isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "unittest":
            left.append(f"from unittest import ... on line {n.lineno}")
        elif isinstance(n, ast.ClassDef) and any(ast.unparse(b) in old for b in n.bases):
            left.append(f"class {n.name} derives from {', '.join(ast.unparse(b) for b in n.bases)} on line {n.lineno}")
    return left


def gate(client, fs: dict[str, str], path: str, text: str, original: dict, run: str) -> tuple[list[str], dict]:
    """The harness's gates for one finished file: no unittest left, and in one container run the same number of
    tests collected, passed and skipped as the original, with nothing failing."""
    problems = unittest_left(text)
    r = run_file(client, fs, path, text, run)
    c = r["counts"]
    if c["collected"] != original["collected"]:
        problems.append(f"pytest collects {c['collected']} tests and the original {original['collected']}")
    if c["failed"] or c["errors"]:
        problems.append(f"{c['failed']} tests fail and {c['errors']} have errors")
    if c["skipped"] != original["skipped"] or c["passed"] != original["passed"]:
        problems.append(f"{c['passed']} pass and {c['skipped']} are skipped, against {original['passed']} and "
                        f"{original['skipped']} in the original")
    return problems, r


def init_state(folder: Path, fs: dict[str, str], original: dict[str, dict]) -> None:
    """The first step, in code: the backlog with every file's status and original counts, the progress file and an
    empty commit log. A restart finds them and skips this."""
    if (folder / "backlog.json").exists():
        return
    backlog = [{"path": p, "status": "todo", "original": original[p]} for p in test_files(fs)]
    _save(folder / "progress.md", "# Migration progress\n")
    _save(folder / "commits.jsonl", "")
    _save(folder / "backlog.json", json.dumps(backlog, indent=1))


GUIDE = ("Before the migration starts, read test/tools.py and two test files, test/test_wsgi.py and "
         "test/test_config.py, and write a migration guide of at most {n} characters with write_guide: the "
         "conventions every migrated file should follow, such as how to replace setUp and tearDown, how to replace "
         "tools.ServerTestBase and its assertion helpers without inheriting from it, and how to keep skipped tests "
         "skipped. The sessions that migrate the files read only this guide and short notes, never this conversation.")


def initializer(client, fs: dict[str, str], folder: Path, run: str) -> str:
    """The initializer session: it reads the shared helpers and two files and writes the migration guide every later
    session starts from. Skipped when the progress file already holds a guide."""
    progress = (folder / "progress.md").read_text(encoding="utf-8")
    if "## Guide" in progress:
        return progress.split("## Guide", 1)[1].split("## Notes", 1)[0].strip()
    state = {"guide": None}

    @tool
    def write_guide(text: str) -> str:
        """Save the migration guide.

        text: the guide, at most 2,500 characters
        """
        if len(text) > GUIDE_CHARS:
            return f"too long: {len(text)} characters; the limit is {GUIDE_CHARS}"
        state["guide"] = text
        return "saved"

    reader = workspace_tools(client, fs, dict(fs), set(), run, lambda note: "")
    tools = Toolset([reader.tools["read_file"], write_guide])
    session(client, user=GUIDE.format(n=GUIDE_CHARS), tools=tools, run=run, role="initializer", max_turns=10,
            done=lambda: state["guide"] is not None)
    guide = state["guide"] or ""
    _save(folder / "progress.md", progress + f"\n## Guide\n\n{guide}\n\n## Notes\n")
    return guide


ONE_FILE = ("Migrate {path} to pytest. Under pytest the original collects {collected} tests: {passed} pass and "
            "{skipped} are skipped. It makes {calls} unittest assertion calls.\n\nThe migration guide:\n\n{guide}\n\n"
            "Notes from the sessions before you:\n{notes}\n\nSave the file with write_file and run it with run_tests. "
            "When it passes, call finish with one short note for the next sessions; the harness then checks the file.")


def migrate_file(client, fs: dict[str, str], folder: Path, item: dict, run: str) -> dict:
    """One fresh session for one file, with the harness's gates on every finish, at most GATE_ROUNDS times."""
    path, original = item["path"], item["original"]
    copy = dict(fs)
    state = {"rounds": 0, "passed": False, "problems": [], "note": "", "over": False}

    def finish_fn(note: str) -> str:
        state["rounds"] += 1
        state["note"] = note
        problems, _ = gate(client, fs, path, copy[path], original, run)
        state["problems"] = problems
        if not problems:
            state["passed"] = state["over"] = True
            return "accepted: the file passed every check"
        state["over"] = state["rounds"] >= GATE_ROUNDS
        return ("The harness checked the file and it is not done yet: " + "; ".join(problems) +
                ". Fix it, save it with write_file, and call finish again.")

    progress = (folder / "progress.md").read_text(encoding="utf-8")
    guide = progress.split("## Guide", 1)[1].split("## Notes", 1)[0].strip() if "## Guide" in progress else ""
    notes = [line for line in progress.split("## Notes", 1)[-1].splitlines() if line.startswith("- ")][-10:]
    user = ONE_FILE.format(path=path, guide=guide, notes="\n".join(notes) or "(none yet)",
                           calls=unittest_calls(fs[path]), **original)
    tools = workspace_tools(client, fs, copy, {path}, run, finish_fn)
    replies, calls = session(client, user=user, tools=tools, run=run, role="migrator", max_turns=HARNESS_TURNS,
                             done=lambda: state["over"])
    if not state["rounds"]:                     # it never called finish: the gates still decide
        state["problems"], _ = gate(client, fs, path, copy[path], original, run)
        state["passed"] = not state["problems"]
    return {"path": path, "status": "done" if state["passed"] else "failed", "text": copy[path],
            "rounds": state["rounds"], "problems": state["problems"], "note": state["note"], "calls": calls,
            "tokens": sum(prompt_tokens(r.usage) for r in replies), **_usage(replies)}


def commit(folder: Path, record: dict) -> None:
    """A finished file: the file itself, one line in the commit log, its status in the backlog and its note in the
    progress file. A crash between these steps leaves the file to be done again, never half done."""
    path = record["path"]
    if record["status"] == "done":
        _save(folder / path, record["text"])
        line = {"path": path, "sha256": hashlib.sha256(record["text"].encode()).hexdigest()[:16],
                "rounds": record["rounds"], "requests": record["requests"]}
        _save(folder / "commits.jsonl", (folder / "commits.jsonl").read_text(encoding="utf-8") + json.dumps(line) + "\n")
    backlog = json.loads((folder / "backlog.json").read_text(encoding="utf-8"))
    for item in backlog:
        if item["path"] == path:
            item["status"] = record["status"]
            item["result"] = {k: record[k] for k in ("rounds", "problems", "requests", "input_tokens", "output_tokens",
                                                     "usd", "seconds", "tokens")}
    _save(folder / "backlog.json", json.dumps(backlog, indent=1))
    note = record["note"].replace("\n", " ").strip()[:300] or ("failed: " + "; ".join(record["problems"])[:280])
    _save(folder / "progress.md", (folder / "progress.md").read_text(encoding="utf-8") + f"- {path}: {note}\n")


def run_harness(client, fs: dict[str, str], folder: Path, original: dict[str, dict], run: str,
                crash_after: int | None = None, only: list[str] | None = None) -> list[dict]:
    """The harness from wherever its files say it stopped: set up once, write the guide once, then one fresh session
    per file still to do, each committed before the next starts. `crash_after` stops it hard after that many files
    have been handled, to show the restart."""
    init_state(folder, fs, original)
    initializer(client, fs, folder, run)
    for item in json.loads((folder / "backlog.json").read_text(encoding="utf-8")):
        if item["status"] != "todo" or (only and item["path"] not in only):
            continue
        commit(folder, migrate_file(client, fs, folder, item, run))
        handled = sum(i["status"] != "todo" for i in json.loads((folder / "backlog.json").read_text(encoding="utf-8")))
        if crash_after and handled == crash_after:
            raise Crash(f"stopped after {handled} files")
    return json.loads((folder / "backlog.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------ the long session

LONG = ("Migrate these {n} test files to pytest, one after another, in this order. Under pytest the originals "
        "collect, pass and skip these numbers of tests:\n\n{table}\n\nSave each file with write_file and run it with "
        "run_tests. When every file is migrated, call finish with a short note.")


def run_long(client, fs: dict[str, str], original: dict[str, dict], run: str, paths: list[str] | None = None) -> dict:
    """One conversation migrates every file with the same tools, and the server compacts its context whenever a
    request's input reaches COMPACT_AT tokens."""
    paths = paths or test_files(fs)
    copy, state = dict(fs), {"done": False, "note": ""}

    def finish_fn(note: str) -> str:
        state["done"], state["note"] = True, note
        return "accepted"

    table = "\n".join(f"{p}: {original[p]['collected']} collected, {original[p]['passed']} pass, "
                      f"{original[p]['skipped']} skipped" for p in paths)
    extra = {"betas": ["compact-2026-01-12"],
             "context_management": {"edits": [{"type": "compact_20260112",
                                               "trigger": {"type": "input_tokens", "value": COMPACT_AT}}]}}
    tools = workspace_tools(client, fs, copy, set(paths), run, finish_fn)
    replies, calls = session(client, user=LONG.format(n=len(paths), table=table), tools=tools, run=run, role="long",
                             max_turns=LONG_TURNS, done=lambda: state["done"], extra=extra)
    current, per_request = None, []
    for i, r in enumerate(replies, 1):
        named = [c["path"] for c in calls if c["request"] == i and c["path"] in paths]
        current = named[-1] if named else current
        per_request.append({"file": current, "tokens": prompt_tokens(r.usage), "usd": r.list_cost,
                            "compacted": compacted(r.usage), "seconds": r.latency_s})
    return {"texts": {p: copy[p] for p in paths}, "finished": state["done"], "note": state["note"],
            "calls": calls, "per_request": per_request, **_usage(replies)}


# ------------------------------------------------------------------------------------------ the codemod

PLATFORMDIRS = ("platformdirs-4.14.9-py3-none-any.whl",
                "https://files.pythonhosted.org/packages/3b/e7/fc53dfd2f9469cce9be9c58385bdcdb5087e790c135c9dadd4cc8401"
                "bb3d/platformdirs-4.14.9-py3-none-any.whl")


def run_codemod(client, fs: dict[str, str], run: str) -> dict:
    """unittest2pytest over every test file, in the container: it rewrites assertion calls and leaves classes alone."""
    import base64

    wheels = dict(WHEELS, **{PLATFORMDIRS[0]: PLATFORMDIRS[1]})
    blobs = {name: base64.b64encode(fetch.get_file(CHAPTER, url, name, license="see the package",
                                                   note="a wheel installed only inside the container").read_bytes())
             .decode() for name, url in wheels.items()}
    got = container(client, fs, {"phase": "codemod", "files": {}, "paths": test_files(fs), "wheels": sorted(blobs)},
                    run, role="codemod", extra={"wheels15.json": json.dumps(blobs, sort_keys=True).encode()})
    return {"texts": {g["path"]: g["text"] for g in got if g["kind"] == "file"},
            "install": next((g for g in got if g["kind"] == "install"), {}),
            "codemod": next((g for g in got if g["kind"] == "codemod"), {})}


# ------------------------------------------------------------------------------------------ the score

def scorer_unittest(text: str) -> list[str]:
    """The scorer's own check, by tokens rather than the gate's syntax tree: any use of unittest, TestCase or
    ServerTestBase in the code, outside strings and comments."""
    found = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.NAME and tok.string in ("unittest", "TestCase", "ServerTestBase"):
                found.append(f"{tok.string} on line {tok.start[0]}")
    except (tokenize.TokenError, IndentationError, SyntaxError):
        found.append("the file does not tokenize")
    return found


def checks_in(text: str) -> int:
    """Checks a test file makes: assert statements, raises and warns blocks, and assert-style or fail-style calls."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return 0
    n = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            n += 1
        elif isinstance(node, ast.Call):
            name = getattr(node.func, "attr", None) or getattr(node.func, "id", "")
            n += name.startswith(("assert", "fail")) or name in ("raises", "warns", "deprecated_call")
    return n


def mutant_runs(client, fs: dict[str, str], changed: dict[str, str], mutants: list[dict], run: str,
                size: int = 8) -> dict[str, list[str]]:
    """The whole suite on every mutant, `size` mutants a container job; a job the container stops is split in two."""
    out = {}

    def batch(ms):
        spec = {"phase": "mutants", "files": changed, "paths": ["test"],
                "mutants": [{k: m[k] for k in ("id", "start", "end", "text")} for m in ms]}
        try:
            got = container(client, fs, spec, run, role="score")
        except RuntimeError:
            got = []
        out.update({g["id"]: g["failed"] for g in got if g["kind"] == "mutant"})
        rest = [m for m in ms if m["id"] not in out]
        if rest and len(ms) > 1:
            half = (len(rest) + 1) // 2
            batch(rest[:half])
            batch(rest[half:])
        elif rest:
            out[rest[0]["id"]] = None             # the container could not finish it
    for i in range(0, len(mutants), size):
        batch(mutants[i:i + size])
    return out


def score_suite(client, fs: dict[str, str], texts: dict[str, str], mutants: list[dict], run: str) -> dict:
    """An arm's final suite, scored apart from every gate: one fresh run of the whole suite, the scorer's own unittest
    check, the checks each file makes, and which mutants each file kills (only through tests that pass on bottle as
    released)."""
    changed = {p: t for p, t in texts.items() if t != fs[p]}
    got = container(client, fs, {"phase": "run", "files": changed, "paths": ["test"]}, run, role="score")[0]
    kills = mutant_runs(client, fs, changed, mutants, run)
    out = {}
    for p in test_files(fs):
        text = texts.get(p, fs[p])
        good = {n for n, v in got["outcomes"].items() if (n == p or n.startswith(p + "::")) and v == "passed"}
        out[p] = {**counts(got["outcomes"], p), "unittest": scorer_unittest(text), "checks": checks_in(text),
                  "kills": sorted(m for m, failed in kills.items() if failed and good & set(failed))}
    return {"files": out, "stopped": got["stopped"], "unfinished": sorted(m for m, f in kills.items() if f is None)}


def free_check(client=None, run: str = "free") -> dict:
    """Before any model call: the original suite in the container (its counts, the lines of bottle.py it runs), the
    mutants drawn on those lines, the original suite's score, and every test file's size in tokens. Saved."""
    if (fetch.chapter_dir(CHAPTER) / "suite_check.json").exists():
        return fetch.load_json(CHAPTER, "suite_check.json")
    fs = files()
    prepare(client, fs)
    cov = container(client, fs, {"phase": "coverage", "files": {}, "paths": ["test"]}, run, role="free")[0]
    ms = bottle_mutants(fs["bottle.py"], set(cov["lines"]))
    original = score_suite(client, fs, {p: fs[p] for p in test_files(fs)}, ms, run)
    tokens = {p: client.count_tokens({"model": config.HAIKU, "messages": [{"role": "user", "content": fs[p]}]})
              for p in test_files(fs)}
    out = {"counts": {p: {k: v for k, v in original["files"][p].items() if k in ("collected", "passed", "failed",
                                                                               "skipped", "errors")}
                      for p in test_files(fs)},
           "covered_lines": len(cov["lines"]), "mutants": ms, "original": original, "tokens": tokens}
    fetch.save_json(CHAPTER, "suite_check.json", out, source=ARCHIVE, license="MIT",
                    note="bottle's own suite run in Anthropic's code execution container: counts, coverage of "
                         "bottle.py, 40 mutants and their kills, and the test files' sizes in tokens; computed here")
    return out
