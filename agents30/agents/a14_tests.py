"""Chapter 14: test generation with assurance filters, for generated tests that fail, flake or check nothing.

A model asked for unit tests writes some that do not run, some that pass only sometimes, some that assert nothing and
some that repeat what other tests already check, and a team that keeps everything ships all of them. Meta's
TestGen-LLM keeps a generated test only when it clears filters that "assure measurable improvement over the original
test suite". The design here keeps a candidate only if it runs, passes in five fresh processes, asserts something,
and covers a line of the function or kills a mutant that the tests kept before it miss.

The functions are boltons 26.2.0's (Mahmoud Hashemi and contributors, BSD-3-Clause), and boltons' own tests that call
each function are the human reference. Nothing from boltons runs on this machine: every test runs in Anthropic's code
execution container, through chapter 13's runner.
"""

from __future__ import annotations

import ast
import json
import random
import tarfile
from concurrent.futures import ThreadPoolExecutor

from .. import config, fetch
from .a13_review import _usage, run_command   # chapter 13's runner and its usage tally

CHAPTER = "ch14"
VERSION = "26.2.0"
ARCHIVE = f"https://files.pythonhosted.org/packages/source/b/boltons/boltons-{VERSION}.tar.gz"
N_TARGETS = 25
MIN_STATEMENTS = 15
N_TESTS = 8
MAX_MUTANTS = 24
RUNS = 5


# ------------------------------------------------------------------------------------------ the functions

def files() -> dict[str, str]:
    """boltons' package and its tests, read from the release archive as text. Nothing here imports or runs them."""
    path = fetch.get_file(CHAPTER, ARCHIVE, f"boltons-{VERSION}.tar.gz", license="BSD-3-Clause",
                          note=f"boltons {VERSION} source distribution from PyPI (Sep 7 2026); read as text, run only "
                               "in Anthropic's code execution container")
    root = f"boltons-{VERSION}/"
    out = {}
    with tarfile.open(path) as t:
        for m in t.getmembers():
            name = m.name[len(root):]
            if m.isfile() and name.startswith(("boltons/", "tests/")):
                out[name] = t.extractfile(m).read().decode("utf-8")
    return out


NONDET = {"time", "datetime", "random", "open", "os", "tempfile", "uuid", "glob", "shutil", "socket"}


def statements(fn: ast.FunctionDef) -> int:
    return sum(isinstance(n, ast.stmt) for n in ast.walk(fn)) - 1


def nondeterminism(fn: ast.FunctionDef) -> list[str]:
    """What a function touches that can make its tests pass one run and fail the next: the clock, randomness, files,
    the operating system, sockets, or sets (whose order of strings changes from process to process)."""
    found = set()
    for n in ast.walk(fn):
        if isinstance(n, ast.Name) and n.id in NONDET:
            found.add(n.id)
        if isinstance(n, ast.Attribute) and n.attr in ("now", "utcnow", "today", "time", "random", "urandom"):
            found.add(n.attr)
        if isinstance(n, (ast.Set, ast.SetComp)) or (isinstance(n, ast.Call) and
                                                     getattr(n.func, "id", "") in ("set", "frozenset")):
            found.add("set")
    return sorted(found)


def human_tests(test_text: str, test_path: str, name: str) -> list[str]:
    """The pytest node ids of the tests in one test file that call `name`."""
    def calls(fn):
        return any((isinstance(n, ast.Name) and n.id == name) or (isinstance(n, ast.Attribute) and n.attr == name)
                   for n in ast.walk(fn))
    out = []
    for node in ast.parse(test_text).body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test") and calls(node):
            out.append(f"{test_path}::{node.name}")
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            out += [f"{test_path}::{node.name}::{f.name}" for f in node.body
                    if isinstance(f, ast.FunctionDef) and f.name.startswith("test") and calls(f)]
    return out


def candidates(fs: dict[str, str] | None = None) -> list[dict]:
    """Every public module-level function with MIN_STATEMENTS or more statements, in a boltons module with its own
    test file, that at least one of those tests calls by name."""
    fs = fs or files()
    out = []
    for path in sorted(fs):
        if not path.startswith("boltons/") or not path.endswith(".py") or path.endswith("__init__.py"):
            continue
        module = path[len("boltons/"):-3]
        test_path = f"tests/test_{module}.py"
        if test_path not in fs:
            continue
        for fn in ast.parse(fs[path]).body:
            if not isinstance(fn, ast.FunctionDef) or fn.name.startswith("_") or statements(fn) < MIN_STATEMENTS:
                continue
            human = human_tests(fs[test_path], test_path, fn.name)
            if not human:
                continue
            start = min([fn.lineno] + [d.lineno for d in fn.decorator_list])
            out.append({"id": f"{module}.{fn.name}", "module": module, "name": fn.name, "path": path,
                        "start": start, "end": fn.end_lineno, "body": [fn.body[0].lineno, fn.end_lineno],
                        "statements": statements(fn), "human": human, "nondeterminism": nondeterminism(fn)})
    return out


def build_data() -> list[dict]:
    """25 functions drawn with seed 0 from the candidates, sorted by module and name as a work queue."""
    if (fetch.chapter_dir(CHAPTER) / "targets.json").exists():
        return fetch.load_json(CHAPTER, "targets.json")
    pool = candidates()
    out = sorted(random.Random(config.SEED).sample(pool, N_TARGETS), key=lambda t: t["id"])
    fetch.save_json(CHAPTER, "targets.json", out, source=ARCHIVE, license="BSD-3-Clause",
                    note=f"{N_TARGETS} of the {len(pool)} public boltons functions with {MIN_STATEMENTS} or more "
                         "statements that boltons' own tests call by name, seed 0")
    return out


# ------------------------------------------------------------------------------------------ mutants

SWAP = {ast.Lt: ast.GtE, ast.GtE: ast.Lt, ast.Gt: ast.LtE, ast.LtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq,
        ast.Is: ast.IsNot, ast.IsNot: ast.Is, ast.In: ast.NotIn, ast.NotIn: ast.In}
ARITH = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.FloorDiv, ast.FloorDiv: ast.Mult}


def _changes(node: ast.AST, doc: ast.AST | None):
    """The small changes one node allows, each as (description, function that makes it)."""
    if isinstance(node, ast.Compare):
        for j, op in enumerate(node.ops):
            if type(op) in SWAP:
                yield (f"{type(op).__name__} to {SWAP[type(op)].__name__}",
                       lambda j=j, op=op: node.ops.__setitem__(j, SWAP[type(op)]()))
    elif isinstance(node, ast.BoolOp):
        yield ("and to or" if isinstance(node.op, ast.And) else "or to and",
               lambda: setattr(node, "op", ast.Or() if isinstance(node.op, ast.And) else ast.And()))
    elif isinstance(node, ast.BinOp) and type(node.op) in ARITH:
        yield (f"{type(node.op).__name__} to {ARITH[type(node.op)].__name__}",
               lambda: setattr(node, "op", ARITH[type(node.op)]()))
    elif isinstance(node, ast.Constant) and node is not doc:
        if isinstance(node.value, bool):
            yield f"{node.value} to {not node.value}", lambda: setattr(node, "value", not node.value)
        elif isinstance(node.value, int):
            yield f"{node.value} to {node.value + 1}", lambda: setattr(node, "value", node.value + 1)
    elif isinstance(node, ast.Return) and node.value is not None:
        yield "return None", lambda: setattr(node, "value", None)
    elif isinstance(node, (ast.If, ast.While)):
        yield "condition negated", lambda: setattr(node, "test", ast.UnaryOp(op=ast.Not(), operand=node.test))


def mutate(fn_text: str, k: int) -> tuple[str, int, str] | None:
    """The k-th small change to a function's source: (what changed, its line in the function, the new source), or
    None when there are fewer than k + 1 places to change."""
    tree = ast.parse(fn_text)
    fn = tree.body[0]
    first = fn.body[0]
    doc = first.value if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                          and isinstance(first.value.value, str)) else None
    i = 0
    for node in ast.walk(fn):
        for what, change in _changes(node, doc):
            if i == k:
                change()
                return what, node.lineno, ast.unparse(tree)
            i += 1
    return None


def mutants(target: dict, fs: dict[str, str]) -> list[dict]:
    """Every distinct one-change mutant of the function, at most MAX_MUTANTS drawn with a seed, split in half: the
    filter set the filters may use and the held-out set only the score reads."""
    lines = fs[target["path"]].split("\n")
    fn_text = "\n".join(lines[target["start"] - 1:target["end"]])
    seen, out, k = {ast.unparse(ast.parse(fn_text))}, [], 0
    while (m := mutate(fn_text, k)) is not None:
        what, line, new = m
        if new not in seen:
            compile(new, "<mutant>", "exec")            # compiled to check it, never run here
            seen.add(new)
            out.append({"id": f"{target['id']}-m{k}", "change": what, "line": target["start"] + line - 1,
                        "func": new})
        k += 1
    out = random.Random(f"{config.SEED}-{target['id']}").sample(out, min(MAX_MUTANTS, len(out)))
    half = (len(out) + 1) // 2
    return [dict(m, set="filter" if i < half else "held_out") for i, m in enumerate(out)]


# ------------------------------------------------------------------------------------------ running tests in the container

PLUGIN = '''import json
import os
import signal

import pytest

LOG = os.environ.get("CH14_LOG")


def _write(record):
    if LOG:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\\n")


def pytest_collectreport(report):
    if report.failed:
        _write({"node": report.nodeid, "outcome": "failed", "when": "collect"})


def pytest_runtest_logreport(report):
    if report.when == "call" or report.outcome != "passed":
        _write({"node": report.nodeid, "outcome": report.outcome, "when": report.when})


def _stop(signum, frame):
    raise TimeoutError("the test ran past its time limit")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    if not hasattr(signal, "SIGALRM"):
        yield
        return
    old = signal.signal(signal.SIGALRM, _stop)
    signal.setitimer(signal.ITIMER_REAL, 5.0)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
'''

RUNNER = '''import glob, json, os, shutil, subprocess, sys

PLUGIN = PLUGIN_TEXT
INPUT = os.environ.get("CH14_INPUT", "/files/input")
W = os.environ.get("CH14_WORK", "/tmp/w")


def find(name):
    return glob.glob(os.path.join(INPUT, "**", name), recursive=True)[0]


def write(path, text):
    full = os.path.join(W, path)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w", encoding="utf-8") as f:
        f.write(text)


job = json.load(open(find(sys.argv[1]), encoding="utf-8"))
shutil.rmtree(W, ignore_errors=True)
for path, text in json.load(open(find("boltons_bundle.json"), encoding="utf-8")).items():
    write(path, text)
write("conftest.py", PLUGIN)
write("pytest.ini", "[pytest]\\naddopts = -p no:cacheprovider\\n")
for path, code in job["candidates"].items():
    write(path, code)
MOD = "boltons/" + job["module"] + ".py"
ORIGINAL = open(os.path.join(W, MOD), encoding="utf-8").read()
LO, HI = job["body"]
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")


def pytest(args, cov=None, timeout=120):
    """One fresh pytest process: each test's outcome, and whether the process ran past its time limit."""
    log = os.path.join(W, "outcomes.jsonl")
    if os.path.exists(log):
        os.remove(log)
    cmd = [sys.executable, "-m"]
    if cov:
        cmd += ["coverage", "run", "--data-file", cov, "--include", MOD, "-m"]
    cmd += ["pytest", "-q", "--tb=no", "--continue-on-collection-errors", *args]
    try:
        subprocess.run(cmd, cwd=W, env=dict(ENV, CH14_LOG=log), capture_output=True, text=True, timeout=timeout)
        stopped = False
    except subprocess.TimeoutExpired:
        stopped = True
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
    return out, stopped


def covered(cov):
    """The function's lines the run executed, and every line of the function coverage counts."""
    out = os.path.join(W, "coverage.json")
    if not os.path.exists(cov):
        return [], []
    subprocess.run([sys.executable, "-m", "coverage", "json", "--data-file", cov, "-o", out, "--include", MOD],
                   cwd=W, env=ENV, capture_output=True, text=True, timeout=120)
    if not os.path.exists(out):
        return [], []
    report = json.load(open(out, encoding="utf-8"))["files"]
    f = next((v for k, v in report.items() if k.replace(os.sep, "/") == MOD), {})
    executed = sorted(x for x in f.get("executed_lines", []) if LO <= x <= HI)
    return executed, sorted(x for x in executed + f.get("missing_lines", []) if LO <= x <= HI)


def verdict(outcomes, path, stopped):
    """One candidate file's result in one run: passed, failed, error (it did not collect or set up), skipped,
    or timeout."""
    mine = [v for n, v in outcomes.items() if n == path or n.startswith(path + "::")]
    if stopped and not mine:
        return "timeout"
    if not mine or "error" in mine:
        return "error"
    if "failed" in mine:
        return "failed"
    return "passed" if "passed" in mine else "skipped"


if job["phase"] == "original":
    if job["human"]:
        cov = os.path.join(W, ".cov_human")
        outcomes, stopped = pytest(job["human"], cov=cov)
        lines, every = covered(cov)
        print(json.dumps({"kind": "human", "outcomes": outcomes, "lines": lines, "every": every,
                          "stopped": stopped}), flush=True)
    names = sorted(job["candidates"])
    runs = {c: [] for c in names}
    for c in names:                              # run 1: each candidate alone, under coverage
        cov = os.path.join(W, ".cov_" + os.path.basename(c))
        outcomes, stopped = pytest([c], cov=cov)
        runs[c].append(verdict(outcomes, c, stopped))
        runs[c + "#lines"] = covered(cov)
    for i in range(job["runs"] - 1):             # runs 2 and on: every candidate together, each run a fresh process
        if names:
            outcomes, stopped = pytest(names)
            for c in names:
                runs[c].append(verdict(outcomes, c, stopped))
    for c in names:
        lines, every = runs[c + "#lines"]
        print(json.dumps({"kind": "candidate", "file": c, "runs": runs[c], "lines": lines, "every": every}),
              flush=True)
else:
    lines = ORIGINAL.split("\\n")
    for m in job["mutants"]:
        write(MOD, "\\n".join(lines[:m["start"] - 1] + [m["func"]] + lines[m["end"]:]))
        outcomes, stopped = pytest(job["tests"], timeout=90)
        print(json.dumps({"kind": "mutant", "id": m["id"], "stopped": stopped,
                          "failed": sorted(n for n, v in outcomes.items() if v in ("failed", "error"))}), flush=True)
    write(MOD, ORIGINAL)
'''.replace("PLUGIN_TEXT", repr(PLUGIN))


class Tally:
    """Wraps a client so every reply a job's container calls make is kept, to price the job afterwards."""

    def __init__(self, client):
        self.client, self.replies = client, []

    def create(self, params: dict, **kw):
        r = self.client.create(params, **kw)
        self.replies.append(r)
        return r

    def upload(self, *args, **kw):
        return self.client.upload(*args, **kw)


def bundle(fs: dict[str, str]) -> bytes:
    """boltons and its tests as one JSON file, uploaded once and laid out fresh in every container."""
    return json.dumps(fs, sort_keys=True).encode()


def job(target: dict, phase: str, name: str, **kw) -> dict:
    """A job for the runner: the original phase runs tests on boltons as released, the mutants phase runs `tests`
    once on every mutant."""
    return {"id": name, "phase": phase, "module": target["module"], "body": target["body"], "human": [],
            "candidates": {}, "runs": RUNS, "tests": [], "mutants": [], **kw}


def run_job(client, spec: dict, fs: dict[str, str], run: str) -> list[dict]:
    """One job in a fresh container: the runner, the boltons bundle and the job file go up, and the runner's JSON
    lines come back. A mutant job the container stops for running too long is split in two and run again."""
    name = f"job_{spec['id'].replace('.', '_')}.json"
    command = f"python3 $(find /files/input -name runner14.py | head -1) {name}"
    text, exact, error = run_command(client, command, {"runner14.py": RUNNER.encode(), "boltons_bundle.json": bundle(fs),
                                                       name: json.dumps(spec, sort_keys=True).encode()}, run)
    if not exact:
        raise RuntimeError(f"the model did not run the command as written for {name}")
    got = [json.loads(line) for line in text.splitlines() if line.startswith("{")]
    if spec["phase"] == "original":
        no_human = bool(spec["human"]) and not any(g["kind"] == "human" for g in got)
        if no_human or len([g for g in got if g["kind"] == "candidate"]) < len(spec["candidates"]):
            raise RuntimeError(f"the original phase of {name} did not finish: {error or 'output incomplete'}")
        return got
    rest = [m for m in spec["mutants"] if m["id"] not in {g["id"] for g in got}]
    if not rest:
        return got
    if len(spec["mutants"]) == 1:
        return got + [{"kind": "mutant", "id": rest[0]["id"], "stopped": True, "failed": [],
                       "error": error or "no result"}]
    half = (len(rest) + 1) // 2
    return (got + run_job(client, dict(spec, id=spec["id"] + "a", mutants=rest[:half]), fs, run) +
            run_job(client, dict(spec, id=spec["id"] + "b", mutants=rest[half:]), fs, run))


def _sent(target: dict, ms: list[dict]) -> list[dict]:
    """The mutants as the runner needs them: the function's lines in the module, and the changed function."""
    return [{"id": m["id"], "start": target["start"], "end": target["end"], "func": m["func"]} for m in ms]


def _base(node: str) -> str:
    return node.split("[", 1)[0]


def prepare(client, fs: dict[str, str]) -> None:
    """Upload the runner and the boltons bundle once, before jobs run side by side, so every job sends the same file
    ids and its requests replay from the cache."""
    client.upload("runner14.py", RUNNER.encode())
    client.upload("boltons_bundle.json", bundle(fs))


def human_check(client, target: dict, fs: dict[str, str], run: str) -> dict:
    """One function's human tests in the container: their outcome on boltons as released, the lines of the function
    they cover, and the mutants they kill."""
    ms = mutants(target, fs)
    h = next(g for g in run_job(client, job(target, "original", f"{target['id']}-human", human=target["human"]),
                                fs, run) if g["kind"] == "human")
    bad = {_base(n) for n, v in h["outcomes"].items() if v != "passed"}
    passing = sorted({_base(n) for n, v in h["outcomes"].items() if v == "passed"} - bad)
    kills = run_job(client, job(target, "mutants", f"{target['id']}-human-m", tests=passing,
                                mutants=_sent(target, ms)), fs, run)
    return {"id": target["id"], "passing": passing, "not_passing": sorted(bad), "lines": h["lines"],
            "every": h["every"], "mutants": [{k: m[k] for k in ("id", "change", "line", "set")} for m in ms],
            "killed": {g["id"]: sorted({_base(n) for n in g["failed"]} & set(passing)) for g in kills},
            "stopped": sorted(g["id"] for g in kills if g["stopped"])}


def free_check(client=None, run: str = "free", workers: int = 4) -> list[dict]:
    """Before any test is written: every function's human tests in the container, four functions at a time. Saved."""
    if (fetch.chapter_dir(CHAPTER) / "human_check.json").exists():
        return fetch.load_json(CHAPTER, "human_check.json")
    fs = files()
    prepare(client, fs)
    with ThreadPoolExecutor(workers) as pool:
        out = list(pool.map(lambda t: human_check(client, t, fs, run), build_data()))
    fetch.save_json(CHAPTER, "human_check.json", out, source=ARCHIVE, license="BSD-3-Clause",
                    note="boltons' own tests run in Anthropic's code execution container on each function and its "
                         "mutants; computed here")
    return out


# ------------------------------------------------------------------------------------------ writing tests

WRITE = ("You write pytest unit tests for one function of the boltons library. Each test is one self-contained Python "
         "file: it imports what it needs (the function from its boltons module, the standard library and pytest), "
         "defines one test function, and checks the function's result exactly. Decide what to expect from the "
         "function's code and docstring. Use pytest's tmp_path fixture for any file, and never the network.")
ASK = ("The module boltons/{module}.py:\n\n{source}\n\nWrite {n} tests for `{name}`: typical inputs, edge cases and "
       "error paths. Give each test's intent in a few words.")
TESTS = {"type": "object", "properties": {"tests": {"type": "array", "items": {
    "type": "object", "properties": {"intent": {"type": "string"}, "code": {"type": "string"}},
    "required": ["intent", "code"], "additionalProperties": False}}},
    "required": ["tests"], "additionalProperties": False}


def generate(client, target: dict, fs: dict[str, str], run: str, effort: str = "medium", thinking: dict | None = None):
    """One call writes N_TESTS candidate tests for the function, from its module's source alone."""
    ask = ASK.format(module=target["module"], source=fs[target["path"]], n=N_TESTS, name=target["name"])
    params = {"model": config.HAIKU, "max_tokens": 16000, "system": WRITE,
              "messages": [{"role": "user", "content": ask}],
              "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": TESTS}}}
    if thinking:
        params["thinking"] = thinking
    r = client.create(params, role="writer", run=run)
    tests = ((r.json() or {}).get("tests") or [])[:N_TESTS]
    return r, [{"file": f"gen/test_{target['name']}_{k}.py", "intent": x["intent"], "code": x["code"]}
               for k, x in enumerate(tests, 1)]


def checks(code: str) -> int:
    """How many checks a test makes: assert statements, pytest.raises or pytest.warns blocks, and assert-style
    method calls. A test with none checks nothing."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return 0
    n = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            n += 1
        elif isinstance(node, ast.withitem) and isinstance(node.context_expr, ast.Call):
            f = node.context_expr.func
            n += (getattr(f, "attr", None) or getattr(f, "id", "")) in ("raises", "warns", "deprecated_call")
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", "").startswith("assert"):
            n += 1
    return n


def evaluate(client, target: dict, tests: list[dict], ms: list[dict], fs: dict[str, str], run: str) -> dict:
    """Every candidate in the container: five runs on boltons as released (the first alone and under coverage, the
    rest together, each in a fresh process), then every candidate that passed all five on every mutant."""
    tally = Tally(client)
    code = {t["file"]: t["code"] for t in tests}
    got = run_job(tally, job(target, "original", f"{target['id']}-{run}", candidates=code), fs, run)
    cands = {g["file"]: g for g in got if g["kind"] == "candidate"}
    stable = sorted(f for f, g in cands.items() if all(v == "passed" for v in g["runs"]))
    kills = []
    if stable:
        kills = run_job(tally, job(target, "mutants", f"{target['id']}-{run}-m", tests=stable,
                                   candidates={f: code[f] for f in stable}, mutants=_sent(target, ms)), fs, run)
    return {"candidates": cands, "killed": {g["id"]: g["failed"] for g in kills},
            "stopped": sorted(g["id"] for g in kills if g["stopped"]), **_usage(tally.replies)}


# ------------------------------------------------------------------------------------------ the filters and the score

def assure(tests: list[dict], ev: dict, ms: list[dict]) -> list[dict]:
    """The filters, in the order the tests were written: a candidate must run, pass all five runs, check something,
    and cover a line or kill a filter-set mutant that the candidates kept before it miss."""
    filter_set = {m["id"] for m in ms if m["set"] == "filter"}
    covered, killed, out = set(), set(), []
    for t in tests:
        g = ev["candidates"].get(t["file"], {"runs": ["error"] * RUNS, "lines": []})
        runs, lines = g["runs"], set(g["lines"])
        kills = {m for m, failed in ev["killed"].items() if any(n.split("::")[0] == t["file"] for n in failed)}
        passes = runs.count("passed")
        if passes == len(runs):
            if not checks(t["code"]):
                verdict = "checks nothing"
            elif lines - covered or (kills & filter_set) - killed:
                verdict = "kept"
                covered |= lines
                killed |= kills & filter_set
            else:
                verdict = "adds nothing"
        elif passes:
            verdict = "flaky"
        elif all(v in ("error", "timeout") for v in runs):
            verdict = "does not run"
        else:
            verdict = "fails"
        out.append(dict(t, runs=runs, lines=sorted(lines), kills=sorted(kills), checks=checks(t["code"]),
                        verdict=verdict))
    return out


DESIGNS = ("naive", "checked", "filtered")
SHIPS = {"naive": None, "checked": ("kept", "adds nothing"), "filtered": ("kept",)}
STABLE = ("kept", "adds nothing", "checks nothing")
VERDICTS = ("does not run", "fails", "flaky", "checks nothing", "adds nothing", "kept")


def score(verdicts: list[dict], ms: list[dict], every: list[int], design: str) -> dict:
    """One design's suite on one function: the tests it ships and the bad ones among them, the held-out mutants it
    kills (only tests that passed all five runs can kill one) and the function's lines those tests cover."""
    suite = [v for v in verdicts if SHIPS[design] is None or v["verdict"] in SHIPS[design]]
    sound = [v for v in suite if v["verdict"] in STABLE]
    held = {m["id"] for m in ms if m["set"] == "held_out"}
    return {"tests": len(suite), **{k: sum(v["verdict"] == k for v in suite) for k in VERDICTS},
            "held_out": len(held), "killed": len(held & set().union(*[set(v["kills"]) for v in sound])),
            "lines": len(set().union(*[set(v["lines"]) for v in sound]) & set(every)), "every": len(every)}


def human_score(check: dict) -> dict:
    """boltons' own tests that call the function, scored the same way."""
    held = {m["id"] for m in check["mutants"] if m["set"] == "held_out"}
    return {"tests": len(check["passing"]), "held_out": len(held),
            "killed": len({m for m, by in check["killed"].items() if by} & held),
            "lines": len(set(check["lines"]) & set(check["every"])), "every": len(check["every"])}


DIAGNOSE = '''import glob, json, os, subprocess, sys

INPUT = os.environ.get("CH14_INPUT", "/files/input")
W = os.environ.get("CH14_WORK", "/tmp/w")


def find(name):
    return glob.glob(os.path.join(INPUT, "**", name), recursive=True)[0]


def write(path, text):
    full = os.path.join(W, path)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w", encoding="utf-8") as f:
        f.write(text)


job = json.load(open(find(sys.argv[1]), encoding="utf-8"))
for path, text in json.load(open(find("boltons_bundle.json"), encoding="utf-8")).items():
    write(path, text)
for path, code in sorted(job["candidates"].items()):
    write(path, code)
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=short", "-p", "no:cacheprovider", path], cwd=W,
                       capture_output=True, text=True, timeout=120, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    print(json.dumps({"file": path, "output": p.stdout[-3000:]}), flush=True)
'''


def diagnose(client, target: dict, tests: list[dict], fs: dict[str, str], run: str) -> dict[str, str]:
    """Why tests failed: each one run once more, alone, in a fresh container, with pytest's short tracebacks."""
    name = f"diag_{target['id'].replace('.', '_')}-{run}.json"
    command = f"python3 $(find /files/input -name diag14.py | head -1) {name}"
    spec = {"candidates": {t["file"]: t["code"] for t in tests}}
    text, exact, error = run_command(client, command, {"diag14.py": DIAGNOSE.encode(), "boltons_bundle.json": bundle(fs),
                                                       name: json.dumps(spec, sort_keys=True).encode()}, run,
                                     role="diagnose")
    if not exact:
        raise RuntimeError(f"the model did not run the command as written for {name}")
    got = {g["file"]: g["output"] for g in (json.loads(line) for line in text.splitlines() if line.startswith("{"))}
    if len(got) < len(tests):
        raise RuntimeError(f"the diagnosis of {name} did not finish: {error or 'output incomplete'}")
    return got


def run_function(client, target: dict, fs: dict[str, str], run: str, effort: str = "medium",
                 thinking: dict | None = None) -> dict:
    """Write the tests for one function, run them in the container and apply the filters."""
    ms = mutants(target, fs)
    r, tests = generate(client, target, fs, run, effort, thinking)
    ev = evaluate(client, target, tests, ms, fs, run)
    return {"id": target["id"], "tests": assure(tests, ev, ms), "stopped": ev["stopped"], "writer": _usage([r]),
            "container": {k: ev[k] for k in ("requests", "input_tokens", "output_tokens", "usd", "seconds")}}
