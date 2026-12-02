"""Chapter 13: review with refuters, for AI code review that floods developers with false alarms.

A reviewer that comments on every pull request trains people to ignore it. The design here splits review in two:
finders with different lenses propose defects, and a refuter tries to disprove each one, running the function on
inputs it chooses, before anything is posted. Only findings that survive are shown to the developer.

The pull requests are HumanEvalPack's Python functions (Muennighoff and others, 2023; bigcode/humanevalpack, MIT,
revision 9a41762f): each task has a correct solution and a buggy one with a single planted defect. HumanEval+
(Liu and others, 2023; evalplus/humanevalplus, Apache-2.0, revision d32357cf) supplies far more test inputs, read as
literals, which we use to check that each original solution is correct before a bug against it can count.
"""

from __future__ import annotations

import ast
import difflib
import json
import random

from .. import config, fetch

CHAPTER = "ch13"
PACK = ("https://huggingface.co/datasets/bigcode/humanevalpack/resolve/9a41762f73a8cb23bb5811b73d5aab164efcf378/"
        "python/test-00000-of-00001.parquet")
PLUS = ("https://huggingface.co/datasets/evalplus/humanevalplus/resolve/d32357cf319e50e9c8d8dab5ea876c72b0fd321b/"
        "data/test-00000-of-00001-5973903632b82d40.parquet")
N_EACH = 15


# ------------------------------------------------------------------------------------------ the tasks

def tasks() -> dict[int, dict]:
    """HumanEvalPack's Python tasks, each with HumanEval+'s test inputs and expected results (or None)."""
    import pyarrow.parquet as pq

    d = fetch.chapter_dir(CHAPTER)
    if not (d / "humanevalpack_python.parquet").exists():
        fetch.get_file(CHAPTER, PACK, "humanevalpack_python.parquet", license="MIT",
                       note="bigcode/humanevalpack revision 9a41762f, python test split")
        fetch.get_file(CHAPTER, PLUS, "humanevalplus.parquet", license="Apache-2.0",
                       note="evalplus/humanevalplus revision d32357cf, test split")
    pack = pq.read_table(d / "humanevalpack_python.parquet").to_pylist()
    plus = {int(r["task_id"].split("/")[1]): r for r in pq.read_table(d / "humanevalplus.parquet").to_pylist()}
    out = {}
    for r in pack:
        n = int(r["task_id"].split("/")[1])
        out[n] = {"n": n, "id": r["task_id"], "prompt": r["prompt"], "canonical": r["canonical_solution"],
                  "buggy": r["buggy_solution"], "bug_type": r["bug_type"], "entry": r["entry_point"],
                  "cases": cases(plus[n]["test"])}
    return out


def cases(test: str):
    """HumanEval+'s inputs, expected results and tolerance, read from its test code as literals (never run).
    None when the test has no literal results to compare with."""
    tree = ast.parse(test)
    check = next((f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "check"), None)
    if check is None:
        return None
    found = {}
    for node in ast.walk(check):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("inputs", "results"):
                try:
                    found[node.targets[0].id] = ast.literal_eval(node.value)
                except ValueError:
                    return None
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "assertion" and len(node.args) == 3:
            try:
                found["atol"] = ast.literal_eval(node.args[2])
            except ValueError:
                return None
    if not {"inputs", "results", "atol"} <= set(found) or len(found["inputs"]) != len(found["results"]):
        return None
    return found


HARNESS = '''

def _is_floats(x):
    if isinstance(x, float):
        return True
    return isinstance(x, (list, tuple)) and all(isinstance(i, float) for i in x)


def _close(out, exp, atol):
    """HumanEval+'s rule, ported: an exact match, or floats within rtol 1e-7 and atol (1e-6 when atol is 0)."""
    if out == exp:
        return True
    if atol == 0 and _is_floats(exp):
        atol = 1e-6
    if atol == 0:
        return False
    try:
        a = list(out) if isinstance(out, (list, tuple)) else [out]
        b = list(exp) if isinstance(exp, (list, tuple)) else [exp]
        return len(a) == len(b) and all(abs(x - y) <= atol + 1e-07 * abs(y) for x, y in zip(a, b))
    except TypeError:
        return False


import ast as _ast
import json as _json

_inputs, _results, _atol = _ast.literal_eval(open("cases.txt", encoding="utf-8").read())
_failed, _first = 0, None
for _i, (_inp, _exp) in enumerate(zip(_inputs, _results)):
    try:
        _ok = _close(ENTRY(*_inp), _exp, _atol)
    except Exception:
        _ok = False
    if not _ok:
        _failed += 1
        _first = _i if _first is None else _first
print(_json.dumps({"cases": len(_inputs), "failed": _failed, "first": _first}))
'''


CHECK_SCRIPT = """import ast, glob, json, os, subprocess, sys, tempfile

HARNESS = HARNESS_TEXT
bundle = glob.glob("/files/input/*/" + sys.argv[1])[0]
for r in ast.literal_eval(open(bundle, encoding="utf-8").read()):
    out = {"n": r["n"]}
    for kind in ("canonical", "buggy"):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "cases.txt"), "w", encoding="utf-8") as f:
                f.write(repr((r["inputs"], r["results"], r["atol"])))
            with open(os.path.join(d, "main.py"), "w", encoding="utf-8") as f:
                f.write(r["prompt"] + r[kind] + HARNESS.replace("ENTRY", r["entry"]))
            try:
                p = subprocess.run([sys.executable, "main.py"], cwd=d, capture_output=True, text=True, timeout=60)
                out[kind] = (json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0
                             else {"error": p.stderr.strip()[-150:]})
            except subprocess.TimeoutExpired:
                out[kind] = {"error": "timeout"}
            except (ValueError, IndexError):
                out[kind] = {"error": "no result"}
    print(json.dumps(out), flush=True)
""".replace("HARNESS_TEXT", repr(HARNESS))
CODE_TOOL = {"type": "code_execution_20260120", "name": "code_execution"}
RUN = "Run this shell command once, exactly as written, and then reply DONE:\n"


def run_command(client, command: str, files: dict[str, bytes], run: str,
                role: str = "container") -> tuple[str, bool, str]:
    """Run one shell command in a fresh code execution container holding `files`. Returns the command's output, read
    from the tool's own result, whether the model ran exactly this command, and the container's error code if the
    command did not finish (for example execution_time_exceeded)."""
    blocks = [{"type": "text", "text": RUN + command}]
    blocks += [{"type": "container_upload", "file_id": client.upload(name, data)} for name, data in files.items()]
    r = client.create({"model": config.HAIKU, "max_tokens": 2000, "output_config": {"effort": "low"},
                       "tools": [CODE_TOOL], "messages": [{"role": "user", "content": blocks}]}, role=role, run=run)
    ran = [b.get("input", {}).get("command") for b in r.content if b.get("type") == "server_tool_use"]
    results = [b.get("content") or {} for b in r.content if b.get("type") == "bash_code_execution_tool_result"]
    out = "".join(str(c.get("stdout") or "") for c in results)
    errors = [str(c.get("error_code")) for c in results if str(c.get("type", "")).endswith("_error")]
    return out, ran == [command], (errors[0] if errors else "")


def container_check(client, rows: list[dict], run: str, size: int = 40) -> list[dict]:
    """HumanEval+'s check of every testable task, run in the container in batches of `size` tasks."""
    out = []
    for i in range(0, len(rows), size):
        out += _batch(client, rows[i:i + size], f"he_plus_{i // size + 1}", run)
    return out


def _batch(client, rows: list[dict], name: str, run: str) -> list[dict]:
    """One batch in one container. Tasks a batch did not finish (the container stops a command that runs too long)
    are split in two and run again, down to single tasks, which are then recorded as not finished."""
    command = f"python3 $(find /files/input -name check13.py | head -1) {name}.txt"
    text, exact, error = run_command(client, command, {"check13.py": CHECK_SCRIPT.encode(),
                                                       f"{name}.txt": repr(rows).encode()}, run)
    if not exact:
        raise RuntimeError(f"the model did not run the command as written for {name}")
    got = [json.loads(line) for line in text.splitlines() if line.startswith("{")]
    rest = [r for r in rows if r["n"] not in {g["n"] for g in got}]
    if not rest:
        return got
    if len(rows) == 1:
        miss = {"error": f"container: {error or 'no result'}"}
        return [{"n": rows[0]["n"], "canonical": miss, "buggy": miss}]
    half = (len(rest) + 1) // 2
    return got + _batch(client, rest[:half], name + "a", run) + _batch(client, rest[half:], name + "b", run)


# ------------------------------------------------------------------------------------------ a pull request and its bug

def pr_text(task: dict, body: str) -> str:
    """The function as a pull request shows it: its docstring and its code."""
    return (task["prompt"] + body).rstrip("\n") + "\n"


def numbered(text: str) -> str:
    return "\n".join(f"{i:>3}  {line}" for i, line in enumerate(text.split("\n"), 1)).rstrip()


def bug_lines(task: dict) -> list[int]:
    """The lines of the buggy pull request where the fix belongs: lines the bug changed or added, or the two lines
    around a deletion."""
    offset = task["prompt"].count("\n")
    a, b = task["canonical"].split("\n"), task["buggy"].split("\n")
    lines = set()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        if j2 > j1:
            lines |= {offset + j + 1 for j in range(j1, j2)}
        else:
            lines |= {offset + j1, offset + j1 + 1}
    last = pr_text(task, task["buggy"]).count("\n")
    return sorted(x for x in lines if 1 <= x <= last)


def free_check(client=None, run: str = "free", force: bool = False) -> list[dict]:
    """Every task's original and buggy solution on HumanEval+'s inputs, run in Anthropic's code execution container,
    never on this machine: the originals that pass are known correct, and a bug against them counts only if the buggy
    version fails. Saved, since it runs over 300 programs."""
    d = fetch.chapter_dir(CHAPTER)
    if (d / "plus_check.json").exists() and not force:
        return fetch.load_json(CHAPTER, "plus_check.json")
    ts = tasks()
    rows = [{"n": n, "entry": t["entry"], "prompt": t["prompt"], "canonical": t["canonical"], "buggy": t["buggy"],
             "inputs": t["cases"]["inputs"], "results": t["cases"]["results"], "atol": t["cases"]["atol"]}
            for n, t in sorted(ts.items()) if t["cases"] is not None]
    got = {r["n"]: r for r in container_check(client, rows, run)}
    out = [{"n": n, "testable": n in got, **({"canonical": got[n]["canonical"], "buggy": got[n]["buggy"]}
                                              if n in got else {})} for n in sorted(ts)]
    fetch.save_json(CHAPTER, "plus_check.json", out, source=PLUS, license="Apache-2.0",
                    note="each HumanEvalPack solution run on HumanEval+'s inputs in Anthropic's code execution "
                         "container (never on this machine); computed here")
    return out


def eligible(rows: list[dict]) -> list[int]:
    """Tasks whose original solution passes every HumanEval+ input cleanly and whose buggy solution fails at least
    one, hangs past the time limit or crashes."""
    def misbehaves(x):
        return "error" in x or (x.get("failed") or 0) > 0
    return [r["n"] for r in rows if r["testable"] and r["canonical"].get("failed") == 0
            and "error" not in r["canonical"] and misbehaves(r["buggy"])]


def build_data(client=None) -> list[dict]:
    """15 buggy and 15 clean pull requests from the eligible tasks, drawn with seed 0; a clean one is the task's
    correct original solution. Sorted by task number, as a review queue."""
    if (fetch.chapter_dir(CHAPTER) / "prs.json").exists():
        return fetch.load_json(CHAPTER, "prs.json")
    ts, pool = tasks(), eligible(free_check(client))
    pick = random.Random(config.SEED).sample(pool, 2 * N_EACH)
    out = []
    for i, n in enumerate(pick):
        t, kind = ts[n], ("buggy" if i < N_EACH else "clean")
        body = t["buggy"] if kind == "buggy" else t["canonical"]
        out.append({"id": t["id"], "n": n, "kind": kind, "entry": t["entry"], "prompt": t["prompt"], "body": body,
                    "code": pr_text(t, body), "bug_type": t["bug_type"] if kind == "buggy" else None,
                    "bug_lines": bug_lines(t) if kind == "buggy" else []})
    out.sort(key=lambda x: x["n"])
    fetch.save_json(CHAPTER, "prs.json", out, source=PACK, license="MIT",
                    note="15 buggy and 15 clean HumanEvalPack Python functions, seed 0, from tasks whose original "
                         "solution passes HumanEval+'s inputs and whose buggy solution fails them")
    return out


# ------------------------------------------------------------------------------------------ the reviewers

REVIEW = ("You review a pull request that adds one Python function. Its docstring is the specification. Report each "
          "defect that makes the function behave differently from its docstring: the line number where the fix "
          "belongs, the problem, and an input that shows it. Report nothing for code that is correct, and do not "
          "comment on style, naming, speed, comments or input checks the docstring does not ask for.")
FINDINGS = {"type": "object", "properties": {"findings": {"type": "array", "items": {
    "type": "object", "properties": {"line": {"type": "integer"}, "problem": {"type": "string"},
                                     "example": {"type": "string"}},
    "required": ["line", "problem", "example"], "additionalProperties": False}}},
    "required": ["findings"], "additionalProperties": False}
LENSES = {"logic": "Look only for logic errors: wrong operators, off-by-one indexes and ranges, wrong variables, "
                   "wrong return values.",
          "edges": "Look only at edge cases: empty inputs, zero, negative numbers, a single element, duplicates, the "
                   "ends of every range.",
          "contract": "Check the function against its docstring: every example it gives and every rule it states."}
MAX_TOKENS = 8000


def _usage(replies) -> dict:
    u = [r.usage for r in replies]
    return {"requests": len(replies),
            "input_tokens": sum(x.get("input_tokens", 0) + x.get("cache_read_input_tokens", 0) +
                                x.get("cache_creation_input_tokens", 0) for x in u),
            "output_tokens": sum(x.get("output_tokens", 0) for x in u), "usd": sum(r.list_cost for r in replies),
            "seconds": round(sum(r.latency_s for r in replies), 2)}


def find(client, pr: dict, run: str, lens: str | None = None):
    """One reviewer's findings on a pull request: the plain reviewer, or one finder with a lens."""
    system = REVIEW + (" " + LENSES[lens] if lens else "")
    r = client.create({"model": config.HAIKU, "max_tokens": MAX_TOKENS, "system": system,
                       "messages": [{"role": "user", "content": numbered(pr["code"])}],
                       "output_config": {"effort": "medium", "format": {"type": "json_schema", "schema": FINDINGS}}},
                      role=f"finder_{lens}" if lens else "reviewer", run=run)
    return r, [dict(f, lens=lens or "one") for f in (r.json() or {}).get("findings", [])]


REFUTE = ("A reviewer claims that the function below has a defect. Try to prove the claim wrong before it reaches the "
          "developer. Run the function in the code execution container on the inputs that matter: the reviewer's "
          "example, the docstring's examples, and any others you need. Judge only by the docstring. Then call "
          "verdict: upheld if you ran an input where the function breaks its docstring, refuted otherwise.")
VERDICT = {"name": "verdict", "description": "Your final judgement of the reviewer's claim.",
           "input_schema": {"type": "object", "properties": {
               "upheld": {"type": "boolean"}, "reason": {"type": "string"},
               "input": {"type": "string", "description": "the input that shows the defect, when upheld"}},
               "required": ["upheld", "reason", "input"], "additionalProperties": False}}
MAX_TURNS = 4


def _step(b: dict) -> dict:
    """One step of the refuter's work in the container: the command it ran, or what came back."""
    if b.get("type") == "server_tool_use":
        given = b.get("input") or {}
        return {"ran": str(given.get("command") if b.get("name") == "bash_code_execution" else
                           json.dumps(given))[:3000]}
    got = b.get("content") or {}
    return {"output": str(got.get("stdout") or got.get("error_code") or "")[:1500]}


def refute(client, pr: dict, claim: dict, run: str) -> dict:
    """The refuter: runs the function in the code execution container and rules on one claim."""
    msgs = [{"role": "user", "content": f"{numbered(pr['code'])}\n\nThe claim, at line {claim['line']}: "
                                        f"{claim['problem']}\nThe reviewer's example: {claim['example']}"}]
    replies, container, verdict, runs, trace = [], "", None, 0, []
    for turn in range(MAX_TURNS):
        params = {"model": config.HAIKU, "max_tokens": MAX_TOKENS, "system": REFUTE, "messages": list(msgs),
                  "tools": [CODE_TOOL, VERDICT], "output_config": {"effort": "medium"}}
        if container:
            params["container"] = container
        r = client.create(params, role="refuter", run=run)
        replies.append(r)
        container = r.container or container
        runs += sum(b.get("type") == "server_tool_use" for b in r.content)
        trace += [_step(b) for b in r.content if b.get("type") == "server_tool_use" or
                  str(b.get("type", "")).endswith("code_execution_tool_result")]
        verdict = next((c["arguments"] for c in r.tool_calls if c["name"] == "verdict"), None)
        if verdict is not None:
            break
        msgs.append({"role": "assistant", "content": r.content})
        if r.stop_reason != "pause_turn":            # it stopped without a verdict: ask once more
            msgs.append({"role": "user", "content": "Call verdict now."})
    return {"upheld": bool(verdict and verdict.get("upheld")), "verdict": verdict, "code_runs": runs,
            "trace": trace, **_usage(replies)}


def merge(findings: list[dict]) -> list[dict]:
    """The finders' findings, one per line: the first finding on a line, with every lens that reported it."""
    by = {}
    for f in findings:
        if f["line"] in by:
            by[f["line"]]["lenses"].append(f["lens"])
        else:
            by[f["line"]] = dict(f, lenses=[f["lens"]])
    return list(by.values())


def review(client, pr: dict, run: str) -> dict:
    """Both designs on one pull request. The one reviewer posts what it finds; the finders' findings are merged by
    line and posted only when the refuter upholds them. Posting every merged finding, with no refuter, is kept as the
    arm that shows what the refuter adds."""
    r1, one = find(client, pr, run)
    finder_replies, found = [], []
    for lens in LENSES:
        r, f = find(client, pr, run, lens)
        finder_replies.append(r)
        found += f
    candidates = merge(found)
    checks = [dict(c, **refute(client, pr, c, run)) for c in candidates]
    usage_ref = {k: sum(x[k] for x in checks) for k in ("requests", "input_tokens", "output_tokens", "usd", "seconds")}
    finders = _usage(finder_replies)
    return {"one": {"posted": [f["line"] for f in one], "findings": one, **_usage([r1])},
            "finders_only": {"posted": [c["line"] for c in candidates], "findings": candidates, **finders},
            "refuted": {"posted": [c["line"] for c in checks if c["upheld"]], "checks": checks,
                        **{k: finders[k] + usage_ref[k] for k in usage_ref}}}


# ------------------------------------------------------------------------------------------ scoring

DESIGNS = ("one", "finders_only", "refuted")


def score(pr: dict, posted: list[int]) -> dict:
    """Independent of every reviewer: a buggy pull request's bug is found when a posted comment sits on a line the
    fix touches; every comment on a clean pull request is a false alarm."""
    lines = set(pr["bug_lines"])
    on_bug = [x for x in posted if x in lines]
    return {"found": bool(on_bug) if pr["kind"] == "buggy" else None, "comments": len(posted),
            "on_bug": len(on_bug), "off_bug": len(posted) - len(on_bug)}
