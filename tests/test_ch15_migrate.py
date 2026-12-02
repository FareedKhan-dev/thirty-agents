"""Chapter 15's parts: mutants of a module with methods, the gate's and the scorer's unittest checks, the shared tools,
the harness's state machine (gates, commits, a crash and the resume) with a scripted model and the container
replaced, and the container runner itself, run here on a small package of our own (no bottle code runs here)."""

import json
import os
import subprocess
import sys

from agents30 import clients
from agents30.agents import a15_migrate as ch
from agents30.clients import ClaudeClient
from tests.conftest import FakeSDK, claude_msg

MOD = '''import os


class Box:
    def __init__(self, items):
        self.items = list(items)

    def total(self, limit=10):
        """Sum the items up to a limit."""
        s = 0
        for x in self.items:
            if x > limit:
                continue
            s += x
        return s


def double(n):
    return n * 2
'''

OLD = ("import unittest\nfrom tools import ServerTestBase\n\n\nclass T(unittest.TestCase):\n    def test_a(self):\n"
       "        self.assertEqual(1, 1)\n\n\nclass U(ServerTestBase):\n    def test_b(self):\n"
       "        self.assertStatus(200, '/')\n")
NEW = ("import pytest\n\n\ndef test_a():\n    assert 1 == 1\n\n\ndef test_c():\n    with pytest.raises(ValueError):\n"
       "        int('x')\n")


def test_mutants_of_methods_are_reindented_and_spliced():
    ms = ch.bottle_mutants(MOD, set(range(1, 30)), n=40)
    assert len(ms) == 4 and len({m["text"] for m in ms}) == 4        # two each from total and double; __init__ has none
    lines = MOD.split("\n")
    for m in ms:
        mutated = "\n".join(lines[:m["start"] - 1] + [m["text"]] + lines[m["end"]:])
        compile(mutated, "<mutant>", "exec")                     # compiled to check it, never run
        if m["function"] in ("total", "__init__"):
            assert m["text"].startswith("    def ")
    per = {}
    for m in ms:
        per[m["function"]] = per.get(m["function"], 0) + 1
    assert max(per.values()) <= 2
    assert ch.bottle_mutants(MOD, {19, 20}, n=40) and all(m["line"] in (19, 20) for m in ch.bottle_mutants(MOD, {19, 20}))


def test_the_gate_and_the_scorer_check_unittest_their_own_ways():
    assert len(ch.unittest_left(OLD)) == 3 and ch.unittest_left(NEW) == []
    assert ch.scorer_unittest(OLD) and ch.scorer_unittest(NEW) == []
    assert ch.scorer_unittest("x = 'unittest'  # TestCase\n") == []        # strings and comments do not count
    assert ch.checks_in(OLD) == 2 and ch.checks_in(NEW) == 2 and ch.unittest_calls(OLD) == 2


def test_the_shared_tools_read_write_and_refuse():
    fs = {"bottle.py": "x = 1\n", "test/test_a.py": OLD}
    copy = dict(fs)
    tools = ch.workspace_tools(None, fs, copy, {"test/test_a.py"}, "t", lambda note: f"noted {note}")
    text, _ = tools.run("read_file", {"path": "test/test_a.py", "start": 2, "end": 3})
    assert "    2  from tools import ServerTestBase" in text and "[lines 2 to 3 of" in text
    assert tools.run("write_file", {"path": "bottle.py", "content": "y = 2"})[0].startswith("refused")
    assert tools.run("write_file", {"path": "test/test_a.py", "content": "def broken(:"})[0].startswith("refused")
    assert tools.run("write_file", {"path": "test/test_a.py", "content": NEW})[0].startswith("saved")
    assert copy["test/test_a.py"] == NEW and fs["test/test_a.py"] == OLD
    assert tools.run("finish", {"note": "x"})[0] == "noted x"


def test_the_harness_gates_commits_crashes_and_resumes(tmp_path, monkeypatch):
    clients.set_spend_ok(True)
    fs = {"bottle.py": "x = 1\n", "test/tools.py": "", "test/test_a.py": OLD, "test/test_b.py": OLD}
    original = {"collected": 2, "passed": 2, "failed": 0, "skipped": 0, "errors": 0}

    def fake_run_file(client, fs_, path, text, run):          # the container, replaced: every test passes
        return {"counts": dict(original), "stopped": False, "report": ""}

    monkeypatch.setattr(ch, "run_file", fake_run_file)
    script = [claude_msg(None, tool_uses=[("write_guide", {"text": "Plain asserts, fixtures for setUp."})],
                         stop="tool_use"),
              claude_msg(None, tool_uses=[("write_file", {"path": "test/test_a.py", "content": NEW})], stop="tool_use"),
              claude_msg(None, tool_uses=[("finish", {"note": "a is done"})], stop="tool_use"),
              claude_msg(None, tool_uses=[("finish", {"note": "too early"})], stop="tool_use"),
              claude_msg(None, tool_uses=[("write_file", {"path": "test/test_b.py", "content": NEW})], stop="tool_use"),
              claude_msg(None, tool_uses=[("finish", {"note": "b is done"})], stop="tool_use")]
    sdk = FakeSDK(script)
    client = ClaudeClient("ch15", sdk=sdk)
    folder = tmp_path / "harness"
    both = {"test/test_a.py": original, "test/test_b.py": original}
    try:
        ch.run_harness(client, fs, folder, both, "t", crash_after=1)
        raise AssertionError("the forced crash did not happen")
    except ch.Crash:
        pass
    backlog = json.loads((folder / "backlog.json").read_text(encoding="utf-8"))
    assert [i["status"] for i in backlog] == ["done", "todo"]
    backlog = ch.run_harness(client, fs, folder, both, "t")                 # the restart resumes at test_b
    assert [i["status"] for i in backlog] == ["done", "done"] and backlog[1]["result"]["rounds"] == 2
    commits = [json.loads(line) for line in (folder / "commits.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [c["path"] for c in commits] == ["test/test_a.py", "test/test_b.py"]
    progress = (folder / "progress.md").read_text(encoding="utf-8")
    assert "## Guide" in progress and "- test/test_a.py: a is done" in progress and "- test/test_b.py: b is done" in progress
    assert (folder / "test" / "test_b.py").read_text(encoding="utf-8") == NEW
    sent = sdk.messages.calls
    assert len(sent) == 6                                                    # nothing redone after the restart
    rejected = sent[4]["messages"][-1]["content"][0]["content"]
    assert rejected.startswith("The harness checked the file and it is not done yet: import unittest")
    assert "Plain asserts, fixtures for setUp." in sent[1]["messages"][0]["content"]
    assert "a is done" in sent[3]["messages"][0]["content"]                 # the notes reach the next session


def test_the_runner_on_a_package_of_our_own(tmp_path):
    inputs, work = tmp_path / "input", tmp_path / "work"
    (inputs / "f1").mkdir(parents=True)
    (inputs / "f1" / "runner15.py").write_text(ch.RUNNER15, encoding="utf-8")
    test = ("import unittest\n\nimport bottle\n\n\nclass T(unittest.TestCase):\n    def test_total(self):\n"
            "        self.assertEqual(bottle.Box([1, 2, 30]).total(), 3)\n\n    def test_double(self):\n"
            "        self.assertEqual(bottle.double(4), 8)\n")
    fs = {"bottle.py": MOD, "test/__init__.py": "", "test/test_box.py": test}
    (inputs / "f1" / "bottle_bundle.json").write_bytes(ch.bundle(fs))
    env = {**os.environ, "CH15_INPUT": str(inputs), "CH15_WORK": str(work)}

    def run(spec):
        (inputs / "f1" / "job.json").write_text(json.dumps(spec), encoding="utf-8")
        p = subprocess.run([sys.executable, str(inputs / "f1" / "runner15.py"), "job.json"], capture_output=True,
                           text=True, timeout=600, env=env)
        assert p.returncode == 0, p.stderr[-2000:]
        return [json.loads(line) for line in p.stdout.splitlines() if line.startswith("{")]

    (got,) = run({"phase": "run", "files": {}, "paths": ["test"]})
    assert ch.counts(got["outcomes"], "test/test_box.py") == {"collected": 2, "passed": 2, "failed": 0,
                                                              "skipped": 0, "errors": 0}
    (cov,) = run({"phase": "coverage", "files": {}, "paths": ["test"]})
    assert {10, 11, 12, 15, 19} <= set(cov["lines"])
    ms = ch.bottle_mutants(MOD, set(cov["lines"]), n=40)
    kills = run({"phase": "mutants", "files": {}, "paths": ["test"],
                 "mutants": [{k: m[k] for k in ("id", "start", "end", "text")} for m in ms]})
    assert [k["id"] for k in kills] == [m["id"] for m in ms]
    assert any(k["failed"] for k in kills) and (work / "bottle.py").read_text(encoding="utf-8") == MOD
    new = "import bottle\n\n\ndef test_total():\n    assert bottle.Box([1, 2, 30]).total() == 3\n"
    (one,) = run({"phase": "run", "files": {"test/test_box.py": new}, "paths": ["test/test_box.py"]})
    assert ch.counts(one["outcomes"], "test/test_box.py")["collected"] == 1


def test_a_call_cut_off_at_the_output_limit_is_answered_and_not_run():
    clients.set_spend_ok(True)
    copy, state = {"test/test_a.py": OLD}, {"done": False}

    def finish_fn(note):
        state["done"] = True
        return "accepted"

    script = [claude_msg("writing", tool_uses=[("write_file", {"path": "test/test_a.py"})], stop="max_tokens"),
              claude_msg(None, tool_uses=[("finish", {"note": "done"})], stop="tool_use")]
    sdk = FakeSDK(script)
    client = ClaudeClient("ch15", sdk=sdk)
    tools = ch.workspace_tools(client, {"bottle.py": "", "test/test_a.py": OLD}, copy, {"test/test_a.py"}, "t",
                               finish_fn)
    replies, calls = ch.session(client, user="go", tools=tools, run="t", role="long", max_turns=5,
                                done=lambda: state["done"])
    assert len(replies) == 2 and state["done"] and copy["test/test_a.py"] == OLD   # the cut call never ran
    answer = sdk.messages.calls[1]["messages"][-1]["content"][0]
    assert answer["type"] == "tool_result" and answer["is_error"] and answer["tool_use_id"] == "toolu_0"
    assert "output limit" in answer["content"] and calls[0]["result"] == "cut off"
