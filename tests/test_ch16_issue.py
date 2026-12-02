"""Chapter 16's parts: the issue link, the container runner (run here on a small package of our own; no
more-itertools code runs here), the tests lost after a patch, and patch sizes."""

import base64
import gzip
import json
import os
import subprocess
import sys

from agents30.agents import a16_issue as ch

PARENT = {"more_itertools/__init__.py": "from .more import first\n",
          "more_itertools/more.py": "def first(xs, default=None):\n    \"\"\"\n    >>> first([3, 4])\n    3\n    \"\"\"\n"
                                    "    for x in xs:\n        return x\n    return None\n",
          "tests/__init__.py": "",
          "tests/test_more.py": "from more_itertools import first\n\n\ndef test_first():\n    assert first([1, 2]) == 1\n"}
MERGE = {"more_itertools/more.py": PARENT["more_itertools/more.py"].replace("return None", "return default"),
         "tests/test_more.py": PARENT["tests/test_more.py"] + "\n\ndef test_default():\n    assert first([], 7) == 7\n"}


def test_an_issue_is_linked_only_when_the_pull_request_names_it_and_it_is_an_issue():
    issues = {"1308": {"is_pull": False}, "1200": {"is_pull": True}, "1344": {"is_pull": False}}
    assert ch.linked_issue("fix: honour a falsey validator in bucket (#1308)", "", issues) == 1308
    assert ch.linked_issue("Fix numeric_range", "### Issue reference\n\nCloses #1344.", issues) == 1344
    assert ch.linked_issue("Raise for negative n", "in the same spirit as #1200", issues) is None
    assert ch.linked_issue("Issue 1308: bucket", "", issues) == 1308


def test_the_runner_lays_out_trees_runs_pytest_and_packs_outcomes(tmp_path):
    inputs, work = tmp_path / "input", tmp_path / "work"
    (inputs / "f").mkdir(parents=True)
    (inputs / "f" / "runner16.py").write_text(ch.RUNNER16, encoding="utf-8")
    gz = gzip.compress(json.dumps({"parent": PARENT, "merge": MERGE, "deleted": []}).encode(), mtime=0)
    (inputs / "f" / "b.json").write_text(json.dumps({"gz": base64.b64encode(gz).decode()}), encoding="utf-8")
    runs = [ch.full("parent", "parent"), ch.full("parent", "merge"), ch.full("merge", "merge"),
            {"source": "parent", "tests": "parent", "paths": ["tests/test_issue.py"], "tb": True,
             "files": {"tests/test_issue.py": "from more_itertools import first\n\n\ndef test_it():\n"
                                              "    assert first([], 5) == 5\n"}}]
    (inputs / "f" / "job.json").write_text(json.dumps({"bundle": "b.json", "runs": runs}), encoding="utf-8")
    env = dict(os.environ, CH16_INPUT=str(inputs), CH16_WORK=str(work))
    p = subprocess.run([sys.executable, str(inputs / "f" / "runner16.py"), "job.json"], env=env, capture_output=True,
                       text=True, timeout=300)
    got = [json.loads(line) for line in p.stdout.splitlines() if line.startswith("{")]
    assert len(got) == 4, p.stderr[-2000:]
    old, before, after, mine = [json.loads(gzip.decompress(base64.b64decode(g["outcomes"]))) for g in got]
    assert old == {"tests/test_more.py::test_first": "passed",
                   "more_itertools/more.py::more_itertools.more.first": "passed"}
    assert before["tests/test_more.py::test_default"] == "failed" and after["tests/test_more.py::test_default"] == "passed"
    assert mine == {"tests/test_issue.py::test_it": "failed"} and "assert None == 5" in got[3]["report"]


def test_lost_tests_and_patch_size():
    before = ["tests/test_more.py::a", "tests/test_more.py::b", "more_itertools/more.py::more_itertools.more.first"]
    now = {"tests/test_more.py::a": "passed", "tests/test_more.py::b": "failed"}
    assert ch.lost(before, now) == ["tests/test_more.py::b"]                  # a gone docstring example is not lost
    assert ch.lost(["tests/test_more.py::c"], {}) == ["tests/test_more.py::c"]  # a test file that no longer imports
    old = {"more_itertools/more.py": "a\nb\nc\n"}
    assert ch.patch_lines(old, {"more_itertools/more.py": "a\nB\nc\n"}) == 2


def test_the_reproduce_first_agent_is_locked_until_its_test_fails_and_its_gate_accepts(monkeypatch):
    from agents30 import clients
    from agents30.clients import ClaudeClient
    from tests.conftest import FakeSDK, claude_msg

    clients.set_spend_ok(True)
    item = {"key": "t1", "parent": "p", "merge": "m",
            "issue": {"title": "first() ignores its default", "body": "first([], 5) returns None"}}
    monkeypatch.setattr(ch, "snapshot", lambda commit: dict(PARENT))

    def fake_container(client, it, runs, run, role="container"):
        out = []
        for r in runs:
            files = r.get("files") or {}
            fixed = "return default" in files.get("more_itertools/more.py", "")
            res = {}
            if "tests/test_issue.py" in files:
                res["tests/test_issue.py::test_it"] = "passed" if (fixed or r["source"] == "merge") else "failed"
            if "tests" in r["paths"]:
                res["tests/test_more.py::test_first"] = "passed"
            out.append({"outcomes": res, "report": "", "stopped": False})
        return out

    monkeypatch.setattr(ch, "container", fake_container)
    test = "from more_itertools import first\n\n\ndef test_it():\n    assert first([], 5) == 5\n"
    script = [claude_msg(None, tool_uses=[("edit_file", {"path": "more_itertools/more.py", "old": "return None",
                                                         "new": "return default"})], stop="tool_use"),
              claude_msg(None, tool_uses=[("edit_file", {"path": "tests/test_issue.py", "old": "", "new": test})],
                         stop="tool_use"),
              claude_msg(None, tool_uses=[("run_tests", {"tests": "tests/test_issue.py"})], stop="tool_use"),
              claude_msg(None, tool_uses=[("edit_file", {"path": "more_itertools/more.py", "old": "return None",
                                                         "new": "return default"})], stop="tool_use"),
              claude_msg(None, tool_uses=[("finish", {"summary": "first() ignored its default"})], stop="tool_use")]
    sdk = FakeSDK(script)
    out = ch.agent(ClaudeClient("ch16", sdk=sdk), item, "t", True, ["tests/test_more.py::test_first"])
    first_edit, run = out["calls"][0], out["calls"][2]
    assert first_edit["result"].startswith("refused: the package stays locked")
    assert "Reproduced" in run["result"] and out["reproduced"]
    assert out["accepted"] and out["rounds"] == 1 and "return default" in out["source"]["more_itertools/more.py"]
    assert len(sdk.messages.calls) == 5 and out["test"] == test


def test_one_shot_edits_apply_only_when_their_text_is_unique():
    files = {"more_itertools/more.py": "a = 1\nb = 1\n"}
    after, problems = ch.apply_edits(files, [{"path": "more_itertools/more.py", "old": "= 1", "new": "= 2"},
                                             {"path": "more_itertools/more.py", "old": "b = 1", "new": "b = 3"}])
    assert after["more_itertools/more.py"] == "a = 1\nb = 3\n" and problems == ["more_itertools/more.py: the old text "
                                                                                 "appears 2 times"]
