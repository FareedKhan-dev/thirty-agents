"""Chapter 13's parts: reading HumanEval+'s cases as literals, the bug's lines, merging and scoring, the container
command reader, the client's cached upload, and the refuter against a scripted model."""

import json
from types import SimpleNamespace

from agents30 import clients
from agents30.agents import a13_review as ch
from agents30.clients import ClaudeClient
from tests.conftest import FakeSDK, claude_msg

TEST = '''
import numpy as np

def check(candidate):
    inputs = [[3.5], [1.25]]
    results = [0.5, 0.25]
    for i, (inp, exp) in enumerate(zip(inputs, results)):
        assertion(candidate(*inp), exp, 1e-06)
'''


def test_cases_are_read_as_literals_and_never_run():
    c = ch.cases(TEST)
    assert c == {"inputs": [[3.5], [1.25]], "results": [0.5, 0.25], "atol": 1e-06}
    assert ch.cases(TEST.replace("results = [0.5, 0.25]", "results = [f(x) for x in inputs]")) is None
    assert ch.cases("def other():\n    pass\n") is None


def test_bug_lines_follow_the_diff():
    task = {"prompt": 'def f(xs):\n    """Sum of xs."""\n', "canonical": "    total = 0\n    for x in xs:\n"
            "        total += x\n    return total\n", "buggy": "    total = 0\n    for x in xs:\n        total -= x\n"
            "    return total\n"}
    assert ch.bug_lines(task) == [5]                           # prompt lines 1 and 2, the bug on line 5
    dropped = dict(task, buggy="    total = 0\n    for x in xs:\n    return total\n")
    assert ch.bug_lines(dropped) == [4, 5]                     # a deleted line: the lines on either side of the gap
    assert ch.numbered("a\nb").splitlines() == ["  1  a", "  2  b"]


def test_merge_by_line_and_score_independently():
    found = [{"line": 5, "problem": "p", "example": "e", "lens": "logic"},
             {"line": 5, "problem": "q", "example": "e", "lens": "contract"},
             {"line": 2, "problem": "r", "example": "e", "lens": "edges"}]
    merged = ch.merge(found)
    assert [m["line"] for m in merged] == [5, 2] and merged[0]["lenses"] == ["logic", "contract"]
    buggy = {"kind": "buggy", "bug_lines": [5]}
    assert ch.score(buggy, [5, 2]) == {"found": True, "comments": 2, "on_bug": 1, "off_bug": 1}
    assert ch.score({"kind": "clean", "bug_lines": []}, [3]) == {"found": None, "comments": 1, "on_bug": 0, "off_bug": 1}


def _server_reply(command, stdout, *, tool_uses=(), stop="end_turn"):
    msg = claude_msg("DONE", tool_uses=tool_uses, stop=stop, thinking=False)
    msg["content"] = [{"type": "server_tool_use", "id": "srvtoolu_1", "name": "bash_code_execution",
                       "input": {"command": command}},
                      {"type": "bash_code_execution_tool_result", "tool_use_id": "srvtoolu_1",
                       "content": {"type": "bash_code_execution_result", "stdout": stdout, "stderr": "",
                                   "return_code": 0, "content": []}}] + msg["content"]
    msg["container"] = {"id": "container_1"}
    return msg


def test_run_command_reads_the_tool_result_and_uploads_once():
    clients.set_spend_ok(True)
    sdk = FakeSDK([_server_reply("echo hi", "hi\n"), _server_reply("echo other", "x\n")])
    uploads = []
    sdk.files = SimpleNamespace(upload=lambda file: uploads.append(file[0]) or SimpleNamespace(id=f"file_{len(uploads)}"))
    client = ClaudeClient("ch13", sdk=sdk)
    out, exact, error = ch.run_command(client, "echo hi", {"a.txt": b"abc"}, "t")
    assert out == "hi\n" and exact
    sent = sdk.messages.calls[0]["messages"][0]["content"]
    assert sent[1] == {"type": "container_upload", "file_id": "file_1"}
    assert client.upload("a.txt", b"abc") == "file_1" and uploads == ["a.txt"]      # cached: uploaded once
    out, exact, error = ch.run_command(client, "echo hi again", {}, "t")
    assert not exact                                                                  # the model ran something else


def test_the_refuter_rules_after_running_code():
    clients.set_spend_ok(True)
    pr = {"code": 'def f(x):\n    """Return x."""\n    return x + 1\n'}
    claim = {"line": 3, "problem": "adds one", "example": "f(1)"}
    upheld = _server_reply("python3 -c 'print(1)'", "2\n",
                           tool_uses=[("verdict", {"upheld": True, "reason": "f(1) is 2", "input": "f(1)"})],
                           stop="tool_use")
    sdk = FakeSDK([upheld])
    out = ch.refute(ClaudeClient("ch13", sdk=sdk), pr, claim, "t")
    assert out["upheld"] and out["code_runs"] == 1 and out["requests"] == 1
    late = claude_msg(None, tool_uses=[("verdict", {"upheld": False, "reason": "fine", "input": ""})], stop="tool_use")
    sdk2 = FakeSDK([claude_msg("I think it is fine.", stop="end_turn"), late])
    other = dict(claim, problem="should return x unchanged")      # a new request, so the cache cannot answer it
    out2 = ch.refute(ClaudeClient("ch13", sdk=sdk2), pr, other, "t2")
    assert not out2["upheld"] and out2["requests"] == 2
    assert sdk2.messages.calls[1]["messages"][-1] == {"role": "user", "content": "Call verdict now."}
    assert json.dumps(ch.VERDICT["input_schema"]["required"]) == '["upheld", "reason", "input"]'


def test_a_batch_past_the_time_limit_is_split_and_run_again():
    clients.set_spend_ok(True)
    timed_out = claude_msg("DONE", thinking=False)
    timed_out["content"] = [{"type": "server_tool_use", "id": "srvtoolu_1", "name": "bash_code_execution",
                             "input": {"command": "python3 $(find /files/input -name check13.py | head -1) he_plus_1.txt"}},
                            {"type": "bash_code_execution_tool_result", "tool_use_id": "srvtoolu_1",
                             "content": {"type": "bash_code_execution_tool_result_error",
                                         "error_code": "execution_time_exceeded"}}] + timed_out["content"]
    one = _server_reply("python3 $(find /files/input -name check13.py | head -1) he_plus_1a.txt",
                        json.dumps({"n": 1, "canonical": {"failed": 0}, "buggy": {"failed": 3}}) + "\n")
    two = _server_reply("python3 $(find /files/input -name check13.py | head -1) he_plus_1b.txt",
                        json.dumps({"n": 2, "canonical": {"failed": 0}, "buggy": {"failed": 1}}) + "\n")
    sdk = FakeSDK([timed_out, one, two])
    sdk.files = SimpleNamespace(upload=lambda file: SimpleNamespace(id="file_" + file[0]))
    rows = [{"n": 1}, {"n": 2}]
    got = ch.container_check(ClaudeClient("ch13", sdk=sdk), rows, "t")
    assert [g["n"] for g in got] == [1, 2] and len(sdk.messages.calls) == 3
    assert ch.eligible([{"n": 1, "testable": True, "canonical": {"failed": 0}, "buggy": {"error": "timeout"}},
                        {"n": 2, "testable": True, "canonical": {"error": "timeout"}, "buggy": {"failed": 2}}]) == [1]
