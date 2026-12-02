"""Tools, the agent loop, statistics, the sandbox and text hygiene."""

import os
from typing import Literal

import pytest

from agents30 import clients, config, evals, sandbox, sanitize
from agents30.clients import ClaudeClient
from agents30.loop import run_claude_agent
from agents30.tools import Toolset, tool
from tests.conftest import FakeSDK, claude_msg


# ------------------------------------------------------------------ tools

@tool
def lookup(city: str, unit: Literal["c", "f"] = "c", days: list[int] | None = None) -> dict:
    """Weather for a city.

    city: the city name
    unit: c or f
    """
    return {"city": city, "unit": unit, "days": days or []}


def test_schema_from_signature_and_docstring():
    t = lookup.claude()
    assert t["name"] == "lookup" and t["description"] == "Weather for a city."
    props = t["input_schema"]["properties"]
    assert props["city"] == {"type": "string", "description": "the city name"}
    assert props["unit"]["enum"] == ["c", "f"]
    assert props["days"] == {"type": "array", "items": {"type": "integer"}}
    assert t["input_schema"]["required"] == ["city"]
    assert lookup.openai()["function"]["parameters"] == t["input_schema"]


def test_strict_tools_need_every_argument_required():
    with pytest.raises(TypeError, match="strict"):
        @tool(strict=True)
        def f(a: str, b: int = 1) -> str:
            """Doc."""
            return a


def test_toolset_turns_errors_into_results():
    ts = Toolset([lookup])
    assert ts.run("lookup", {"city": "Oslo"}) == ('{"city": "Oslo", "unit": "c", "days": []}', False)
    text, err = ts.run("lookup", {"town": "Oslo"})
    assert err and "bad arguments" in text
    assert ts.run("nope", {}) == ("unknown tool 'nope'", True)


# ------------------------------------------------------------------ the agent loop

@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


def test_loop_runs_tools_and_keeps_blocks_append_only():
    clients.set_spend_ok(True)
    sdk = FakeSDK([claude_msg("let me add", tool_uses=[("add", {"a": 2, "b": 3})], stop="tool_use"),
                   claude_msg("the sum is 5")])
    ep = run_claude_agent(ClaudeClient("ch01", sdk=sdk), model=config.HAIKU, system="s", user="2+3?",
                          tools=Toolset([add]), effort="low", role="t")
    assert ep.stop == "end_turn" and ep.turns == 2 and ep.final_text == "the sum is 5"
    assert [(e.name, e.result) for e in ep.events] == [("add", "5")]
    # the second request carried the first reply's blocks unchanged, thinking block included
    second = sdk.messages.calls[1]["messages"]
    assert second[1]["content"][0]["type"] == "thinking"
    assert second[2]["content"][0] == {"type": "tool_result", "tool_use_id": "toolu_0", "content": "5"}


def test_before_hook_can_answer_instead_of_the_tool():
    clients.set_spend_ok(True)
    sdk = FakeSDK([claude_msg(None, tool_uses=[("add", {"a": 1, "b": 1})], stop="tool_use"),
                   claude_msg("ok")])

    def block_adds(call, msgs):
        return ("blocked: adding needs approval", True)

    ep = run_claude_agent(ClaudeClient("ch01", sdk=sdk), model=config.HAIKU, system="s", user="x",
                          tools=Toolset([add]), effort="low", role="t", before_tool=block_adds)
    assert ep.events[0].hooked and ep.events[0].is_error
    assert sdk.messages.calls[1]["messages"][2]["content"][0]["is_error"] is True


def test_loop_stops_at_max_turns():
    clients.set_spend_ok(True)
    sdk = FakeSDK([claude_msg(None, tool_uses=[("add", {"a": 1, "b": 1})], stop="tool_use")] * 3)
    ep = run_claude_agent(ClaudeClient("ch01", sdk=sdk), model=config.HAIKU, system="s", user="x",
                          tools=Toolset([add]), effort="low", role="t", max_turns=3)
    assert ep.stop == "max_turns" and ep.turns == 3


# ------------------------------------------------------------------ statistics

def test_wilson_at_the_edges():
    lo, hi = evals.wilson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-4)
    assert evals.wilson(0, 0) == (0.0, 1.0)


def test_mcnemar_exact_matches_the_harness_study():
    assert evals.mcnemar_exact(10, 18) == pytest.approx(0.18494, abs=1e-4)
    assert evals.mcnemar_exact(0, 0) == 1.0


def test_pass_hat_k():
    assert evals.pass_hat_k(4, 3, 2) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        evals.pass_hat_k(2, 1, 3)


def test_answer_matching():
    assert evals.exact_match("The Eiffel Tower!", "eiffel tower") == 1.0
    assert evals.token_f1("Gustave Courbet was born on 10 June 1819.", "10 June 1819") == pytest.approx(0.5454, abs=1e-3)
    assert evals.set_f1({"A01", "B02"}, {"A01", "C03"}) == (0.5, 0.5, 0.5)
    assert evals.set_f1(set(), set()) == (1.0, 1.0, 1.0)


def test_paired_bootstrap_is_seeded():
    a, b = [0, 1, 0, 1, 1], [1, 1, 1, 1, 0]
    assert evals.paired_bootstrap(a, b, n=500, seed=3) == evals.paired_bootstrap(a, b, n=500, seed=3)
    assert evals.paired_bootstrap(a, b, n=500)[0] == pytest.approx(0.2)


# ------------------------------------------------------------------ sandbox

def test_sandbox_runs_code_and_hides_keys(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret-should-not-leak")
    r = sandbox.run_python("import os\nprint('key' if os.environ.get('ANTHROPIC_API_KEY') else 'clean')")
    assert r.returncode == 0 and r.stdout.strip() == "clean"


def test_sandbox_timeout_and_import_allowlist():
    r = sandbox.run_python("while True:\n    pass", timeout=2)
    assert r.timed_out
    r = sandbox.run_python("import socket\nprint(1)", allow={"math"})
    assert r.blocked == "imports" and "socket" in r.stderr
    r = sandbox.run_python("import math\nprint(math.floor(2.7))", allow={"math"})
    assert r.stdout.strip() == "2"


def test_sandbox_writes_given_files():
    r = sandbox.run_python("print(open('data.txt').read().upper())", files={"data.txt": "abc"})
    assert r.stdout.strip() == "ABC"


def test_sandbox_output_names_no_temporary_folder():
    a = sandbox.run_python("import os\nprint(os.getcwd())\nundefined_name")
    b = sandbox.run_python("import os\nprint(os.getcwd())\nundefined_name")
    assert "a30_" not in a.stdout + a.stderr and 'File "main.py", line 3' in a.stderr
    assert (a.stdout, a.stderr) == (b.stdout, b.stderr)        # the same code reads the same on every run


# ------------------------------------------------------------------ text hygiene

def test_redact_masks_numbers_and_emails():
    text, counts = sanitize.redact("card 4111 1111 1111 1111, mail a.b@example.com, call +44 20 7946 0958")
    assert "4111" not in text and "example.com" not in text and "7946" not in text
    assert counts == {"CARD": 1, "EMAIL": 1, "PHONE": 1}


def test_clean_drops_lone_surrogates():
    assert sanitize.clean("ok\ud800ok") == "okok"


def test_no_key_text_in_this_repo_kit():
    # the kit reads keys from files at call time and never holds a literal key
    for path in (config.ROOT / "agents30").glob("*.py"):
        assert "sk-ant-" not in path.read_text(encoding="utf-8")
    assert os.path.basename(str(config.CLAUDE_KEY_FILE)) == "claude_api_key.txt"
