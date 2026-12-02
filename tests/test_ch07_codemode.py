"""Chapter 7's parts: our tool copies, the expression reader's limits, records, the answer check, and the code-mode
loop against a scripted model."""

import ast
import json

import pytest

from agents30 import clients
from agents30.agents import a07_codemode as ch
from agents30.clients import ClaudeClient
from tests.conftest import FakeSDK, claude_msg


def test_tool_copies():
    assert ch.caesar_decode("Khoor Zruog!", 3) == "Hello World!"
    assert ch.reverse_string(ch.convert_hex_to_ascii("636261")) == "abc"
    assert ch.calculator("2 + (3 * 4) - 10 / 4") == 11.5
    assert ch.calculator("__import__('os').getcwd()").startswith("Failed to evaluate")
    assert ch.calculate_tariff(650.0, 7) == pytest.approx(45.5)
    assert ch.find_minimum([3, 1, 2]) == 1 and ch.total([1, 2, 3.5]) == 6.5


def test_the_reader_refuses_anything_outside_its_list():
    r = ch.Reader({}, {}, {})
    for src in ("__import__('os')", "().__class__", "open('x')", "eval('1')", "[x for x in ().__bases__]"):
        with pytest.raises(ValueError):
            r.ev(ast.parse(src, mode="eval").body)
    assert r.ev(ast.parse("min([x * 2 for x in (3, 1) if x > 0])", mode="eval").body) == 2


def test_the_reader_counts_and_traces_tool_calls():
    r = ch.Reader({"reverse_string": ch.reverse_string}, {}, {})
    assert r.ev(ast.parse("reverse_string(reverse_string('ab'))", mode="eval").body) == "ab"
    assert r.calls == 2 and r.trace == [("reverse_string", ["ab"], "ba"), ("reverse_string", ["ba"], "ab")]
    assert ch.as_arguments("book_hotel", ["A", "wifi", "pool"]) == {"location": "A", "preferences": ["wifi", "pool"]}
    assert ch.as_arguments("find_maximum", [1, 5]) == {"values": [1, 5]}
    assert ch.as_arguments("calculate_tariff", [650.0, 7]) == {"price": 650.0, "tariff_rate": 7}


def test_records_keep_the_value_and_grow_with_the_scale():
    small = json.loads(ch.record("convert_currency", {"base_price": 100, "conversion_rate": 1.5}, 150.0, 1))
    big = json.loads(ch.record("convert_currency", {"base_price": 100, "conversion_rate": 1.5}, 150.0, 50))
    assert small["value"] == big["value"] == 150.0
    assert len(small["audit_trail"]) == 2 and len(big["audit_trail"]) == 100
    assert ch.record("x", {"a": 1}, 1, 50) == ch.record("x", {"a": 1}, 1, 50)      # the same call, the same bytes
    text, err = ch.toolset(["convert_currency"], 1).run("convert_currency", {"base_price": 2, "conversion_rate": 3})
    assert not err and json.loads(text)["value"] == 6


def test_the_answer_check():
    assert ch.answer_of("I worked it out.\n**Answer:** 8,100\nDone.") == "8,100"
    assert ch.matches("8,100", 8100.0) and ch.matches("$615.0", 615) and ch.matches("615.0000001", 615)
    assert not ch.matches("616", 615) and not ch.matches(None, 615) and not ch.matches("about 615", 615)
    assert ch.matches("[36380, 48150.0, 68480]", [36380.0, 48150.0, 68480.0])
    assert not ch.matches("[36380, 48150]", [36380.0, 48150.0, 68480.0])
    assert ch.matches("'bcdef'", "bcdef") and not ch.matches("bcdeg", "bcdef")


def test_every_gold_chain_replays_through_the_live_tools():
    tasks = ch.build_data()["tasks"]
    assert len(tasks) == ch.N_TASKS and not any(t["name"] in ch.EXCLUDED for t in tasks)
    for t in tasks:
        trace = ch.gold_trace(t)
        assert len(trace) == t["gold_calls"] >= ch.MIN_CALLS
        ts = ch.toolset(ch.tools_of(t), 1)
        for name, arguments, value in trace:
            text, err = ts.run(name, arguments)
            assert not err and text == ch.record(name, arguments, value, 1)


def ptc_msg(content, stop, container="container_abc"):
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-5-5", "content": content,
            "stop_reason": stop, "usage": {"input_tokens": 900, "output_tokens": 120},
            "container": {"id": container, "expires_at": "2026-12-30T00:00:00Z"}}


def test_code_mode_answers_paused_calls_and_continues_the_container():
    clients.set_spend_ok(True)
    code = {"type": "server_tool_use", "id": "srvtoolu_1", "name": "code_execution",
            "input": {"code": "import json\nv = json.loads(await convert_currency(base_price=2, conversion_rate=3))"}}
    call = {"type": "tool_use", "id": "toolu_1", "name": "convert_currency",
            "input": {"base_price": 2, "conversion_rate": 3},
            "caller": {"type": "code_execution_20260120", "tool_id": "srvtoolu_1"}}
    done = {"type": "text", "text": "The value is 6.\nAnswer: 6"}
    sdk = FakeSDK([ptc_msg([code, call], "tool_use"), ptc_msg([done], "end_turn")])
    task = {"domain": "trade_calculator", "name": "t/x", "instruction": "Convert 2 at rate 3.", "expected": 6.0}
    res = ch.code_mode(ClaudeClient("ch07", sdk=sdk), task, 50, "t")
    assert res["right"] and res["calls"] == res["calls_from_code"] == 1 and res["programs"] == 1
    first, second = sdk.messages.calls
    assert "container" not in first and second["container"] == "container_abc"
    reply_turn = second["messages"][-1]
    assert reply_turn["role"] == "user" and all(b["type"] == "tool_result" for b in reply_turn["content"])
    assert json.loads(reply_turn["content"][0]["content"])["value"] == 6
    tools = {t.get("name"): t for t in second["tools"]}
    assert tools["code_execution"]["type"] == ch.CODE_TOOL["type"]
    assert tools["convert_currency"]["allowed_callers"] == [ch.CALLER]


def test_tool_calls_sends_every_record_back_into_the_conversation():
    clients.set_spend_ok(True)
    sdk = FakeSDK([claude_msg(None, tool_uses=[("convert_currency", {"base_price": 2, "conversion_rate": 3})],
                              stop="tool_use"),
                   claude_msg("Answer: 6")])
    task = {"domain": "trade_calculator", "name": "t/x", "instruction": "Convert 2 at rate 3.", "expected": 6.0}
    res = ch.tool_calls(ClaudeClient("ch07", sdk=sdk), task, 50, "t")
    assert res["right"] and res["calls"] == 1 and res["requests"] == 2
    sent = sdk.messages.calls[1]["messages"][-1]["content"][0]["content"]
    assert len(json.loads(sent)["audit_trail"]) == 100


def test_each_record_size_starts_its_own_session():
    """The first request is the same at both sizes; a cached first answer must never hand two runs one container."""
    clients.set_spend_ok(True)
    code = {"type": "server_tool_use", "id": "srvtoolu_1", "name": "code_execution", "input": {"code": "..."}}
    call = {"type": "tool_use", "id": "toolu_1", "name": "convert_currency",
            "input": {"base_price": 2, "conversion_rate": 3},
            "caller": {"type": "code_execution_20260120", "tool_id": "srvtoolu_1"}}
    done = {"type": "text", "text": "Answer: 6"}
    sdk = FakeSDK([ptc_msg([code, call], "tool_use", "c1"), ptc_msg([done], "end_turn", "c1"),
                   ptc_msg([code, call], "tool_use", "c50"), ptc_msg([done], "end_turn", "c50")])
    client = ClaudeClient("ch07", sdk=sdk)
    task = {"domain": "trade_calculator", "name": "t/x", "instruction": "Convert 2 at rate 3.", "expected": 6.0}
    assert ch.code_mode(client, task, 1, "t")["right"] and ch.code_mode(client, task, 50, "t")["right"]
    assert len(sdk.messages.calls) == 4
    assert [c.get("container") for c in sdk.messages.calls] == [None, "c1", None, "c50"]


def test_a_refused_continuation_ends_the_run_as_a_failure():
    from agents30.clients import RequestRejected

    code = {"type": "server_tool_use", "id": "srvtoolu_1", "name": "code_execution", "input": {"code": "..."}}
    call = {"type": "tool_use", "id": "toolu_1", "name": "convert_currency",
            "input": {"base_price": 2, "conversion_rate": 3},
            "caller": {"type": "code_execution_20260120", "tool_id": "srvtoolu_1"}}
    first = clients.claude_reply(ptc_msg([code, call], "tool_use"), "claude-haiku-5-5", "r", 1.0, False, 0.001, "")

    class Stub:
        n = 0

        def create(self, params, **kw):
            self.n += 1
            if self.n == 1:
                return first
            raise RequestRejected("Error code: 400 - {'message': 'messages.1: `tool_use` ids were found without'}")

    task = {"domain": "trade_calculator", "name": "t/x", "instruction": "Convert 2 at rate 3.", "expected": 6.0}
    res = ch.code_mode(Stub(), task, 50, "t")
    assert not res["right"] and res["answer"] is None and res["stop"].startswith("rejected: messages.1")
    assert res["requests"] == 1 and res["calls_from_code"] == 1
