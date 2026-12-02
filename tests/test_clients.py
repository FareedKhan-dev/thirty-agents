import json

import httpx
import pytest

from agents30 import clients, config
from agents30.clients import ClaudeClient, QwenClient
from agents30.store import Ledger
from tests.conftest import FakeSDK, claude_msg

H = config.HAIKU


def p(**kw):
    base = {"model": H, "max_tokens": 100, "output_config": {"effort": "low"},
            "messages": [{"role": "user", "content": "hi"}]}
    base.update(kw)
    return base


# ------------------------------------------------------------------ the API rules, checked before sending

@pytest.mark.parametrize("bad, msg", [
    (p(temperature=0.2), "sampling"),
    ({"model": H, "max_tokens": 10, "messages": [{"role": "user", "content": "x"}]}, "effort"),
    (p(model=config.SONNET, thinking={"type": "disabled"}), "between_tools"),
    (p(model=config.OPUS, thinking={"type": "disabled"}), "cannot turn thinking off"),
    (p(thinking={"type": "disabled"}, output_config={"effort": "max"}), "low, medium or high"),
    (p(messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]), "prefill"),
    (p(fallbacks=["x"]), "fallbacks"),
    (p(model="claude-made-up"), "no price"),
])
def test_bad_requests_are_refused_before_sending(bad, msg):
    with pytest.raises(ValueError, match=msg):
        clients.check_claude_params(bad)


def test_thinking_disabled_is_allowed_on_haiku_at_low_effort():
    clients.check_claude_params(p(thinking={"type": "disabled"}))


# ------------------------------------------------------------------ guards

def test_paid_call_needs_the_spend_switch():
    c = ClaudeClient("ch01", sdk=FakeSDK([claude_msg("x")]))
    with pytest.raises(clients.SpendBlocked):
        c.create(p(), role="t")


def test_stop_file_and_cache_only(isolated):
    c = ClaudeClient("ch01", sdk=FakeSDK([claude_msg("x")]))
    config.STOP_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.STOP_FILE.write_text("stop")
    clients.set_spend_ok(True)
    with pytest.raises(clients.Stopped):
        c.create(p(), role="t")
    config.STOP_FILE.unlink()
    clients.set_cache_only(True)
    with pytest.raises(clients.CacheMiss):
        c.create(p(), role="t")


def test_course_budget_and_subcap(monkeypatch):
    clients.set_spend_ok(True)
    c = ClaudeClient("ch01", sdk=FakeSDK([claude_msg("x")]))
    monkeypatch.setattr(config, "CLAUDE_USD", 1e-9)
    with pytest.raises(clients.BudgetExceeded, match="budget"):
        c.create(p(), role="t")
    monkeypatch.setattr(config, "CLAUDE_USD", 30.0)
    other = ClaudeClient("chapter-with-no-cap", sdk=FakeSDK([claude_msg("x")]))
    with pytest.raises(clients.BudgetExceeded, match="no claude sub-cap"):
        other.create(p(), role="t")


# ------------------------------------------------------------------ cache, ledger, replay

def test_paid_then_replayed_for_free():
    clients.set_spend_ok(True)
    sdk = FakeSDK([claude_msg("hello", usage={"input_tokens": 1000, "output_tokens": 100})])
    c = ClaudeClient("ch01", sdk=sdk)
    r1 = c.create(p(), role="t", run="r")
    assert r1.ok and not r1.cached and r1.text == "hello"
    assert r1.cost == pytest.approx((1000 * 0.10 + 100 * 0.50) / 1e6)
    r2 = c.create(p(), role="t", run="r")
    assert r2.cached and r2.cost == 0.0 and r2.text == "hello"
    assert len(sdk.messages.calls) == 1                     # the second answer came from the cache
    rows = Ledger.at().rows(chapter="ch01")
    assert [r["cached"] for r in rows] == [0, 1]
    assert Ledger.at().spent("claude") == pytest.approx(r1.cost)
    # a replay in cache-only mode works with no key and no spend switch
    clients.set_spend_ok(False)
    clients.set_cache_only(True)
    assert ClaudeClient("ch01", sdk=None).create(p(), role="t").text == "hello"


def test_draws_are_separate_samples():
    clients.set_spend_ok(True)
    sdk = FakeSDK([claude_msg("a"), claude_msg("b")])
    c = ClaudeClient("ch01", sdk=sdk)
    assert c.create(p(), role="t", draw=0).text == "a"
    assert c.create(p(), role="t", draw=1).text == "b"


def test_a_refusal_is_cached_with_its_flag():
    clients.set_spend_ok(True)
    sdk = FakeSDK([claude_msg(None, stop="refusal")])
    c = ClaudeClient("ch01", sdk=sdk)
    r = c.create(p(), role="t")
    assert not r.ok and r.flag == "refusal"
    clients.set_cache_only(True)
    r2 = c.create(p(), role="t")
    assert r2.cached and r2.flag == "refusal" and not r2.ok


def test_tool_calls_and_thinking_blocks_come_back_intact():
    clients.set_spend_ok(True)
    msg = claude_msg("checking", tool_uses=[("lookup", {"q": "x"})], stop="tool_use")
    r = ClaudeClient("ch01", sdk=FakeSDK([msg])).create(p(), role="t")
    assert r.tool_calls == [{"id": "toolu_0", "name": "lookup", "arguments": {"q": "x"}, "caller": "direct"}]
    assert r.content[0] == {"type": "thinking", "thinking": "", "signature": "sig-abc"}


# ------------------------------------------------------------------ Qwen over a mock transport

def sse(*chunks):
    lines = [f"data: {json.dumps(c)}" for c in chunks] + ["data: [DONE]"]
    return "\n\n".join(lines).encode()


def qwen_with(responses, monkeypatch):
    monkeypatch.setattr(clients.time, "sleep", lambda s: None)
    queue = list(responses)

    def handler(request):
        status, body = queue.pop(0)
        return httpx.Response(status, content=body)

    c = QwenClient("ch23", transport=httpx.MockTransport(handler))
    monkeypatch.setattr(config, "QWEN_KEY_FILE", config.ROOT / "tests" / "conftest.py")   # any readable file
    return c


def test_qwen_text_reply_costs_its_listed_price(monkeypatch):
    clients.set_spend_ok(True)
    body = sse({"choices": [{"delta": {"content": "deal"}, "finish_reason": None}]},
               {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 9, "completion_tokens": 1}})
    c = qwen_with([(200, body)], monkeypatch)
    r = c.chat(config.Q27B, [{"role": "user", "content": "x"}], role="t")
    assert r.ok and r.text == "deal" and r.cost == 0.2
    assert Ledger.at().spent("qwen", "ch23") == pytest.approx(0.2)


def test_qwen_tool_call_arguments_are_parsed(monkeypatch):
    clients.set_spend_ok(True)
    body = sse({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "offer", "arguments": '{"food"'}}]}}]},
               {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": ': 2}'}}]}, "finish_reason": "tool_calls"}]})
    r = qwen_with([(200, body)], monkeypatch).chat(config.Q27B, [{"role": "user", "content": "x"}], role="t")
    assert r.tool_calls == [{"id": "c1", "name": "offer", "arguments": {"food": 2}}]


def test_qwen_empty_reply_is_charged_and_cached_with_a_flag(monkeypatch):
    clients.set_spend_ok(True)
    body = sse({"choices": [{"delta": {"content": ""}, "finish_reason": "stop"}]})
    c = qwen_with([(200, body)], monkeypatch)
    r = c.chat(config.Q27B, [{"role": "user", "content": "x"}], role="t")
    assert not r.ok and r.flag == "empty" and r.cost == 0.2
    clients.set_cache_only(True)
    assert c.chat(config.Q27B, [{"role": "user", "content": "x"}], role="t").flag == "empty"


def test_qwen_retries_a_busy_429_then_succeeds(monkeypatch):
    clients.set_spend_ok(True)
    ok = sse({"choices": [{"delta": {"content": "fine"}, "finish_reason": "stop"}]})
    c = qwen_with([(429, b"slow down"), (200, ok)], monkeypatch)
    r = c.chat(config.Q27B, [{"role": "user", "content": "x"}], role="t")
    assert r.ok and r.text == "fine"


def test_qwen_chapter_without_a_credit_subcap_cannot_spend(monkeypatch):
    clients.set_spend_ok(True)
    c = QwenClient("ch01", transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    with pytest.raises(clients.BudgetExceeded, match="no qwen sub-cap"):
        c.chat(config.Q27B, [{"role": "user", "content": "x"}], role="t")


def test_a_rejected_request_is_cached_and_replays_as_a_rejection():
    import anthropic
    import httpx

    from agents30.clients import RequestRejected

    resp = httpx.Response(400, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
    err = anthropic.BadRequestError("messages.1: tool_use ids were found without tool_result blocks",
                                    response=resp, body=None)

    class Refusing:
        calls = 0

        def stream(self, **params):
            Refusing.calls += 1
            raise err

    from types import SimpleNamespace
    clients.set_spend_ok(True)
    sdk = SimpleNamespace(messages=Refusing(), beta=SimpleNamespace(messages=Refusing()))
    c = ClaudeClient("kit", sdk=sdk)
    params = {"model": "claude-haiku-5-5", "max_tokens": 10, "output_config": {"effort": "low"},
              "messages": [{"role": "user", "content": "hi"}]}
    for _ in range(2):
        try:
            c.create(params, role="t")
            raise AssertionError("expected a rejection")
        except RequestRejected as e:
            assert "tool_use ids were found" in str(e)
    assert Refusing.calls == 1          # the second time came from the cache, with nothing sent
