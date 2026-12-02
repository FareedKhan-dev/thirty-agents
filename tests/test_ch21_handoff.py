"""Chapter 21's parts: the turn score, and ownership moving with a note when triage names a new flow."""

import json

from agents30 import clients
from agents30.agents import a21_handoff as ch
from agents30.clients import ClaudeClient
from tests.conftest import FakeSDK, claude_msg


def test_an_action_counts_by_name_and_fully_with_its_values():
    gold = {"action": "pull-up-account", "values": ["crystal minh"]}
    assert ch.same({"action": "pull-up-account", "values": ["Crystal Minh"]}, gold) == (True, True)
    assert ch.same({"action": "pull-up-account", "values": []}, gold) == (True, False)
    assert ch.same({"action": "verify-identity", "values": ["crystal minh"]}, gold) == (False, False)


def test_a_new_flow_moves_ownership_with_a_note_of_the_actions_done(monkeypatch):
    clients.set_spend_ok(True)
    monkeypatch.setattr(ch, "guideline", lambda flow: f"procedure for {flow}")
    monkeypatch.setattr(ch, "flows", lambda: ["product_defect", "order_issue"])
    monkeypatch.setattr(ch, "actions", lambda: ["pull-up-account", "validate-purchase"])
    sdk = FakeSDK([claude_msg(json.dumps({"flow": "product_defect"})),
                   claude_msg(json.dumps({"action": "pull-up-account", "values": ["crystal minh"]})),
                   claude_msg(json.dumps({"flow": "order_issue"})),
                   claude_msg(json.dumps({"action": "validate-purchase", "values": []}))])
    client, state = ClaudeClient("ch21", sdk=sdk), {}
    turns = [{"speaker": "customer", "text": "I want to return jeans", "flow": "product_defect"}]
    ch.handoffs(client, turns, state, "t")
    turns += [{"speaker": "action", "text": "Account has been pulled up for Crystal Minh.", "flow": "product_defect"},
              {"speaker": "customer", "text": "Also, where is my other order?", "flow": "order_issue"}]
    out = ch.handoffs(client, turns, state, "t")
    assert out["flow"] == "order_issue" and state["switches"] == 1
    assert "Account has been pulled up" in sdk.messages.calls[3]["messages"][0]["content"]
    assert "procedure for order_issue" in sdk.messages.calls[3]["system"][0]["text"]
