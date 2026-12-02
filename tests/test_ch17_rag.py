"""Chapter 17's parts: the sample rule, the index that hides an item's gold passages, and the agentic pipeline's
plan, check and one re-query, with a scripted model."""

import json
from pathlib import Path

from agents30 import clients
from agents30.agents import a17_rag as ch
from agents30.clients import ClaudeClient
from tests.conftest import FakeSDK, claude_msg

CORPUS = [{"id": "1:1", "doc": 1, "text": "Firms must keep client money in a segregated account."},
          {"id": "1:2", "doc": 1, "text": "Segregated accounts are reconciled every day."},
          {"id": "2:1", "doc": 2, "text": "Third party providers must report incidents within one hour."},
          {"id": "2:2", "doc": 2, "text": "Incident reports go to the regulator by email."}]


def test_the_sample_is_ten_multi_document_questions_with_two_to_abstain_on(monkeypatch):
    real = Path(ch.__file__).resolve().parents[2] / "data" / "samples" / "ch17"
    monkeypatch.setattr(ch.fetch, "chapter_dir", lambda chapter: real)       # the real sample, read only
    items = ch.sample()
    assert len(items) == 10 and [i["abstain"] for i in items] == [False] * 8 + [True] * 2
    assert all(len({g.split(":")[0] for g in i["gold"]}) >= 2 for i in items)
    assert ch.sample() == items                                              # seeded


def test_the_index_hides_excluded_passages():
    index = ch.Index(CORPUS)
    assert [p["id"] for p in index.search("segregated account", k=2)] == ["1:1", "1:2"]
    assert "1:1" not in [p["id"] for p in index.search("segregated account", k=2, exclude=frozenset({"1:1"}))]


def test_the_agent_plans_checks_and_searches_once_more_for_what_is_missing():
    clients.set_spend_ok(True)
    script = [claude_msg(json.dumps({"searches": ["segregated client money"]})),
              claude_msg(json.dumps({"enough": False, "missing": ["incident report deadline"]})),
              claude_msg(json.dumps({"answer": "Segregate client money and report incidents within one hour.",
                                     "citations": ["1:1", "2:1"], "abstain": False}))]
    sdk = FakeSDK(script)
    item = {"id": "q", "question": "How must firms hold client money and report incidents?", "gold": ["1:1", "2:1"],
            "abstain": False}
    out = ch.agentic(ClaudeClient("ch17", sdk=sdk), ch.Index(CORPUS), item, "t")
    assert out["again"] == ["incident report deadline"] and "2:1" in out["read"] and out["requests"] == 3
    asked = sdk.messages.calls[2]["messages"][0]["content"]
    assert "[2:1]" in asked and "[1:1]" in asked                              # the answer step saw both documents
