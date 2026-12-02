"""Chapter 19's parts: a quote counts only when it is on the person's page, and each worker sees one person."""

from agents30 import clients
from agents30.agents import a19_wide as ch
from agents30.clients import ClaudeClient
from tests.conftest import FakeSDK, claude_msg

PEOPLE = [{"name": "Ada Example", "title": "Ada Example", "year": 2020, "dob": "1950-01-02", "pob": "Leeds"}]
PAGES = {"Ada Example": {"revid": 1, "text": "Ada Example (born 2 January 1950 in Leeds) is a physicist."}}


def test_the_score_checks_values_and_that_each_quote_is_on_the_page(monkeypatch):
    monkeypatch.setattr(ch, "pages", lambda: PAGES)
    good = {"name": "Ada Example", "date_of_birth": "1950-01-02", "date_quote": "born 2 January 1950",
            "place_of_birth": "Leeds, England", "place_quote": "in Leeds"}
    assert ch.score(PEOPLE, [good]) == [{"name": "Ada Example", "row": True, "date": True, "place": True,
                                         "quotes": True}]
    made_up = {**good, "place_quote": "raised in Leeds by her aunt"}
    assert ch.score(PEOPLE, [made_up])[0]["quotes"] is False
    assert ch.score(PEOPLE, [])[0]["row"] is False


def test_a_worker_reads_its_page_and_submits_one_row(monkeypatch):
    clients.set_spend_ok(True)
    monkeypatch.setattr(ch, "pages", lambda: PAGES)
    row = {"name": "Ada Example", "date_of_birth": "1950-01-02", "date_quote": "born 2 January 1950",
           "place_of_birth": "Leeds", "place_quote": "in Leeds"}
    sdk = FakeSDK([claude_msg(tool_uses=[("read_page", {"title": "Ada Example"})], stop="tool_use"),
                   claude_msg(tool_uses=[("submit_row", row)], stop="tool_use")])
    out = ch.team(ClaudeClient("ch19", sdk=sdk), PEOPLE, "t")
    assert out["rows"] == [row] and out["reads"] == ["Ada Example"]
    first = sdk.messages.calls[0]["messages"][0]["content"]
    assert "Ada Example" in first and "Your one person" in first
    assert "born 2 January 1950" in sdk.messages.calls[1]["messages"][2]["content"][0]["content"]
