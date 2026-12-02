"""Chapter 11's parts: the recorded script on the old and new page, and a repair checked before it is kept."""

import json

from agents30 import clients
from agents30.agents import a11_computer as ch
from agents30.clients import ClaudeClient
from tests.conftest import FakeSDK, claude_msg

REC = {"user_id": "u1", "first_name": "Ada", "last_name": "Lee", "email": "ada@example.com", "dob": "1990-01-02",
       "address1": "1 Main St", "city": "Austin", "state": "TX", "zip": "78701"}


def test_the_recorded_script_runs_on_its_page_and_breaks_on_the_redesign():
    with ch.Browser() as b:
        assert ch.script_alone(b, "v1", REC)["ok"] is True
        broke = ch.script_alone(b, "v2", REC)
    assert broke["ok"] is False and broke["broke_at"] == "first_name"


def test_a_repair_must_match_exactly_one_element_before_it_is_kept():
    clients.set_spend_ok(True)
    sdk = FakeSDK([claude_msg(json.dumps({"selector": "input", "why": "an input"})),
                   claude_msg(json.dumps({"selector": "#p-given", "why": "the given-name field"}))])
    with ch.Browser() as b:
        page = b.page("v2")
        step = ch.recorded_script()[0]
        fixed, calls = ch.repair(ClaudeClient("ch11", sdk=sdk), page, step, "0 elements match #first_name", "t")
        assert ch.do(page, fixed, REC) is None
        page.close()
    assert fixed["selector"] == "#p-given" and [c["matches"] for c in calls] == [8, 1]
    assert "matched 8 elements" in sdk.messages.calls[1]["messages"][0]["content"]
