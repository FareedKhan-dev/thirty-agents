"""Chapter 27's parts: a paused call is saved, resumed from disk and run once; a rejected one never runs."""

from types import SimpleNamespace

from agents30 import clients
from agents30.agents import a27_gateway as ch
from agents30.clients import ClaudeClient
from tests.conftest import FakeSDK, claude_msg


def _task(gold_args: dict):
    act = SimpleNamespace(name="cancel_reservation", arguments=gold_args)
    ins = SimpleNamespace(reason_for_call="Cancel my trip.", known_info="", task_instructions="")
    return SimpleNamespace(id="t1", evaluation_criteria=SimpleNamespace(actions=[act]),
                           user_scenario=SimpleNamespace(instructions=ins))


def _rid(k: int = 0) -> str:
    return sorted(ch.fresh().tools.db.reservations)[k]


def test_an_approved_pause_resumes_from_disk_and_runs_once(tmp_path):
    clients.set_spend_ok(True)
    rid = _rid()
    sdk = FakeSDK([claude_msg(tool_uses=[("cancel_reservation", {"reservation_id": rid})], stop="tool_use"),
                   claude_msg("Your trip is cancelled.")])
    store = ch.Checkpoints(tmp_path / "cp.sqlite")
    out = ch.gateway(ClaudeClient("ch27", sdk=sdk), _task({"reservation_id": rid}), "t", store)
    assert out["pauses"] == 1 and [w["name"] for w in out["writes"]] == ["cancel_reservation"]
    assert out["db_match"] and ch.duplicates(out["writes"]) == 0
    state, db = store.load("t", "t1", 0)
    assert state["pending"][0]["name"] == "cancel_reservation" and db["reservations"][rid]["status"] != "cancelled"


def test_a_rejected_call_never_runs_and_its_note_reaches_the_agent(tmp_path):
    clients.set_spend_ok(True)
    rid, other = _rid(0), _rid(1)
    sdk = FakeSDK([claude_msg(tool_uses=[("cancel_reservation", {"reservation_id": other})], stop="tool_use"),
                   claude_msg("I could not cancel that booking.")])
    out = ch.gateway(ClaudeClient("ch27", sdk=sdk), _task({"reservation_id": rid}), "t",
                     ch.Checkpoints(tmp_path / "cp.sqlite"))
    assert out["writes"] == [] and out["decisions"][0]["approve"] is False
    result = sdk.messages.calls[1]["messages"][2]["content"][0]   # the list is shared, so index it
    assert result["is_error"] and result["content"].startswith("Rejected by the reviewer")
