"""Chapter 25's parts: the match rule for CodiEsp's codes, and the advisor request with a scripted model."""

from agents30 import clients, config
from agents30.agents import a25_advisor as ch
from agents30.clients import ClaudeClient
from tests.conftest import FakeSDK, claude_msg


def test_a_gold_code_without_its_7th_character_matches_the_code_that_adds_it():
    assert ch.matches("S22.41XA", "s22.41x") and ch.matches("W19.XXXA", "w19.xxx") and ch.matches("K80.20", "k80.20")
    assert not ch.matches("S42.0", "s42.009") and not ch.matches("S42.009AB", "s42.009")
    s = ch.score(["K80.20", "K80.50", "E66.9", "R10.13"], ["k80.20", "k80.50", "e66.9", "r10.9", "k85.10"])
    assert (s["tp"], s["pred"], s["gold"]) == (3, 4, 5) and (s["cat_tp"], s["cat_pred"], s["cat_gold"]) == (3, 3, 4)


def test_the_advisor_design_sends_the_beta_and_the_tool_and_keeps_the_advice(monkeypatch):
    clients.set_spend_ok(True)
    monkeypatch.setattr(ch, "nlm", lambda terms, fields="code,name", n=12: {
        "total": 2, "items": [["K80.20", "Calculus of gallbladder without cholecystitis without obstruction"],
                              ["K80.50", "Calculus of bile duct without cholangitis or cholecystitis"]]})
    first = claude_msg(None, tool_uses=[("search_codes", {"terms": "gallstones"})], stop="tool_use")
    first["content"][1:1] = [
        {"type": "server_tool_use", "id": "srvtoolu_1", "name": "advisor", "input": {}},
        {"type": "advisor_tool_result", "tool_use_id": "srvtoolu_1",
         "content": {"type": "advisor_result", "text": "Gallbladder stones without cholecystitis: K80.20.",
                     "stop_reason": "end_turn"}}]
    sdk = FakeSDK([first, claude_msg(None, tool_uses=[("submit", {"codes": ["K80.20"]})], stop="tool_use")])
    out = ch.code_note(ClaudeClient("ch25", sdk=sdk), {"text": "Gallstones on ultrasound.", "gold": ["k80.20"]},
                       "advisor", "t")
    sent = sdk.messages.calls[0]
    assert sent["betas"] == [ch.BETA] and sent["tools"][-1]["model"] == config.OPUS48
    assert out["consults"] == 1 and out["advice"] == ["Gallbladder stones without cholecystitis: K80.20."]
    assert out["codes"] == ["K80.20"] and out["score"]["tp"] == 1 and out["requests"] == 2
