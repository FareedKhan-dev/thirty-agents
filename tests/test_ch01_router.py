import pytest

from agents30 import clients, config
from agents30.agents import a01_router as ch
from agents30.clients import ClaudeClient
from tests.conftest import FakeSDK, claude_msg

TOY = [("my card never arrived", "card_arrival"), ("where is my new card", "card_arrival"),
       ("card still not here", "card_arrival"), ("how long does delivery take", "card_delivery_estimate"),
       ("when will my card be delivered", "card_delivery_estimate"), ("delivery time for cards", "card_delivery_estimate"),
       ("I want to close my account", "terminate_account"), ("delete my account please", "terminate_account"),
       ("cancel my account", "terminate_account")] * 4


def test_meanings_cover_exactly_the_77_intents():
    assert len(ch.MEANING) == 77
    assert all(v and len(v.split()) <= 12 for v in ch.MEANING.values())


def test_confusable_pairs_are_disjoint_and_fixed():
    clf = ch.IntentClassifier().fit([t for t, _ in TOY], [l for _, l in TOY])
    held = [("card still not here", "card_delivery_estimate"), ("delivery time for cards", "card_arrival"),
            ("delete my account please", "card_arrival")]
    pairs = ch.confusable_pairs(clf, held, k=5)
    flat = [x for a, b, _ in pairs for x in (a, b)]
    assert len(flat) == len(set(flat))                             # disjoint
    assert pairs == ch.confusable_pairs(clf, held, k=5)            # same rule, same answer
    assert pairs[0][:2] == ("card_arrival", "card_delivery_estimate")


def test_calibrate_finds_a_threshold_with_enough_precision():
    clf = ch.IntentClassifier().fit([t for t, _ in TOY], [l for _, l in TOY])
    t = ch.calibrate(clf, TOY, target=0.95)
    assert 0.0 < t <= 1.0


def fake_client(*answers):
    clients.set_spend_ok(True)
    msgs = [claude_msg(f'{{"intent": "{a}", "reason": "r"}}', thinking=False) for a in answers]
    sdk = FakeSDK(msgs)
    return ClaudeClient("ch01", sdk=sdk), sdk


@pytest.fixture
def clf():
    return ch.IntentClassifier().fit([t for t, _ in TOY], [l for _, l in TOY])


def test_confident_query_never_reaches_the_llm(clf):
    client, sdk = fake_client()
    d = ch.route("my card never arrived", clf, threshold=0.0, client=client, run="t")
    assert d.tier == "classifier" and d.intent == "card_arrival" and sdk.messages.calls == []


def test_uncertain_query_goes_to_the_llm_then_to_a_question_or_a_person(clf):
    client, sdk = fake_client("card_delivery_estimate", "unsure", "none")
    d = ch.route("card timing?", clf, threshold=1.01, client=client, run="t")
    assert d.tier == "llm" and d.intent == "card_delivery_estimate"
    d = ch.route("card again?", clf, threshold=1.01, client=client, run="t")
    assert d.tier == "clarify" and d.intent is None and d.question.startswith("Just to be sure")
    d = ch.route("something else", clf, threshold=1.01, client=client, run="t")
    assert d.tier == "human" and d.intent is None
    # the LLM chose among the classifier's candidates, plus unsure and none
    enum = sdk.messages.calls[0]["output_config"]["format"]["schema"]["properties"]["intent"]["enum"]
    assert enum[-2:] == ["unsure", "none"] and len(enum) == 5


def test_card_numbers_are_masked_before_the_llm(clf):
    client, sdk = fake_client("card_arrival")
    d = ch.route(ch.PLANTED[0], clf, threshold=1.01, client=client, run="t")
    sent = sdk.messages.calls[0]["messages"][0]["content"]
    assert "4539" not in sent and "[CARD]" in sent and d.masked == {"CARD": 1}


def test_naive_reads_the_whole_catalog():
    client, sdk = fake_client("card_arrival")
    intent, r = ch.llm_label_all(client, "where is my card", run="t")
    assert intent == "card_arrival"
    assert len(sdk.messages.calls[0]["output_config"]["format"]["schema"]["properties"]["intent"]["enum"]) == 77
    assert config.HAIKU == sdk.messages.calls[0]["model"]
