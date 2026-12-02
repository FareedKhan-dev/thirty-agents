"""Chapter 23's parts: points as CaSiNo scores them, the offer the code plans, and a negotiation's deal."""

from agents30.agents import a23_negotiate as ch

OURS = {"High": "Firewood", "Medium": "Food", "Low": "Water"}
THEIRS = {"High": "Firewood", "Medium": "Water", "Low": "Food"}


def test_points_match_a_real_casino_deal():
    # the dataset's first dialogue: 3 firewood and 1 food scored 19; 2 food and 3 water scored 18
    assert ch.value(OURS, {"Firewood": 3, "Food": 1, "Water": 0}) == 19
    assert ch.value(THEIRS, {"Firewood": 0, "Food": 2, "Water": 3}) == 18
    assert len(ch.SPLITS) == 64 and ch.rest({"Food": 1, "Water": 0, "Firewood": 3}) == {"Food": 2, "Water": 3,
                                                                                         "Firewood": 0}


def test_the_plan_never_goes_below_the_floor_and_concedes_with_time():
    item = {"ours": {"rank": OURS}, "theirs": {"rank": THEIRS}}
    first, late = ch.plan(item, THEIRS, 0), ch.plan(item, THEIRS, 4)
    assert ch.value(OURS, first) >= ch.FLOOR and ch.value(OURS, late) >= ch.FLOOR
    assert ch.value(THEIRS, ch.rest(late)) >= ch.value(THEIRS, ch.rest(first))


def test_a_deal_is_what_the_accepted_offer_gives_us(monkeypatch):
    item = {"id": "t", "ours": {"rank": OURS, "why": {}}, "theirs": {"rank": THEIRS, "why": {}}}
    offer = {"Firewood": 3, "Food": 1, "Water": 0}
    monkeypatch.setattr(ch, "naive", lambda client, it, log, run: {"side": "ours", "message": "m", "action": "offer",
                                                                  "offer": offer})
    monkeypatch.setattr(ch, "counterpart", lambda qwen, it, log, run: {"side": "theirs", "message": "ok",
                                                                       "action": "accept", "offer": offer})
    out = ch.negotiate(None, None, item, "naive", "t")
    assert out["deal"] == offer and out["ours"] == 19 and out["theirs"] == 18 and out["turns"] == 2
