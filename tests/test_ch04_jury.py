"""Chapter 4's logic on hand-made pairs: eligibility, order mapping, votes, the panel, the scorer."""

from agents30.agents import a04_jury as ch


def pair(idx, overall, scores=(1, 2), domain="general", language="english"):
    return {"idx": idx, "domain": domain, "language": language, "overall_preference": overall,
            "individual_preference": [{"score": s} for s in scores], "context": [{"role": "user", "content": "q"}],
            "response1": "one", "response2": "two"}


def test_eligible_needs_agreeing_annotators_and_the_right_domain():
    assert ch.eligible(pair(1, 2, (1, 2)))
    assert not ch.eligible(pair(1, 2, (1, -1)))                     # people disagree
    assert not ch.eligible(pair(1, 2, (2,)))                         # one person only
    assert not ch.eligible(pair(1, 2, (1, 2), domain="multilingual", language="french"))
    assert ch.eligible(pair(1, -1, (-1, -2), domain="code", language="python"))


def test_letters_map_back_to_responses_in_both_orders():
    r = pair(1, 2)
    assert ch.as_response(r, 1, "A") == 1 and ch.as_response(r, 1, "B") == 2
    assert ch.as_response(r, 2, "A") == 2 and ch.as_response(r, 2, "B") == 1
    assert ch.as_response(r, 1, None) is None and ch.as_response(r, 2, "C") is None
    assert "Response A ===\ntwo" in ch.prompt(r, 2)


def test_a_judge_votes_only_when_both_orders_agree():
    assert ch.vote(2, 2) == 2 and ch.vote(1, 2) is None and ch.vote(None, 1) is None


def test_the_panel_needs_two_agreeing_votes_and_no_dissent():
    assert ch.panel([2, 2, None]) == 2
    assert ch.panel([2, None, None]) is None
    assert ch.panel([1, 2, 1]) is None


def test_score_counts_naive_judges_and_panel():
    pairs = [pair(1, 2), pair(2, -1, (-1, -1))]
    v = {}
    for j in ch.JUDGES:
        v[(1, j, 1)], v[(1, j, 2)] = 2, 2                            # everyone right on pair 1
    v[(2, "haiku", 1)], v[(2, "haiku", 2)] = 2, 1                    # haiku flips on pair 2
    v[(2, "sonnet", 1)], v[(2, "sonnet", 2)] = 1, 1
    v[(2, "qwen", 1)], v[(2, "qwen", 2)] = 2, 2
    s = ch.score(pairs, v)
    assert s["naive"]["right"] == 1 and s["judges"]["haiku"]["flips"] == 1
    assert s["panel"] == {"right": 1, "wrong": 0, "to_person": 1}


def test_shorter_and_the_leanings_count_position_and_length():
    a, b = pair(1, 2), pair(2, -1, (-1, -1))
    a["response1"], a["response2"] = "a long answer", "short"         # people prefer 2, the shorter
    b["response1"], b["response2"] = "tiny", "a much longer answer"   # people prefer 1, the shorter
    assert ch.shorter(a) == 2 and ch.shorter(b) == 1 and ch.shorter(pair(3, 1)) is None
    v = {}
    for j in ch.JUDGES:
        v[(1, j, 1)], v[(1, j, 2)] = 1, 2        # always the response shown first: a flip, no vote
        v[(2, j, 1)], v[(2, j, 2)] = 1, 1        # the same response in both orders: a vote for the shorter
    s = ch.leanings([a, b], v)
    assert s["people_shorter"] == 2
    assert s["haiku"]["picked_first_shown"] == 3        # pair a twice, and pair b in order 1
    assert (s["sonnet"]["votes"], s["sonnet"]["votes_for_shorter"]) == (1, 1)
