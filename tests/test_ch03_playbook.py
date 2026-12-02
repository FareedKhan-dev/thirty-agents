"""Chapter 3's code parts on hand-made contracts: spans, quote checks, gold overlap, scoring."""

from agents30.agents import a03_playbook as ch


def test_spans_reads_the_stored_list_and_tolerates_junk():
    assert ch.spans("['a clause', '  ', 'another']") == ["a clause", "another"]
    assert ch.spans("[]") == [] and ch.spans("not a list") == []


def contract():
    text = ("1. Term.\nThis Agreement  starts on signing.\n\n7. Non-Competition. During the term, Distributor shall not "
            "sell any product that competes with the Products in the Territory.\n9. Insurance. None.")
    return {"text": text, "gold": {"Non-Compete": True, "Audit Rights": False},
            "spans": {"Non-Compete": ["Distributor shall not sell any product that competes with the Products in the Territory"],
                      "Audit Rights": []}}


def test_quotes_are_checked_with_whitespace_and_curly_quotes_folded():
    c = contract()
    ans = {"Non-Compete": {"present": True, "quote": "This Agreement starts on\nsigning."},
           "Audit Rights": {"present": True, "quote": "The licensor may audit the books."}}
    v = ch.verify_quotes(c, ans)
    assert v["Non-Compete"]["verified"] and not v["Audit Rights"]["verified"]
    assert ch.fold("“yes”  it’s") == "\"yes\" it's"


def test_a_quote_matches_the_gold_when_it_shares_a_long_run_with_a_marked_clause():
    gold = contract()["spans"]["Non-Compete"]
    assert ch.overlaps("During the term, Distributor shall not sell any product that competes with the Products", gold)
    assert not ch.overlaps("This Agreement starts on signing.", gold)
    assert not ch.overlaps("", gold)


def test_score_counts_decisions_and_quotes():
    c = contract()
    good = ch.verify_quotes(c, {"Non-Compete": {"present": True, "quote": "Distributor shall not sell any product that "
                                                                          "competes with the Products in the Territory."},
                                "Audit Rights": {"present": False, "quote": ""}})
    bad = ch.verify_quotes(c, {"Non-Compete": {"present": False, "quote": ""},
                               "Audit Rights": {"present": True, "quote": "made up"}})
    row = {"naive": {"rules": ch.score_contract(c, bad), "cost": 0.0, "calls": 1, "seconds": 1.0},
           "agent": {"rules": ch.score_contract(c, good), "cost": 0.0, "calls": 2, "seconds": 2.0}}
    s = ch.score([row])
    assert (s["agent"]["tp"], s["agent"]["tn"], s["agent"]["quotes_in_contract"], s["agent"]["quotes_on_gold_clause"]) == (1, 1, 1, 1)
    assert (s["naive"]["fn"], s["naive"]["fp"], s["naive"]["quotes_in_contract"]) == (1, 1, 0)
    assert s["agent"]["f1"] == 1.0 and s["naive"]["f1"] == 0.0


def test_first_clause_and_quote_coverage():
    c = contract()
    assert 0 < ch.first_clause(c, "Non-Compete") < 1 and ch.first_clause(c, "Audit Rights") is None
    assert ch.quote_coverage(c, "Distributor shall not sell any product") == 1.0
    assert ch.quote_coverage(c, "") == 0.0
    # a page footer skipped inside a clause keeps most of the quote, a made-up sentence keeps little
    assert ch.quote_coverage(c, "Distributor shall not sell any product that competes with the Products XX") > 0.8
    assert ch.quote_coverage(c, "The licensor may audit the books and records each year.") < 0.5


def test_caught_only_by_needs_a_true_clause_a_found_quote_and_the_other_design_saying_no():
    c = contract()
    good = {"present": True, "quote": "Distributor shall not sell any product that competes with the Products",
            "verified": True}
    no = {"present": False, "quote": "", "verified": False}
    playbook = [{"category": "Non-Compete"}, {"category": "Audit Rights"}]
    got = {0: {"naive": {"Non-Compete": no, "Audit Rights": no}, "agent": {"Non-Compete": good, "Audit Rights": no}}}
    c["idx"] = 0
    assert ch.caught_only_by([c], playbook, got, "agent") == [(0, "Non-Compete")]
    assert ch.caught_only_by([c], playbook, got, "naive") == []
    got[0]["naive"]["Non-Compete"] = good            # both found it: no longer one design's catch
    assert ch.caught_only_by([c], playbook, got, "agent") == []


def test_cache_use_prices_the_same_tokens_without_a_cache():
    rows = [{"agent": {"cost": 0.0, "usage": [
        {"input_tokens": 10, "cache_creation_input_tokens": 50_000, "output_tokens": 0},
        {"input_tokens": 10, "cache_read_input_tokens": 50_000, "output_tokens": 0}]}}]
    u = ch.cache_use(rows)
    assert (u["calls"], u["wrote"], u["read"]) == (2, 1, 1)
    # each request is priced on its own, so neither crosses the 100K-token price step
    assert abs(u["cost_without_cache"] - 100_020 * 0.10 / 1e6) < 1e-9


def test_a_clause_marked_in_pieces_is_found_by_its_first_piece():
    c = contract()
    pieced = "7. Non-Competition.<omitted>sell any product that competes"
    assert ch.span_position(c, pieced) == c["text"].find("7. Non-Competition.") / len(c["text"])
