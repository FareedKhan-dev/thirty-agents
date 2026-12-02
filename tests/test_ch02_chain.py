"""Chapter 2's code parts on hand-made records: amounts, gates, the rule, perturbations, scoring."""

import random

from agents30.agents import a02_chain as ch


def test_money_reads_both_separator_styles_and_decimals():
    assert ch.money("45,500") == 4550000 and ch.money("45.500") == 4550000
    assert ch.money("Rp.9.999") == 999900 and ch.money("@ 99.999") == 9999900
    assert ch.money("99,999.99") == 9999999 and ch.money("9.999,99") == 999999
    assert ch.money("-5,000") == -500000 and ch.money("(5.000)") == -500000
    assert ch.money("") is None and ch.money(None) is None and ch.money("abc") is None


def rec(lines, sub, tax=None, svc=None, disc=None, total=None):
    return {"lines": [{"name": f"x{i}", "count": 1, "price": p} for i, p in enumerate(lines)], "subtotal": sub,
            "tax": tax, "service": svc, "discount": disc, "total": total}


def test_gates_check_the_sum_of_lines_and_the_total():
    good = rec([1000, 2000, 3000], 6000, tax=600, svc=300, disc=900, total=6000)
    assert ch.gates(good) == []
    assert ch.gates(rec([1000, 2000, 3100], 6000, tax=600, total=6600)) == ["lines"]
    assert ch.gates(rec([1000, 2000, 3000], 6000, tax=600, total=6500)) == ["total"]
    assert ch.gates(rec([1000], None, total=1000)) == ["lines", "total"]


def test_the_rule_needs_three_lines_an_extra_charge_and_consistent_gold():
    assert ch.qualifies(rec([1000, 2000, 3000], 6000, tax=600, total=6600))
    assert not ch.qualifies(rec([1000, 5000], 6000, tax=600, total=6600))
    assert not ch.qualifies(rec([1000, 2000, 3000], 6000, total=6000))
    assert not ch.qualifies(rec([1000, 2000, 3000], 6000, tax=600, total=6700))


def test_perturbations_break_the_gates():
    good = rec([150000, 2500000, 3000000], 5650000, tax=565000, total=6215000)
    rng = random.Random(0)
    for _ in range(20):
        assert ch.gates(ch.perturb(good, "digit", rng))
        assert ch.gates(ch.perturb(good, "drop", rng))


def test_parsed_turns_printed_amounts_into_hundredths():
    raw = {"lines": [{"name": "TEA", "count": "2", "price": "16,000"}, {"name": "NOTE", "count": "", "price": ""}],
           "subtotal": "16,000", "tax": "1.600", "service": "", "discount": "-1,000", "total": "16,600"}
    p = ch.parsed(raw)
    assert p["lines"] == [{"name": "TEA", "count": 2, "price": 1600000}]
    assert (p["subtotal"], p["tax"], p["service"], p["discount"], p["total"]) == (1600000, 160000, None, 100000, 1660000)
    assert ch.gates(p) == []


def test_compare_scores_line_prices_as_a_multiset_and_the_summary_exactly():
    gold = rec([1000, 2000, 2000], 5000, tax=500, total=5500)
    assert ch.compare(rec([2000, 1000, 2000], 5000, tax=500, total=5500), gold)["right"]
    c = ch.compare(rec([1000, 2000], 5000, tax=500, total=5500), gold)
    assert not c["right"] and c["wrong_fields"] == ["lines"] and c["line_f1"] == 0.8
    assert ch.compare(None, gold)["right"] is False
