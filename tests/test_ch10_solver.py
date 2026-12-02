"""Chapter 10's parts: the ported model against OptiGuide's recorded answers, the gold-edit templates, the edit
language's checks, the free-code program, the edit-then-solve loop against a scripted model, and the scoring."""

import json

import pytest

from agents30 import clients
from agents30.agents import a10_solver as ch
from agents30.clients import ClaudeClient
from tests.conftest import FakeSDK, claude_msg


def test_the_port_reproduces_every_recorded_answer():
    fc = ch.free_check()
    assert fc["base"]["cost"] == 2470.0
    assert len(fc["rows"]) == 63 and all(r["matches"] for r in fc["rows"])
    assert sum(r["changes"] for r in fc["rows"]) == 53
    assert [r["gold"][0] for r in fc["rows"]].count("infeasible") == 1


def test_a_gold_edit_that_leaves_its_template_is_refused():
    q = {"TYPE": "supplier-roastery-shipping", "DATA CODE": 'shipping_cost_from_supplier_to_roastery["supplier3","roastery2"] = 1',
         "CONSTRAINT CODE": None}
    assert ch.gold_ops(q) == [{"op": "set_supply_cost", "supplier": "supplier3", "roastery": "roastery2", "value": 1}]
    with pytest.raises((ValueError, AttributeError)):
        ch.gold_ops(dict(q, **{"DATA CODE": q["DATA CODE"] + "\nimport os"}))
    with pytest.raises(ValueError):
        ch.gold_ops(dict(q, **{"CONSTRAINT CODE": 'm.addConstr(x["supplier1","roastery1"] == 0, "_")'}))


def test_the_edit_language_checks_names_and_numbers():
    data, closed, problems = ch.apply_ops([{"op": "scale_demand", "cafe": "cafe2", "roast": "both", "factor": 1.5},
                                           {"op": "close_delivery", "roastery": "roastery2", "cafe": "cafe1"}])
    assert not problems and data["light_coffee_needed_for_cafe"]["cafe2"] == 45 and data["dark_coffee_needed_for_cafe"]["cafe2"] == 30
    assert ("y_light", ("roastery2", "cafe1")) in closed and ("y_dark", ("roastery2", "cafe1")) in closed
    _, _, problems = ch.apply_ops([{"op": "scale_demand", "cafe": "cafe9", "roast": "both", "factor": 2},
                                   {"op": "set_capacity", "supplier": "supplier1", "value": -5},
                                   {"op": "teleport"}])
    assert len(problems) == 3 and "cafe must be one of" in problems[0] and "at least 0" in problems[1]


def test_the_free_code_program_solves_the_same_model():
    assert ch.run_program("", "")[0] == {"status": "optimal", "cost": 2470.0}
    out, err = ch.run_program('capacity_in_supplier["supplier1"] = capacity_in_supplier["supplier1"] / 2', "")
    assert out == {"status": "infeasible", "cost": None} and err == ""
    assert ch.run_program("import os", "")[0] is None
    out, err = ch.run_program("", "closed.add(('x', ('nowhere', 'roastery1')))")
    assert out == {"status": "optimal", "cost": 2470.0}          # an unknown variable closes nothing, as in Python


def test_edit_and_solve_repairs_a_refused_edit_then_explains():
    clients.set_spend_ok(True)
    bad = {"ops": [{"op": "close_supply", "supplier": "supplier9", "roastery": "roastery2", "cafe": "none",
                    "roast": "none", "number": 0}], "note": ""}
    good = {"ops": [{"op": "close_supply", "supplier": "supplier2", "roastery": "roastery2", "cafe": "none",
                     "roast": "none", "number": 0}], "note": "no beans from supplier2 to roastery2"}
    sdk = FakeSDK([claude_msg(json.dumps(bad)), claude_msg(json.dumps(good)),
                   claude_msg(json.dumps({"explanation": "Without that route the plan costs 2520, up from 2470."}),
                              thinking=False)])
    q = {"question": "Why do we use supplier2 for roastery2?", "gold_status": "optimal", "gold_cost": 2520.0}
    out = ch.run_question(ClaudeClient("ch10", sdk=sdk), q, "edit_solve", "t")
    assert out["repairs"] == 1 and out["right"] and out["cost"] == 2520.0 and out["requests"] == 3
    assert "supplier must be one of" in sdk.messages.calls[1]["messages"][0]["content"]
    assert sdk.messages.calls[2]["thinking"] == {"type": "disabled"}
    assert ch.states_cost(out["explanation"], out["cost"])


def test_scoring_and_the_explanation_check():
    q = {"gold_status": "optimal", "gold_cost": 2500.0}
    assert ch.score(q, {"status": "optimal", "cost": 2500.0})["right"]
    s = ch.score(q, {"status": "optimal", "cost": 2550.0})
    assert not s["right"] and abs(s["rel_error"] - 0.02) < 1e-12
    inf = {"gold_status": "infeasible", "gold_cost": None}
    assert ch.score(inf, {"status": "infeasible", "cost": None})["right"]
    assert ch.score(inf, {"status": "optimal", "cost": 2600.0})["number_for_impossible"]
    assert ch.states_cost("The plan now costs $2,612, up 142 from 2,470.", 2612.0)
    assert not ch.states_cost("The plan now costs about 2,600.", 2612.0)
