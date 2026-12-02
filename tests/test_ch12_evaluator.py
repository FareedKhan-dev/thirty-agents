"""Chapter 12's parts: the ported IFEval checks on known cases, and the loop revising from the grader's misses."""

import json

from agents30 import clients
from agents30.agents import a12_evaluator as ch
from agents30.clients import ClaudeClient
from tests.conftest import FakeSDK, claude_msg


def test_the_ported_checks_follow_ifeval_rules():
    item = {"instruction_id_list": ["punctuation:no_comma", "length_constraints:number_words",
                                    "detectable_format:title", "startend:end_checker",
                                    "length_constraints:number_paragraphs", "detectable_content:postscript"],
            "kwargs": [{}, {"relation": "at least", "num_words": 5}, {}, {"end_phrase": "Any questions?"},
                       {"num_paragraphs": 2}, {"postscript_marker": "P.S."}]}
    good = "<<A Title>> one two three four five\n***\nSecond part. P.S. Any questions?"
    assert ch.score(item, good) == [True, True, True, True, True, True]
    bad = "one, two\n***\n***\nlast"
    assert ch.score(item, bad) == [False, False, False, False, False, False]


def test_the_loop_revises_from_the_misses_until_the_grader_passes():
    clients.set_spend_ok(True)
    fail = {"requirements": [{"requirement": "At least 5 words", "met": False, "problem": "only 2 words"}],
            "all_met": False}
    ok = {"requirements": [{"requirement": "At least 5 words", "met": True, "problem": ""}], "all_met": True}
    sdk = FakeSDK([claude_msg("two words"), claude_msg(json.dumps(fail)),
                   claude_msg("now there are six words here"), claude_msg(json.dumps(ok))])
    item = {"prompt": "Write at least 5 words.", "instruction_id_list": ["length_constraints:number_words"],
            "kwargs": [{"relation": "at least", "num_words": 5}]}
    out = ch.optimize(ClaudeClient("ch12", sdk=sdk), item, "t")
    assert out["response"] == "now there are six words here" and len(out["rounds"]) == 2
    assert [r["checks"] for r in out["rounds"]] == [[False], [True]]
    assert "only 2 words" in sdk.messages.calls[2]["messages"][-1]["content"]
    assert "two words" not in sdk.messages.calls[3]["messages"][0]["content"].split("Draft:")[0]
