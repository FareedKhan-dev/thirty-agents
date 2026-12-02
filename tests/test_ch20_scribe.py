"""Chapter 20's parts: numbers read however they were spoken, the fact and sentence checks, and the fact-first scribe."""

import json

from agents30 import clients
from agents30.agents import a20_scribe as ch
from agents30.clients import ClaudeClient
from tests.conftest import FakeSDK, claude_msg

DIALOGUE = ("[doctor] are you still taking the lisinopril ?\n"
            "[patient] yes , twenty milligrams every morning .\n"
            "[doctor] any chest pain ?\n"
            "[patient] no , none .\n"
            "[doctor] your blood pressure today is one forty over ninety .")


def test_numbers_are_read_however_they_were_spoken():
    assert {"20"} <= ch.numbers_said("twenty milligrams") and "140" in ch.numbers_said("one forty over ninety")
    assert ch.numbers_stated("BP 140/90 on lisinopril 20 mg") == {"140", "90", "20"}
    assert ch.numbers_stated("COVID-19 vaccine, A1c, 3rd visit") == set()      # digits inside names are not numbers
    assert ch.numbers_stated("10mg twice") == {"10"} and ch.numbers_stated("one point five") == {"1.5"}


def test_a_fact_is_held_when_it_cites_no_line_or_a_number_nobody_said_there():
    conv = ch.lines(DIALOGUE)
    facts = ch.check_facts([{"text": "lisinopril 20 mg daily", "lines": [2]},
                            {"text": "lisinopril 40 mg daily", "lines": [2]},
                            {"text": "blood pressure 140/90", "lines": [4]},      # one line off: still near
                            {"text": "no chest pain", "lines": [99]}], conv)
    assert [f["held"] for f in facts] == ["", "a number not said there: 40", "", "cites no line"]


def test_a_sentence_is_dropped_without_a_kept_fact_or_with_a_number_its_facts_do_not_give():
    kept = {1: {"text": "lisinopril 20 mg daily"}, 3: {"text": "blood pressure 140/90"}}
    ok, dropped = ch.check_sentences([{"section": "RESULTS", "text": "Blood pressure was 140/90.", "facts": [3]},
                                      {"section": "HISTORY OF PRESENT ILLNESS", "text": "He takes 40 mg.", "facts": [1]},
                                      {"section": "REVIEW OF SYSTEMS", "text": "No chest pain.", "facts": [2]}], kept)
    assert [s["text"] for s in ok] == ["Blood pressure was 140/90."]
    assert [d["why"] for d in dropped] == ["a number its facts do not give: 40", "cites no kept fact"]


def test_a_written_note_splits_into_sections_and_sentences():
    note = "CHIEF COMPLAINT\n\nCough.\n\nASSESSMENT AND PLAN\n\n1. Hypertension.\n- Continue lisinopril. Recheck in 3 months."
    assert ch.parse_note(note) == [["CHIEF COMPLAINT", ["Cough."]],
                                   ["ASSESSMENT AND PLAN", ["Hypertension.", "Continue lisinopril.",
                                                            "Recheck in 3 months."]]]


def test_the_fact_first_scribe_writes_only_from_kept_facts_and_lists_the_rest():
    clients.set_spend_ok(True)
    facts = {"facts": [{"text": "takes lisinopril 20 mg every morning", "kind": "medication", "negated": False,
                        "speaker": "patient", "lines": [2]},
                       {"text": "no chest pain", "kind": "symptom", "negated": True, "speaker": "patient",
                        "lines": [4]},
                       {"text": "blood pressure 150/90", "kind": "exam", "negated": False, "speaker": "doctor",
                        "lines": [5]}]}
    written = {"sentences": [{"section": "HISTORY OF PRESENT ILLNESS", "text": "He takes lisinopril 20 mg daily.",
                              "facts": [1]},
                             {"section": "PHYSICAL EXAMINATION", "text": "Blood pressure was 150/90.", "facts": [3]}]}
    sdk = FakeSDK([claude_msg(json.dumps(facts)), claude_msg(json.dumps(written))])
    out = ch.fact_first(ClaudeClient("ch20", sdk=sdk), {"dialogue": DIALOGUE}, "t")
    assert out["held"] == [3] and out["unused"] == [2] and out["dropped"][0]["why"] == "cites no kept fact"
    assert out["sections"] == [["HISTORY OF PRESENT ILLNESS", ["He takes lisinopril 20 mg daily."]]]
    assert "F3" not in sdk.messages.calls[1]["messages"][0]["content"]      # a held fact never reaches the writer
