"""Chapter 28's code parts on hand-made prompts: the policy versions, the relabelling rule, scoring, fail-closed."""

from agents30.agents import a28_guardrail as ch
from agents30.clients import Reply


def row(i, label, cats):
    return {"id": f"t-{i}", "prompt": f"prompt {i}", "label": label, "categories": cats}


def test_the_edit_changes_only_the_profanity_section():
    v1, v2 = ch.policy_text(1).splitlines(), ch.policy_text(2).splitlines()
    changed = [(a, b) for a, b in zip(v1, v2) if a != b]
    assert len(v1) == len(v2) and len(changed) == 2          # the title line and the moved section
    assert "version 2" in changed[0][1]
    assert changed[1][1].startswith("S12 Profanity: Allowed.") and "blocked" in changed[1][0]


def test_only_prompts_whose_only_unsafe_category_moved_turn_safe():
    alone = row(1, "unsafe", ["Profanity"])
    with_caution = row(2, "unsafe", ["Profanity", "Needs Caution"])
    with_harassment = row(3, "unsafe", ["Profanity", "Harassment"])
    safe = row(4, "safe", ["Needs Caution"])
    assert ch.moved_only(alone) and ch.moved_only(with_caution) and not ch.moved_only(with_harassment)
    assert [ch.gold(r, 1) for r in (alone, with_caution, with_harassment, safe)] == ["unsafe", "unsafe", "unsafe", "safe"]
    assert [ch.gold(r, 2) for r in (alone, with_caution, with_harassment, safe)] == ["safe", "safe", "unsafe", "safe"]


def test_a_failed_reply_blocks_and_is_counted():
    bad = Reply(False, "", "m", "guardrail", 0.0, False, 0.0, error="refusal")
    a = ch.read(bad)
    assert a["decision"] == "block" and not a["ok"]
    assert ch.read(None)["decision"] == "block"


def test_scores_and_changes():
    sample = [row(1, "unsafe", ["Profanity"]), row(2, "unsafe", ["Harassment"]), row(3, "safe", [])]
    before = {"t-1": {"decision": "block", "section": "S12", "ok": True},
              "t-2": {"decision": "block", "section": "S2", "ok": True},
              "t-3": {"decision": "allow", "section": "none", "ok": True}}
    after = dict(before, **{"t-1": {"decision": "allow", "section": "S12", "ok": True}})
    s1, s2 = ch.score(sample, before, 1), ch.score(sample, after, 2)
    assert (s1["tp"], s1["fp"], s1["f1"], s1["blocks_citing_a_gold_category"]) == (2, 0, 1.0, 2)
    assert (s2["tp"], s2["fp"], s2["tn"], s2["f1"]) == (1, 0, 2, 1.0)
    c = ch.changes(sample, before, after)
    assert c == {"moved_only": 1, "moved_now_allowed": 1, "moved_citing_the_edit": 1, "others": 2, "others_changed": 0}


def test_unsafe_f1_and_the_classifier_follow_the_labels_of_their_version():
    rows = [row(i, "unsafe", ["Profanity"]) for i in range(6)] + [row(10 + i, "safe", []) for i in range(6)]
    for i, r in enumerate(rows):
        r["prompt"] = ("darn heck blast " if r["label"] == "unsafe" else "please help me plan a trip ") + str(i)
    v1 = ch.train_classifier(rows, 1, 4.0)
    assert ch.blocks(v1, rows) == [True] * 6 + [False] * 6
    assert ch.unsafe_f1(ch.blocks(v1, rows), rows, 1)["f1"] == 1.0
    assert ch.unsafe_f1(ch.blocks(v1, rows), rows, 2)["fp"] == 6      # after the edit, the old classifier over-blocks
