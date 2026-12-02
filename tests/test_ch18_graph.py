"""Chapter 18's parts: the graph and its name lookup, the score, and the walk with a scripted model."""

from agents30 import clients
from agents30.agents import a18_graph as ch
from agents30.clients import ClaudeClient
from tests.conftest import FakeSDK, claude_msg

TRIPLES = [{"subject": "Polish-Russian War", "relation": "director", "object": "Xawery Żuławski",
            "paragraph": "Polish-Russian War (film)"},
           {"subject": "Xawery Żuławski", "relation": "mother", "object": "Małgorzata Braunek",
            "paragraph": "Xawery Żuławski"}]


def test_the_graph_finds_names_and_walks_both_directions():
    g = ch.Graph(TRIPLES)
    assert g.find("Polish-Russian War (Film)") == ["Polish-Russian War"]       # a note in brackets is ignored
    assert g.find("Zulawski") == [] and g.find("Xawery") == ["Xawery Żuławski"]
    assert [e[1] for e in g.around("Xawery Żuławski")] == ["director", "mother"]


def test_exact_match_and_f1_use_the_usual_normalisation():
    assert ch.em_f1("The Paris.", "paris") == (1, 1.0)
    em, f1 = ch.em_f1("Paris, France", "Paris")
    assert em == 0 and round(f1, 3) == 0.667


def test_the_walk_follows_relations_to_an_answer():
    clients.set_spend_ok(True)
    script = [claude_msg(None, tool_uses=[("find_entity", {"name": "Polish-Russian War"})], stop="tool_use"),
              claude_msg(None, tool_uses=[("relations", {"entity": "Polish-Russian War"})], stop="tool_use"),
              claude_msg(None, tool_uses=[("relations", {"entity": "Xawery Żuławski"})], stop="tool_use"),
              claude_msg(None, tool_uses=[("answer", {"text": "Małgorzata Braunek"})], stop="tool_use")]
    sdk = FakeSDK(script)
    out = ch.walk(ClaudeClient("ch18", sdk=sdk), ch.Graph(TRIPLES), {}, {
        "question": "Who is the mother of the director of film Polish-Russian War (Film)?"}, "t")
    assert out["answer"] == "Małgorzata Braunek" and out["requests"] == 4
    assert "mother | Małgorzata Braunek" in out["calls"][2]["result"]
