"""Chapter 8's parts on a toy catalog: schema conversion, BFCL's scoring rules, nested catalogs, the keyword search,
and both designs against a scripted model and stand-in servers."""

from agents30 import clients
from agents30.agents import a08_toolsearch as ch
from agents30.clients import ClaudeClient
from tests.conftest import FakeSDK, claude_msg

AREA = {"name": "geometry.area_circle", "description": "Area of a circle from its radius.",
        "parameters": {"type": "dict", "required": ["radius"],
                       "properties": {"radius": {"type": "float", "description": "the radius"},
                                      "units": {"type": "string", "description": "units of length"}}}}
EVENTS = {"name": "history.get_events", "description": "Historical events of a country in a period.",
          "parameters": {"type": "dict", "required": ["country", "period"],
                         "properties": {"country": {"type": "string"},
                                        "period": {"type": "tuple", "items": {"type": "integer"}},
                                        "filters": {"type": "dict", "properties": {"war": {"type": "boolean"}}}}}}
WEATHER = {"name": "weather_now", "description": "Current weather in a city.",
           "parameters": {"type": "dict", "required": ["city"], "properties": {"city": {"type": "string"}}}}
CATALOG = {f["name"]: {"bfcl": f, "tool": ch.claude_tool(f), "server": "mcp1"} for f in (AREA, EVENTS, WEATHER)}
Q = {"id": "q1", "question": "What is the area of a circle of radius 3 meters?", "own": ["geometry.area_circle"],
     "gold": {"geometry.area_circle": {"radius": [3.0], "units": ["meters", "m", ""]}}}


def test_schema_conversion_and_names():
    s = ch.claude_tool(EVENTS)["input_schema"]
    assert s["type"] == "object" and s["required"] == ["country", "period"]
    assert s["properties"]["period"] == {"type": "array", "items": {"type": "integer"}}
    assert s["properties"]["filters"]["type"] == "object"
    assert ch.to_schema({"type": "any", "description": "x"}) == {"description": "x"}
    assert ch.tool_name("geometry.area_circle") == "geometry_area_circle"
    assert not ch.keys_ok({"properties": {"año_vehiculo": {"type": "integer"}}}) and ch.keys_ok(s)


def test_bfcl_rules():
    assert ch.check("geometry.area_circle", {"radius": 3}, Q, CATALOG) == (True, "")        # int for float, units optional
    assert ch.check("geometry.area_circle", {"radius": 3.0, "units": "M"}, Q, CATALOG)[0]  # strings ignore case
    assert ch.check("weather_now", {"city": "x"}, Q, CATALOG) == (False, "called weather_now")
    assert ch.check("geometry.area_circle", {}, Q, CATALOG) == (False, "missing radius")
    assert not ch.check("geometry.area_circle", {"radius": 3, "color": "red"}, Q, CATALOG)[0]
    assert not ch.check("geometry.area_circle", {"radius": 4}, Q, CATALOG)[0]
    q2 = {"gold": {"history.get_events": {"country": ["France"], "period": [[1789, 1799]],
                                          "filters": [{"war": [True]}, ""]}}}
    assert ch.check("history.get_events", {"country": "france", "period": [1789, 1799]}, q2, CATALOG)[0]
    assert ch.check("history.get_events", {"country": "France", "period": [1789, 1799], "filters": {"war": True}},
                    q2, CATALOG)[0]
    assert not ch.check("history.get_events", {"country": "France", "period": [1790, 1799]}, q2, CATALOG)[0]
    assert ch.norm("April 1, 2024") == ch.norm("april 1 2024")


def test_catalogs_nest_and_keep_the_question_tools():
    big = {f"t{i}": {"bfcl": {}, "tool": {"name": f"t{i}"}, "server": "s"} for i in range(30)}
    q = {"id": "q", "own": ["t7", "t21"]}
    a, b, c = ch.catalog_for(q, 5, big), ch.catalog_for(q, 12, big), ch.catalog_for(q, None, big)
    assert set(q["own"]) <= set(a) <= set(b) <= set(c) and (len(a), len(b), len(c)) == (5, 12, 30)
    assert ch.catalog_for(q, 5, big) == a                                                     # seeded


def test_keyword_search_finds_the_tool():
    index = ch.ToolIndex(sorted(CATALOG), CATALOG)
    assert index.search("circle area radius")[0] == "geometry.area_circle"
    assert index.search("xyzzy") == []


class StandIn:
    def __init__(self):
        self.calls = []

    def call(self, server, tool, arguments):
        self.calls.append((server, tool, arguments))
        return '{"status": "received"}', False


def test_search_design_answers_searches_with_tool_references():
    clients.set_spend_ok(True)
    sdk = FakeSDK([claude_msg(None, tool_uses=[("search_tools", {"query": "circle area"})], stop="tool_use"),
                   claude_msg(None, tool_uses=[("geometry_area_circle", {"radius": 3, "units": "meters"})],
                              stop="tool_use")])
    servers = StandIn()
    res = ch.run_design(ClaudeClient("ch08", sdk=sdk), Q, None, "search", CATALOG, servers, "t")
    assert res["right"] and res["found_gold"] and res["searches"] == ["circle area"] and res["requests"] == 2
    first, second = sdk.messages.calls
    assert all(t.get("defer_loading") for t in first["tools"][1:]) and not first["tools"][0].get("defer_loading")
    refs = second["messages"][-1]["content"][0]["content"]
    assert {"type": "tool_reference", "tool_name": "geometry_area_circle"} in refs
    assert servers.calls == [("mcp1", "geometry.area_circle", {"radius": 3, "units": "meters"})]


def test_all_tools_design_scores_the_first_call():
    clients.set_spend_ok(True)
    sdk = FakeSDK([claude_msg(None, tool_uses=[("weather_now", {"city": "Paris"})], stop="tool_use")])
    res = ch.run_design(ClaudeClient("ch08", sdk=sdk), Q, None, "all_tools", CATALOG, StandIn(), "t")
    assert not res["right"] and res["called"] == "weather_now" and res["why"] == "called weather_now"
    assert sdk.messages.calls[0]["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert not any(t.get("defer_loading") for t in sdk.messages.calls[0]["tools"])
