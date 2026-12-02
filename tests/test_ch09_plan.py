"""Chapter 9's parts on a small hand-made trip: the evaluator port, the formatter, the agent's checker, the plan
skeleton, and the step-by-step loop with and without the checker against a scripted model."""

import json

from agents30 import clients
from agents30.agents import a09_plan as ch
from agents30.clients import ClaudeClient
from tests.conftest import FakeSDK, claude_msg

REF = {
    "Attractions in Moab": [{"Name": "Arches Park", "City": "Moab"}, {"Name": "Dead Horse Point", "City": "Moab"}],
    "Restaurants in Moab": [{"Name": f"Diner {i}", "Average Cost": 10 + i, "Cuisines": "American, Mexican" if i == 1 else
                             "Cafe", "Aggregate Rating": 4.0, "City": "Moab"} for i in range(1, 6)],
    "Accommodations in Moab": [
        {"NAME": "Red Rock Inn", "price": 100.0, "room type": "Private room", "house_rules": "No pets",
         "minimum nights": 1.0, "maximum occupancy": 2, "review rate number": 4.0, "city": "Moab"},
        {"NAME": "Long Stay Lodge", "price": 50.0, "room type": "Entire home/apt", "house_rules": "No smoking",
         "minimum nights": 3.0, "maximum occupancy": 4, "review rate number": 4.0, "city": "Moab"}],
    "Flight from Denver to Moab on 2022-03-01": [
        {"Flight Number": "F1", "Price": 200, "DepTime": "08:00", "ArrTime": "09:30", "ActualElapsedTime": "1 hours 30 minutes",
         "FlightDate": "2022-03-01", "OriginCityName": "Denver", "DestCityName": "Moab", "Distance": 300.0}],
    "Self-driving from Denver to Moab": "self-driving, from Denver to Moab, duration: 5 hours 30 mins, distance: 570 km, cost: 28",
    "Taxi from Denver to Moab": "taxi, from Denver to Moab, duration: 5 hours 30 mins, distance: 570 km, cost: 570",
    "Flight from Moab to Denver on 2022-03-03": [
        {"Flight Number": "F2", "Price": 210, "DepTime": "18:00", "ArrTime": "19:30", "ActualElapsedTime": "1 hours 30 minutes",
         "FlightDate": "2022-03-03", "OriginCityName": "Moab", "DestCityName": "Denver", "Distance": 300.0}],
    "Self-driving from Moab to Denver": "self-driving, from Moab to Denver, duration: 5 hours 30 mins, distance: 570 km, cost: 28",
    "Taxi from Moab to Denver": "taxi, from Moab to Denver, duration: 5 hours 30 mins, distance: 570 km, cost: 570",
}
TRIP = {"id": "t", "org": "Denver", "dest": "Moab", "days": 3, "visiting_city_number": 1,
        "date": ["2022-03-01", "2022-03-02", "2022-03-03"], "people_number": 1, "budget": 1000,
        "local_constraint": {"house rule": None, "cuisine": ["Mexican"], "room type": None, "transportation": None},
        "query": "Denver to Moab, 3 days, $1,000, Mexican food.", "level": "medium", "ref": REF}
PARSE = {"origin": "Denver", "destination": "Moab", "days": 3, "dates": TRIP["date"], "people": 1, "budget": 1000,
         "cities_to_visit": 1, "house_rule": "none", "room_type": "none", "cuisines": ["Mexican"],
         "transportation": "none"}


def good_days():
    return [
        {"day": 1, "city": "Moab", "travel": {"mode": "flight", "from": "Denver", "to": "Moab", "flight_number": "F1"},
         "breakfast": "-", "lunch": "Diner 1, Moab", "dinner": "Diner 2, Moab", "attractions": ["Arches Park, Moab"],
         "accommodation": "Red Rock Inn, Moab"},
        {"day": 2, "city": "Moab", "travel": {"mode": "none"}, "breakfast": "Diner 3, Moab", "lunch": "Diner 4, Moab",
         "dinner": "Diner 5, Moab", "attractions": ["Dead Horse Point, Moab"], "accommodation": "Red Rock Inn, Moab"},
        {"day": 3, "city": "Denver", "travel": {"mode": "flight", "from": "Moab", "to": "Denver", "flight_number": "F2"},
         "breakfast": "-", "lunch": "-", "dinner": "-", "attractions": [], "accommodation": "-"}]


def test_a_valid_plan_passes_the_ported_evaluator_and_the_checker():
    plan = ch.to_plan(good_days(), TRIP)
    assert plan[0]["transportation"].startswith("Flight Number: F1, from Denver to Moab, Departure Time: 08:00")
    assert plan[0]["attraction"] == "Arches Park, Moab;" and plan[1]["accommodation"] == "Red Rock Inn, Moab"
    v = ch.evaluate(TRIP, plan)
    assert v["final_pass"] and v["cost"] == 200 + 11 + 12 + 100 + 13 + 14 + 15 + 100 + 210
    assert ch.check_days(good_days(), PARSE, TRIP) == []


def test_the_evaluator_and_the_checker_catch_the_same_breaks():
    days = good_days()
    days[1]["dinner"] = "Diner 1, Moab"                                       # a repeated restaurant
    assert not ch.evaluate(TRIP, ch.to_plan(days, TRIP))["commonsense"]["is_valid_restaurants"][0]
    assert any("already used" in x for x in ch.check_days(days, PARSE, TRIP))
    days = good_days()
    days[0]["accommodation"] = days[1]["accommodation"] = "Long Stay Lodge, Moab"   # needs 3 nights, gets 2
    assert not ch.evaluate(TRIP, ch.to_plan(days, TRIP))["commonsense"]["is_valid_accommodation"][0]
    assert any("needs at least 3 nights" in x for x in ch.check_days(days, PARSE, TRIP))
    days = good_days()
    days[0]["lunch"] = "Diner 3, Moab"
    days[1]["breakfast"] = "Diner 4, Moab"
    days[1]["lunch"] = "Diner 5, Moab"
    days[1]["dinner"] = "Diner 2, Moab"
    v = ch.evaluate(TRIP, ch.to_plan(days, TRIP))                            # no Mexican meal left
    assert v["hard"]["valid_cuisine"][0] is False and not v["final_pass"]
    assert any("no meal serves Mexican" in x for x in ch.check_days(days, PARSE, TRIP))
    poor = dict(PARSE, budget=500)
    assert any("over the budget" in x for x in ch.check_days(good_days(), poor, TRIP))
    assert not ch.evaluate(dict(TRIP, budget=500), ch.to_plan(good_days(), TRIP))["hard"]["valid_cost"][0]


def test_skeleton_and_lower_bound():
    plan = {"legs": [{"day": 1, "mode": "flight", "from": "Denver", "to": "Moab", "flight_number": "F1"},
                     {"day": 3, "mode": "flight", "from": "Moab", "to": "Denver", "flight_number": "F2"}],
            "stays": [{"city": "Moab", "first_night": 1, "nights": 2, "hotel": "Red Rock Inn, Moab"}],
            "ledger": {"transport": 410, "lodging": 200, "meals": 100}}
    days = ch.skeleton_days(plan, TRIP, PARSE)
    assert [d["accommodation"] for d in days] == ["Red Rock Inn, Moab", "Red Rock Inn, Moab", "-"]
    assert days[1]["city"] == "Moab" and days[2]["travel"]["to"] == "Denver"
    assert ch.skeleton_problems(plan, TRIP, PARSE) == []
    tight = dict(plan, ledger={"transport": 300, "lodging": 200, "meals": 100})
    assert any("more than the $300 set aside" in x for x in ch.skeleton_problems(tight, TRIP, PARSE))
    lb = ch.lower_bound(TRIP)
    assert lb["transport"] == 56 and lb["lodging"] == 200 and lb["meals"] == 11 + 12 + 13


def test_the_checks_on_the_checker_read_the_dataset_and_its_plans():
    assert ch.truth_parse(TRIP) == PARSE
    assert ch.days_from_plan(ch.to_plan(good_days(), TRIP), TRIP) == good_days()


def test_every_design_sees_the_same_routes_and_headings():
    box = ch.Sandbox(REF)
    routes = ch.lookup_text(box, "list_routes", {})
    assert routes.index("Denver to Moab on 2022-03-01") < routes.index("Moab to Denver on 2022-03-03")
    assert routes.endswith("Cities with hotels, restaurants and attractions: Moab")
    hotels = ch.lookup_text(box, "search_hotels", {"city": "Moab, Utah"})          # a state after the city is dropped
    assert hotels.startswith("Hotels in Moab:\nRed Rock Inn")
    assert "\n" + hotels in ch.options_text(TRIP)                                  # the planner reads the same lines
    flights = ch.lookup_text(box, "search_flights", {"origin": "Denver", "destination": "Moab", "date": "2022-03-01"})
    assert flights.startswith("Flights from Denver to Moab on 2022-03-01:\nF1 |")
    assert ch.LOOKUPS[0]["name"] == "list_routes"


def test_step_by_step_with_the_checker_sends_problems_back():
    clients.set_spend_ok(True)
    bad = good_days()
    bad[1]["dinner"] = "Diner 1, Moab"
    sdk = FakeSDK([claude_msg(None, tool_uses=[("search_hotels", {"city": "Moab"})], stop="tool_use"),
                   claude_msg(None, tool_uses=[("submit_plan", {"days": bad})], stop="tool_use"),
                   claude_msg(None, tool_uses=[("submit_plan", {"days": good_days()})], stop="tool_use")])
    out = ch.step_by_step(ClaudeClient("ch09", sdk=sdk), TRIP, "t", parse=PARSE)
    assert out["stop"] == "submitted" and out["lookups"] == 1 and len(out["checks"]) == 2 and out["checks"][1] == []
    sent = sdk.messages.calls[2]["messages"][-1]["content"][0]
    assert sent["is_error"] and "already used" in sent["content"]
    assert "Red Rock Inn" in sdk.messages.calls[1]["messages"][-1]["content"][0]["content"]
    sdk2 = FakeSDK([claude_msg(None, tool_uses=[("submit_plan", {"days": bad})], stop="tool_use")])
    out2 = ch.step_by_step(ClaudeClient("ch09", sdk=sdk2), TRIP, "t2")
    assert out2["stop"] == "submitted" and out2["checks"] == [] and json.dumps(out2["days"]) == json.dumps(bad)
