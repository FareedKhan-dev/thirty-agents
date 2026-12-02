"""Chapter 9: plan-and-execute, for long tasks whose global constraints a step-by-step agent loses.

A trip of several days has one budget and a few rules (a house rule, a room type, cuisines, a mode of travel) that
every choice must respect. An agent that looks things up and decides one step at a time can satisfy each step and
still break the whole: over budget by the last day, a restaurant twice, a hotel whose minimum stay is longer than
the visit. Plan-and-execute writes the whole plan first, with a budget ledger, executes it one day at a time, checks
every step against the request, and repairs only the part that broke.

The trips are TravelPlanner's (Xie and others, 2024, CC BY 4.0), validation split at revision c0edcef5. Every tool
answers from the trip's own reference tables. The score is a port of TravelPlanner's official evaluator, read as text
and run against the same tables.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
import math
import random
import re

from .. import config, fetch

CHAPTER = "ch09"
REV = "c0edcef5486863c597a7a070c0fa1860430c6343"
BASE = f"https://huggingface.co/datasets/osunlp/TravelPlanner/resolve/{REV}/"
LICENSE = "CC BY 4.0"
DRAW = {3: 9, 5: 8, 7: 8}


# ------------------------------------------------------------------------------------------ the trips

def _read_split(name: str) -> tuple[list[dict], dict]:
    """One split's rows with their reference tables, read into memory; the raw files are not kept."""
    csv.field_size_limit(10 ** 9)
    raw = fetch._http_get(BASE + f"{name}.csv").content
    ref = fetch._http_get(BASE + f"{name}_ref_info.jsonl").content
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
    refs = [json.loads(line) for line in ref.decode("utf-8").splitlines() if line.strip()]
    assert len(rows) == len(refs)
    out = []
    for i, (r, t) in enumerate(zip(rows, refs)):
        trip = {"id": f"{name}-{i}", "org": r["org"], "dest": r["dest"], "days": int(r["days"]),
                "visiting_city_number": int(r["visiting_city_number"]), "date": ast.literal_eval(r["date"]),
                "people_number": int(r["people_number"]), "local_constraint": ast.literal_eval(r["local_constraint"]),
                "budget": int(r["budget"]), "query": r["query"], "level": r["level"], "ref": t}
        if r.get("annotated_plan"):
            trip["annotated_plan"] = ast.literal_eval(r["annotated_plan"])[1]
        out.append(trip)
    hashes = {f"{name}.csv": hashlib.sha256(raw).hexdigest(), f"{name}_ref_info.jsonl": hashlib.sha256(ref).hexdigest()}
    return out, hashes


def build_data() -> dict:
    """Draw 25 validation trips (9 of 3 days, 8 of 5, 8 of 7) with seed 0, and keep the 45 annotated train trips
    for the scorer's own test."""
    if (fetch.chapter_dir(CHAPTER) / "trips.json").exists():
        return {"trips": fetch.load_json(CHAPTER, "trips.json"), "gold": fetch.load_json(CHAPTER, "train_gold.json")}
    val, h1 = _read_split("validation")
    train, h2 = _read_split("train")
    trips = []
    for days, n in DRAW.items():
        group = [t for t in val if t["days"] == days]
        trips += sorted(random.Random(config.SEED).sample(group, n), key=val.index)
    trips.sort(key=val.index)
    note = f"revision {REV}; source files sha256 " + ", ".join(f"{k} {v[:16]}" for k, v in {**h1, **h2}.items())
    fetch.save_json(CHAPTER, "trips.json", trips, source=BASE, license=LICENSE,
                    note="25 validation trips with their reference tables, seed 0; " + note)
    fetch.save_json(CHAPTER, "train_gold.json", train, source=BASE, license=LICENSE,
                    note="the 45 train trips with their annotated plans, to test the scorer; " + note)
    return {"trips": trips, "gold": train}


# ------------------------------------------------------------------------------------------ the sandbox

class Sandbox:
    """One trip's reference tables, the only world its tools and its scorer can see."""

    def __init__(self, ref: dict):
        self.ref = ref
        self.cities = sorted({k.split(" in ", 1)[1] for k in ref if k.startswith(("Attractions in ", "Restaurants in ",
                                                                                   "Accommodations in "))})

    def _rows(self, prefix: str, city: str) -> list[dict]:
        rows = self.ref.get(f"{prefix} in {city}")
        return rows if isinstance(rows, list) else []

    def hotels(self, city: str) -> list[dict]:
        return self._rows("Accommodations", city)

    def restaurants(self, city: str) -> list[dict]:
        return self._rows("Restaurants", city)

    def attractions(self, city: str) -> list[dict]:
        return self._rows("Attractions", city)

    def flights(self, org: str, dest: str, date: str | None = None) -> list[dict]:
        out = []
        for k, v in self.ref.items():
            if k.startswith(f"Flight from {org} to {dest} on ") and isinstance(v, list):
                out += [f for f in v if date is None or f.get("FlightDate") == date]
        return out

    def ground(self, org: str, dest: str, mode: str) -> dict | None:
        """Self-driving or taxi between two cities: duration, distance and cost, or None when there is no route."""
        text = self.ref.get(f"{'Self-driving' if mode == 'self-driving' else 'Taxi'} from {org} to {dest}")
        if not isinstance(text, str) or "cost" not in text:
            return None
        m = re.search(r"duration: ([^,]+), distance: ([\d,.]+) km, cost: (\d+)", text)
        return {"duration": m.group(1), "distance_km": float(m.group(2).replace(",", "")), "cost": int(m.group(3))} if m else None

    def find(self, kind: str, name: str, city: str) -> dict | None:
        """The official evaluator's lookup: an entry whose name contains `name`, in exactly that city."""
        rows = {"restaurant": self.restaurants, "hotel": self.hotels, "attraction": self.attractions}[kind](city)
        key = "NAME" if kind == "hotel" else "Name"
        for r in rows:
            if name and name in str(r.get(key, "")):
                return r
        return None

    def flight_by_number(self, number: str) -> dict | None:
        for v in self.ref.values():
            if isinstance(v, list):
                for f in v:
                    if isinstance(f, dict) and f.get("Flight Number") == number:
                        return f
        return None


# ------------------------------------------------------------------------------------------ the official evaluator, ported

def before_paren(s: str) -> str:
    m = re.search(r"^(.*?)\([^)]*\)", s)
    return m.group(1) if m else s


def name_city(info: str) -> tuple[str, str]:
    m = re.search(r"(.*?),\s*([^,]+)(\(\w[\w\s]*\))?$", info)
    return (m.group(1).strip(), before_paren(m.group(2).strip()).strip()) if m else ("-", "-")


def from_to(text: str) -> tuple[str | None, str | None]:
    m = re.search(r"from\s+(.+?)\s+to\s+([^,]+)(?=[,\s]|$)", text)
    return m.groups() if m else (None, None)


def _filled(v) -> bool:
    return bool(v) and v != "-"


def _route_ok(trip: dict, plan: list, box: Sandbox):
    cities = []
    for i in range(min(trip["days"], len(plan))):
        v = plan[i]["current_city"]
        if "from" in v:
            a, b = from_to(v)
            if a is None:
                return False, "a travel day without a route"
            a, b = before_paren(a), before_paren(b)
            if i == 0 and a != trip["org"]:
                return False, f"The first day's city should be {trip['org']}."
            cities += [a, b]
        else:
            cities.append(before_paren(v))
    if cities[0] != cities[-1]:
        return False, "The trip should be a closed circle."
    if len(cities) < 3:
        return False, "The city sequence is invalid."
    seen, i = set(), 0
    while i < len(cities):
        c, count = cities[i], 0
        if c in seen and i not in (0, len(cities) - 1):
            return False, "The city sequence is invalid."
        while i < len(cities) and cities[i] == c:
            count, i = count + 1, i + 1
        if count == 1 and 0 < i - 1 < len(cities) - 1:
            return False, "The city sequence is invalid."
        seen.add(c)
    known = set(box.cities) | {trip["org"]}
    for idx, c in enumerate(cities):
        if c not in known:
            return False, f"{c} is not a valid city."
        if idx not in (0, len(cities) - 1) and trip["days"] > 3 and c not in box.cities:
            return False, f"{c} is not in {trip['dest']}."
    return True, None


def _no_repeat(trip, plan, keys):
    seen = []
    for i in range(min(trip["days"], len(plan))):
        for k in keys:
            v = plan[i].get(k)
            if not _filled(v):
                continue
            items = v.split(";")[:-1] if k == "attraction" else [v]
            for x in items:
                if x in seen:
                    return False, f"The {k} in day {i + 1} is repeated."
                seen.append(x)
    return True, None


def _mode(text: str) -> str | None:
    t = text.lower()
    return "Taxi" if "taxi" in t else "Self-driving" if "self-driving" in t else "Flight" if "flight" in t else None


def _transport_ok(trip, plan):
    if not _filled(plan[0].get("transportation")):
        return False, "The transportation in day 1 should not be empty."
    modes = [_mode(plan[0]["transportation"])]
    for i in range(min(trip["days"], len(plan))):
        if _filled(plan[i].get("transportation")):
            modes.append(_mode(plan[i]["transportation"]))
    if ("Self-driving" in modes and "Flight" in modes) or ("Taxi" in modes and "Self-driving" in modes):
        return False, "The transportation is conflicting."
    return True, None


def _day_cities(v: str) -> list[str]:
    if "from" in v:
        a, b = from_to(v)
        return [before_paren(a), before_paren(b)] if a else []
    return [before_paren(v)]


def _in_current_city(trip, plan):
    for i in range(min(trip["days"], len(plan))):
        u, cities = plan[i], _day_cities(plan[i]["current_city"])
        if _filled(u.get("transportation")) and not all(c in u["transportation"] for c in cities):
            return False, f"The transportation in day {i + 1} is invalid city choice."
        for k in ("breakfast", "lunch", "dinner"):
            if _filled(u.get(k)) and not any(c in u[k] for c in cities):
                return False, f"The {k} in day {i + 1} is invalid city choice."
        if _filled(u.get("attraction")):
            for a in u["attraction"].split(";")[:-1]:
                if not any(c in a for c in cities):
                    return False, f"The attraction in day {i + 1} is invalid city choice."
        if _filled(u.get("accommodation")) and cities and cities[-1] not in u["accommodation"]:
            return False, f"The accommodation in day {i + 1} is invalid city choice."
    return True, None


def _in_sandbox(trip, plan, box: Sandbox):
    for i in range(min(trip["days"], len(plan))):
        u = plan[i]
        if _filled(u.get("transportation")):
            v = u["transportation"]
            a, b = from_to(v)
            if a is None:
                a, b = from_to(u["current_city"])
            if "flight number" in v.lower():
                number = v.split("Flight Number: ")[1].split(",")[0] if "Flight Number: " in v else ""
                f = box.flight_by_number(number)
                if not f or a is None or f["OriginCityName"] != before_paren(a) or f["DestCityName"] != before_paren(b):
                    return False, f"The flight number in day {i + 1} is invalid in the sandbox."
            elif "self-driving" in v.lower() or "taxi" in v.lower():
                mode = "self-driving" if "self-driving" in v.lower() else "taxi"
                if a is None or box.ground(before_paren(a), before_paren(b), mode) is None:
                    return False, f"The {mode} in day {i + 1} is invalid in the sandbox."
        for k in ("breakfast", "lunch", "dinner"):
            if _filled(u.get(k)) and box.find("restaurant", *name_city(u[k])) is None:
                return False, f"The {k} in day {i + 1} is invalid in the sandbox."
        if _filled(u.get("attraction")):
            for a in u["attraction"].split(";")[:-1]:
                if box.find("attraction", *name_city(a)) is None:
                    return False, f"The attraction {a} in day {i + 1} is invalid in the sandbox."
        if _filled(u.get("accommodation")) and box.find("hotel", *name_city(u["accommodation"])) is None:
            return False, f"The accommodation in day {i + 1} is invalid in the sandbox."
    return True, None


def _min_nights(trip, plan, box: Sandbox):
    stays = [plan[i].get("accommodation", "") for i in range(min(trip["days"], len(plan)))]
    runs, i = [], 0
    while i < len(stays):
        j = i
        while j < len(stays) and stays[j] == stays[i]:
            j += 1
        runs.append((stays[i], j - i))
        i = j
    for name, count in runs:
        if _filled(name):
            h = box.find("hotel", *name_city(name))
            if h is not None and count < h["minimum nights"]:
                return False, f"The accommodation {name} do not obey the minumum nights rule."
    return True, None


def _complete(trip, plan):
    real = [d for d in plan[:trip["days"]] if d and d.get("current_city") != "You don't need to fill in the information for this or later days."]
    if len(real) != trip["days"]:
        return False, "Invalid Days"
    cities = set()
    for i in range(min(trip["days"], len(plan))):
        cities.update(_day_cities(plan[i]["current_city"]))
    cities.discard(trip["org"])
    if len(cities) != trip["visiting_city_number"]:
        return False, "Invalid City Number"
    filled = 0
    for i in range(min(trip["days"], len(plan))):
        u = plan[i]
        for k in ("transportation", "breakfast", "lunch", "dinner", "attraction", "accommodation"):
            if k not in u:
                return False, f"No {k} Info."
        travel = "from " in u["current_city"] or "to " in u["current_city"]
        if travel and u["transportation"] in ("", "-"):
            return False, f"No transportation in day {i + 1} is not allowed."
        if ("from " not in u["current_city"] and " to " not in u["current_city"]) and u["attraction"] in ("", "-"):
            return False, f"No attaction in day {i + 1} is not allowed."
        if i != trip["days"] - 1 and u["accommodation"] in ("", "-"):
            return False, f"No accommodation in day {i + 1} is not allowed."
        if any(u[k] in ("", "-") for k in ("breakfast", "lunch", "dinner")) and "from " not in u["current_city"]:
            return False, f"No meal in day {i + 1} is not allowed."
        filled += sum(1 for k in u if _filled(u[k]))
    if filled / (6 * trip["days"]) < 0.5:
        return False, "The absent information is more than 50%."
    return True, None


def total_cost(trip: dict, plan: list, box: Sandbox) -> float:
    """The official cost rule: flights per person, self-driving per 5 people, taxis per 4, meals per person, rooms
    by the hotel's maximum occupancy."""
    cost, people = 0.0, trip["people_number"]
    for i in range(min(trip["days"], len(plan))):
        u = plan[i]
        if _filled(u.get("transportation")):
            v = u["transportation"]
            a, b = from_to(v)
            if a is None:
                a, b = from_to(u["current_city"])
            if a is not None:
                if "flight number" in v.lower() and "Flight Number: " in v:
                    f = box.flight_by_number(v.split("Flight Number: ")[1].split(",")[0])
                    cost += f["Price"] * people if f else 0
                elif "self-driving" in v.lower():
                    g = box.ground(before_paren(a), before_paren(b), "self-driving")
                    cost += g["cost"] * math.ceil(people / 5) if g else 0
                elif "taxi" in v.lower():
                    g = box.ground(before_paren(a), before_paren(b), "taxi")
                    cost += g["cost"] * math.ceil(people / 4) if g else 0
        for k in ("breakfast", "lunch", "dinner"):
            if _filled(u.get(k)):
                r = box.find("restaurant", *name_city(u[k]))
                cost += r["Average Cost"] * people if r else 0
        if _filled(u.get("accommodation")):
            h = box.find("hotel", *name_city(u["accommodation"]))
            cost += h["price"] * math.ceil(people / h["maximum occupancy"]) if h else 0
    return cost


RULE_TEXT = {"smoking": "No smoking", "parties": "No parties", "children under 10": "No children under 10",
             "visitors": "No visitors", "pets": "No pets"}
ROOM_TYPE = {"shared room": "Shared room", "private room": "Private room", "entire room": "Entire home/apt"}


def _hard(trip, plan, box: Sandbox) -> dict:
    lc, out = trip["local_constraint"], {}
    hotels = [box.find("hotel", *name_city(plan[i]["accommodation"])) for i in range(min(trip["days"], len(plan)))
              if _filled(plan[i].get("accommodation"))]
    hotels = [h for h in hotels if h is not None]
    if lc.get("house rule") is None:
        out["valid_room_rule"] = (None, None)
    else:
        bad = [h for h in hotels if RULE_TEXT[lc["house rule"]] in str(h.get("house_rules"))]
        out["valid_room_rule"] = (not bad, None if not bad else f"The house rule should be {lc['house rule']}.")
    if lc.get("cuisine"):
        found = set()
        for i in range(min(trip["days"], len(plan))):
            for k in ("breakfast", "lunch", "dinner"):
                if _filled(plan[i].get(k)):
                    name, city = name_city(plan[i][k])
                    if city == trip["org"]:
                        continue
                    r = box.find("restaurant", name, city)
                    if r:
                        found |= {c for c in lc["cuisine"] if c in r["Cuisines"]}
        missing = [c for c in lc["cuisine"] if c not in found]
        out["valid_cuisine"] = (not missing, None if not missing else f"The cuisine {missing[0]} is not satisfied.")
    else:
        out["valid_cuisine"] = (None, None)
    t = lc.get("transportation")
    if t is None:
        out["valid_transportation"] = (None, None)
    else:
        bad = any((t == "no flight" and "Flight" in plan[i]["transportation"]) or
                  (t == "no self-driving" and "Self-driving" in plan[i]["transportation"])
                  for i in range(min(trip["days"], len(plan))) if _filled(plan[i].get("transportation")))
        out["valid_transportation"] = (not bad, None if not bad else f"The transportation should not be {t}.")
    rt = lc.get("room type")
    if rt is None:
        out["valid_room_type"] = (None, None)
    else:
        def ok(h):
            if rt == "not shared room":
                return h["room type"] != "Shared room"
            return h["room type"] == ROOM_TYPE[rt]
        out["valid_room_type"] = (all(ok(h) for h in hotels), None)
    out["valid_cost"] = (bool(total_cost(trip, plan, box) <= trip["budget"]), None)
    return out


def evaluate(trip: dict, plan: list | None) -> dict:
    """TravelPlanner's verdict on one plan: each commonsense constraint, each hard constraint (judged only when the
    plan is complete and inside the sandbox, as the official evaluator does), and the final pass."""
    if not plan:
        return {"delivered": False, "commonsense": None, "hard": None, "commonsense_pass": False, "hard_pass": False,
                "final_pass": False, "cost": None}
    box = Sandbox(trip["ref"])
    try:
        common = {"is_reasonable_visiting_city": _route_ok(trip, plan, box),
                  "is_valid_restaurants": _no_repeat(trip, plan, ("breakfast", "lunch", "dinner")),
                  "is_valid_attractions": _no_repeat(trip, plan, ("attraction",)),
                  "is_valid_accommodation": _min_nights(trip, plan, box),
                  "is_valid_transportation": _transport_ok(trip, plan),
                  "is_valid_information_in_current_city": _in_current_city(trip, plan),
                  "is_valid_information_in_sandbox": _in_sandbox(trip, plan, box),
                  "is_not_absent": _complete(trip, plan)}
    except (KeyError, IndexError, TypeError, AttributeError) as e:      # a plan the evaluator cannot read fails
        return {"delivered": True, "commonsense": {"unreadable": (False, repr(e))}, "hard": None,
                "commonsense_pass": False, "hard_pass": False, "final_pass": False, "cost": None}
    hard = _hard(trip, plan, box) if common["is_not_absent"][0] and common["is_valid_information_in_sandbox"][0] else None
    c_pass = all(v[0] is not False for v in common.values())
    h_pass = hard is not None and all(v[0] is not False for v in hard.values())
    return {"delivered": True, "commonsense": common, "hard": hard, "commonsense_pass": c_pass, "hard_pass": h_pass,
            "final_pass": c_pass and h_pass, "cost": total_cost(trip, plan, box)}


# ------------------------------------------------------------------------------------------ the tools

def tool_text(box: Sandbox, name: str, args: dict) -> str:
    """The compact lines a lookup finds in the trip's tables, without a heading."""
    if name == "search_flights":
        rows = box.flights(args.get("origin", ""), args.get("destination", ""), args.get("date"))
        return "\n".join(f"{f['Flight Number']} | ${f['Price']} per person | departs {f['DepTime']} arrives {f['ArrTime']}"
                         f" | {f['ActualElapsedTime']}" for f in rows) or "no flights on that route and date"
    if name == "ground_route":
        g = box.ground(args.get("origin", ""), args.get("destination", ""), args.get("mode", ""))
        if g is None:
            return "no route for that mode"
        unit = "car (up to 5 people)" if args.get("mode") == "self-driving" else "taxi (up to 4 people)"
        return f"{args.get('mode')} from {args.get('origin')} to {args.get('destination')}: {g['duration']}, " \
               f"{g['distance_km']:,.0f} km, ${g['cost']} per {unit}"
    city = args.get("city", "")
    if name == "search_hotels":
        return "\n".join(f"{h['NAME']} | ${h['price']:.0f} per night | {h['room type']} | up to {h['maximum occupancy']} "
                         f"guests | minimum {h['minimum nights']:.0f} nights | rules: {h['house_rules']}"
                         for h in box.hotels(city)) or f"no hotels in {city}"
    if name == "search_restaurants":
        return "\n".join(f"{r['Name']} | ${r['Average Cost']} per person | {r['Cuisines']} | rating {r['Aggregate Rating']}"
                         for r in box.restaurants(city)) or f"no restaurants in {city}"
    if name == "search_attractions":
        return "\n".join(a["Name"] for a in box.attractions(city)) or f"no attractions in {city}"
    return f"unknown tool {name}"


HEADINGS = {"search_flights": "Flights from {origin} to {destination} on {date}:", "search_hotels": "Hotels in {city}:",
            "search_restaurants": "Restaurants in {city}:", "search_attractions": "Attractions in {city}:"}


def routes_text(box: Sandbox) -> str:
    """The legs the trip's tables hold, each with the date of its flights, and the cities with places to stay."""
    legs = sorted(legs_of({"ref": box.ref}), key=lambda x: x[2] or "")
    return ("The only legs with travel data, in date order (flights fly only on these dates):\n" +
            "\n".join(f"{a} to {b} on {d}" for a, b, d in legs) +
            "\nCities with hotels, restaurants and attractions: " + ", ".join(box.cities))


def hidden_legs_text(box: Sandbox, name: str, args: dict) -> str:
    """The first main run's lookups (decision D26): the cities without their legs or dates, answers without headings."""
    if name == "list_cities":
        return "Cities with travel data on this trip: " + ", ".join(box.cities)
    return tool_text(box, name, args)


def lookup_text(box: Sandbox, name: str, args: dict) -> str:
    """What a lookup tool answers: the same lines the planner's options hold, under the same heading. A place written
    with its state ("Wichita, Kansas") is read as the city alone."""
    if name == "list_routes":
        return routes_text(box)
    args = {k: str(v).split(",")[0].strip() if k in ("origin", "destination", "city") else v for k, v in args.items()}
    body, head = tool_text(box, name, args), HEADINGS.get(name)
    if head is None:
        return body
    return head.format(**{k: args.get(k, "") for k in ("origin", "destination", "date", "city")}) + "\n" + body


def _obj(props: dict, required: list) -> dict:
    """A JSON Schema object; structured outputs need additionalProperties set to false on every object."""
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


S = {"type": "string"}
LOOKUPS = [
    {"name": "list_routes", "description": "The trip's legs, each with the date its flights fly, and the cities with "
                                           "hotels, restaurants and attractions.", "input_schema": _obj({}, [])},
    {"name": "search_flights", "description": "Flights between two cities on one date (YYYY-MM-DD), with price per person.",
     "input_schema": _obj({"origin": S, "destination": S, "date": S}, ["origin", "destination", "date"])},
    {"name": "ground_route", "description": "Self-driving or taxi between two cities: duration, distance and cost.",
     "input_schema": _obj({"origin": S, "destination": S, "mode": {"type": "string", "enum": ["self-driving", "taxi"]}},
                          ["origin", "destination", "mode"])},
    {"name": "search_hotels", "description": "Accommodations in a city: price per night, room type, maximum guests, "
                                             "minimum nights and house rules.",
     "input_schema": _obj({"city": S}, ["city"])},
    {"name": "search_restaurants", "description": "Restaurants in a city: average cost per person and cuisines.",
     "input_schema": _obj({"city": S}, ["city"])},
    {"name": "search_attractions", "description": "Attractions in a city.", "input_schema": _obj({"city": S}, ["city"])},
]
CITIES_ONLY = {"name": "list_cities", "description": "The cities this trip has travel data for.",  # the first run's
               "input_schema": _obj({}, [])}                                                       # (D26)
PLACE = "as 'Name, City' with the name exactly as the lookup lists it, or - for none"
DAY = _obj({"day": {"type": "integer"},
            "city": {"type": "string", "description": "where the day ends: the destination on a travel day"},
            "travel": _obj({"mode": {"type": "string", "enum": ["flight", "self-driving", "taxi", "none"]},
                            "from": S, "to": S, "flight_number": S}, ["mode"]),
            "breakfast": {"type": "string", "description": "a restaurant " + PLACE},
            "lunch": {"type": "string", "description": "a restaurant " + PLACE},
            "dinner": {"type": "string", "description": "a restaurant " + PLACE},
            "attractions": {"type": "array", "items": {"type": "string", "description": "an attraction as 'Name, City'"}},
            "accommodation": {"type": "string", "description": "the hotel for this night " + PLACE.replace("none", "the last day")}},
           ["day", "city", "travel", "breakfast", "lunch", "dinner", "attractions", "accommodation"])
SUBMIT = {"name": "submit_plan", "description": "Submit the finished itinerary, one entry per day.",
          "input_schema": _obj({"days": {"type": "array", "items": DAY}}, ["days"])}

RULES = ("How a trip is costed: a flight costs its price for each traveller; self-driving costs the route's cost for "
         "every car of up to 5 travellers; a taxi costs its cost for every taxi of up to 4; a meal costs the "
         "restaurant's average cost for each traveller; a night costs the hotel's price for every room needed, where "
         "one room holds the hotel's maximum guests. A trip starts at the origin on day 1 and returns there on the last "
         "day, travelling only between the cities that have travel data. Every day that is not a travel day needs "
         "breakfast, lunch, dinner and at least one attraction; every night except the last needs a hotel. No "
         "restaurant or attraction may be used twice. A hotel must be booked for at least its minimum nights in a row. "
         "Self-driving cannot be mixed with flights or taxis on the same trip.")


# ------------------------------------------------------------------------------------------ plans in the evaluator's format

def place(s: str, trip: dict, box: Sandbox, kind: str, here: list[str]) -> tuple[str, str] | None:
    """A 'Name, City' string as (name, city). A missing or unknown city is looked up among the day's cities."""
    s = (s or "").strip()
    if s in ("", "-"):
        return None
    if ", " in s:
        name, city = s.rsplit(", ", 1)
        city = before_paren(city).strip()
        if city in box.cities or city == trip["org"]:
            return name.strip(), city
    for c in here:
        if box.find(kind, s, c):
            return s, c
    return s, here[0] if here else ""


def _here(d: dict) -> list[str]:
    t = d.get("travel") or {}
    return [t.get("to", ""), t.get("from", "")] if t.get("mode", "none") != "none" else [d.get("city", "")]


def to_plan(days: list[dict], trip: dict) -> list[dict]:
    """A structured itinerary as the strings TravelPlanner's evaluator reads; the same formatter serves every design."""
    box, out = Sandbox(trip["ref"]), []
    for d in days:
        t, here = d.get("travel") or {}, _here(d)
        mode, a, b = t.get("mode", "none"), t.get("from", ""), t.get("to", "")
        if mode != "none" and a and b:
            current = f"from {a} to {b}"
            if mode == "flight":
                f = box.flight_by_number(t.get("flight_number", ""))
                trans = (f"Flight Number: {t.get('flight_number', '')}, from {a} to {b}" +
                         (f", Departure Time: {f['DepTime']}, Arrival Time: {f['ArrTime']}" if f else ""))
            else:
                g = box.ground(a, b, mode)
                trans = f"{'Self-driving' if mode == 'self-driving' else 'Taxi'}, from {a} to {b}" + \
                    (f", duration: {g['duration']}, distance: {g['distance_km']:,.0f} km, cost: {g['cost']}" if g else "")
        else:
            current, trans = d.get("city", ""), "-"
        row = {"days": d.get("day"), "current_city": current, "transportation": trans}
        for k in ("breakfast", "lunch", "dinner"):
            pc = place(d.get(k), trip, box, "restaurant", here)
            row[k] = f"{pc[0]}, {pc[1]}" if pc else "-"
        spots = [place(x, trip, box, "attraction", here) for x in d.get("attractions") or []]
        row["attraction"] = "".join(f"{n}, {c};" for n, c in (x for x in spots if x)) or "-"
        pc = place(d.get("accommodation"), trip, box, "hotel", here[:1])
        row["accommodation"] = f"{pc[0]}, {pc[1]}" if pc else "-"
        out.append(row)
    return out


# ------------------------------------------------------------------------------------------ the agent's own reading and checker

ENUM = lambda *v: {"type": "string", "enum": list(v)}  # noqa: E731
PARSE_SCHEMA = _obj({"origin": S, "destination": S, "days": {"type": "integer"},
                     "dates": {"type": "array", "items": S, "description": "every date of the trip, YYYY-MM-DD"},
                     "people": {"type": "integer"}, "budget": {"type": "integer"},
                     "cities_to_visit": {"type": "integer"},
                     "house_rule": ENUM("none", "smoking", "parties", "children under 10", "visitors", "pets"),
                     "room_type": ENUM("none", "shared room", "not shared room", "private room", "entire room"),
                     "cuisines": {"type": "array", "items": S},
                     "transportation": ENUM("none", "no flight", "no self-driving")},
                    ["origin", "destination", "days", "dates", "people", "budget", "cities_to_visit", "house_rule",
                     "room_type", "cuisines", "transportation"])
PARSE = ("Read this travel request and fill every field exactly as the request states it. Use none for a rule the "
         "request does not state, and an empty list when no cuisine is named. A house rule is something the "
         "travellers need the hotel to allow.")


def parse_request(client, trip: dict, run: str) -> dict:
    """The agent's reading of the request: the only source of constraints its checker uses."""
    r = client.create({"model": config.HAIKU, "max_tokens": 1024, "system": PARSE,
                       "messages": [{"role": "user", "content": trip["query"]}],
                       "thinking": {"type": "disabled"}, "output_config": {"effort": "low", "format": {
                           "type": "json_schema", "schema": PARSE_SCHEMA}}}, role="parse", run=run)
    p = r.json() or {}
    p["_cost"] = r.list_cost
    return p


def _found(kind: str, s: str, trip: dict, box: Sandbox, here: list[str]):
    pc = place(s, trip, box, kind, here)
    return (pc, box.find(kind, pc[0], pc[1])) if pc else (None, None)


def day_cost(d: dict, trip: dict, people: int, box: Sandbox) -> float:
    """What one structured day costs under the trip rules, from the tables (zero for anything not found)."""
    cost, t, here = 0.0, d.get("travel") or {}, _here(d)
    if t.get("mode") == "flight":
        f = box.flight_by_number(t.get("flight_number", ""))
        cost += f["Price"] * people if f else 0
    elif t.get("mode") in ("self-driving", "taxi"):
        g = box.ground(t.get("from", ""), t.get("to", ""), t["mode"])
        cost += g["cost"] * math.ceil(people / (5 if t["mode"] == "self-driving" else 4)) if g else 0
    for k in ("breakfast", "lunch", "dinner"):
        r = _found("restaurant", d.get(k), trip, box, here)[1]
        cost += r["Average Cost"] * people if r else 0
    h = _found("hotel", d.get("accommodation"), trip, box, here[:1])[1]
    cost += h["price"] * math.ceil(people / h["maximum occupancy"]) if h else 0
    return cost


def check_days(days: list[dict], p: dict, trip: dict, final: bool = True) -> list[str]:
    """The agent's own checker: problems with a structured plan, judged against the agent's parse of the request and
    the trip's tables. With final False it checks a plan still being built, day by day."""
    box, problems = Sandbox(trip["ref"]), []
    people, prev_city, modes, used_r, used_a, have = max(1, int(p.get("people") or 1)), p.get("origin"), [], set(), set(), set()
    dates = p.get("dates") or []
    for i, d in enumerate(days):
        n, t, here = d.get("day", i + 1), d.get("travel") or {}, _here(d)
        mode = t.get("mode", "none")
        if mode != "none":
            modes.append(mode)
            if t.get("from") != prev_city:
                problems.append(f"day {n}: travel starts from {t.get('from')}, but the traveller is in {prev_city}")
            date = dates[i] if i < len(dates) else None
            if mode == "flight":
                f = box.flight_by_number(t.get("flight_number", ""))
                if f is None or f["OriginCityName"] != t.get("from") or f["DestCityName"] != t.get("to") or \
                        (date and f["FlightDate"] != date):
                    problems.append(f"day {n}: flight {t.get('flight_number')} does not fly {t.get('from')} to "
                                    f"{t.get('to')} on {date}")
            elif box.ground(t.get("from", ""), t.get("to", ""), mode) is None:
                problems.append(f"day {n}: no {mode} route from {t.get('from')} to {t.get('to')}")
            prev_city = t.get("to")
        elif d.get("city") != prev_city:
            problems.append(f"day {n}: the plan says {d.get('city')}, but the traveller is in {prev_city}")
        for k in ("breakfast", "lunch", "dinner"):
            pc, r = _found("restaurant", d.get(k), trip, box, here)
            if pc is None:
                if mode == "none":
                    problems.append(f"day {n}: {k} is missing")
                continue
            if r is None or pc[1] not in here:
                problems.append(f"day {n}: {k} {pc[0]!r} is not a restaurant in {' or '.join(x for x in here if x)}")
            elif pc[1] != p.get("origin"):
                have |= {c for c in p.get("cuisines") or [] if c and c in r["Cuisines"]}
            if pc in used_r:
                problems.append(f"day {n}: {k} {pc[0]!r} was already used")
            used_r.add(pc)
        spots = [x for x in (place(s, trip, box, "attraction", here) for s in d.get("attractions") or []) if x]
        if mode == "none" and not spots:
            problems.append(f"day {n}: no attraction")
        for pc in spots:
            if pc[1] not in here or box.find("attraction", pc[0], pc[1]) is None:
                problems.append(f"day {n}: attraction {pc[0]!r} is not in {' or '.join(x for x in here if x)}")
            if pc in used_a:
                problems.append(f"day {n}: attraction {pc[0]!r} was already used")
            used_a.add(pc)
        pc, h = _found("hotel", d.get("accommodation"), trip, box, here[:1])
        if pc is None:
            if not (final and i == len(days) - 1):
                problems.append(f"day {n}: no hotel for the night")
            continue
        if h is None or pc[1] != here[0]:
            problems.append(f"day {n}: hotel {pc[0]!r} is not in {here[0]}")
            continue
        rule, rt = p.get("house_rule", "none"), p.get("room_type", "none")
        if rule != "none" and RULE_TEXT[rule] in str(h.get("house_rules")):
            problems.append(f"day {n}: hotel {pc[0]!r} does not allow {rule}")
        if rt != "none" and ((rt == "not shared room" and h["room type"] == "Shared room") or
                             (rt != "not shared room" and h["room type"] != ROOM_TYPE[rt])):
            problems.append(f"day {n}: hotel {pc[0]!r} is a {h['room type']}, the request asks for a {rt}")
    stays = [(d.get("accommodation") or "-").strip() for d in days]
    i = 0
    while i < len(stays):
        j = i
        while j < len(stays) and stays[j] == stays[i]:
            j += 1
        h = _found("hotel", stays[i], trip, box, _here(days[i])[:1])[1]
        if h and (final or j < len(stays)) and j - i < h["minimum nights"]:
            problems.append(f"hotel {stays[i]!r} needs at least {h['minimum nights']:.0f} nights in a row, "
                            f"the plan has {j - i}")
        i = j
    if "self-driving" in modes and ({"flight", "taxi"} & set(modes)):
        problems.append("self-driving is mixed with flights or taxis")
    tr = p.get("transportation", "none")
    if (tr == "no flight" and "flight" in modes) or (tr == "no self-driving" and "self-driving" in modes):
        problems.append(f"the request says {tr}")
    total = sum(day_cost(d, trip, people, box) for d in days)
    if total > (p.get("budget") or 0):
        problems.append(f"the plan costs ${total:,.0f}, over the budget of ${p.get('budget', 0):,}")
    if final:
        if len(days) != p.get("days"):
            problems.append(f"the plan has {len(days)} days, the request {p.get('days')}")
        if prev_city != p.get("origin"):
            problems.append(f"the trip ends in {prev_city}, not back in {p.get('origin')}")
        missing = [c for c in p.get("cuisines") or [] if c and c not in have]
        if missing:
            problems.append(f"no meal serves {', '.join(missing)}")
    return problems


# ------------------------------------------------------------------------------------------ the free check

def legs_of(trip: dict) -> list[tuple[str, str, str | None]]:
    """The trip's legs as its tables give them: (from, to, date of the flight entry, if any)."""
    legs = []
    for k in trip["ref"]:
        m = re.match(r"Flight from (.+) to (.+) on (\d{4}-\d{2}-\d{2})$", k)
        if m:
            legs.append(m.groups())
    return legs


def lower_bound(trip: dict) -> dict:
    """The cheapest trip that obeys the request's rules: legs by the cheapest allowed modes (self-driving for every
    leg or for none), each stay at the cheapest hotel that allows the house rule, has the room type and takes that
    many nights, and three meals on every day that is not a travel day at the cheapest distinct restaurants."""
    box, people, lc = Sandbox(trip["ref"]), trip["people_number"], trip["local_constraint"]
    legs = legs_of(trip)
    no_fly, no_drive = lc.get("transportation") == "no flight", lc.get("transportation") == "no self-driving"
    drive, other = 0.0, 0.0
    for a, b, date in legs:
        g = box.ground(a, b, "self-driving")
        drive = drive + g["cost"] * math.ceil(people / 5) if (g and drive is not None) else None
        options = [] if no_fly else [f["Price"] * people for f in box.flights(a, b, date)]
        t = box.ground(a, b, "taxi")
        options += [t["cost"] * math.ceil(people / 4)] if t else []
        other = other + min(options) if (options and other is not None) else None
    choices = [x for x in (None if no_drive else drive, other) if x is not None]
    transport = min(choices) if choices else float("inf")
    move = {date: b for a, b, date in legs}
    city, nights = None, {}
    for i, date in enumerate(trip["date"]):
        city = move.get(date, city)
        if i < len(trip["date"]) - 1 and city:
            nights[city] = nights.get(city, 0) + 1
    rule, room = lc.get("house rule"), lc.get("room type")
    lodging = 0.0
    for c, n in nights.items():
        ok = [h for h in box.hotels(c) if h["minimum nights"] <= n
              and not (rule and RULE_TEXT[rule] in str(h.get("house_rules")))
              and not (room == "not shared room" and h["room type"] == "Shared room")
              and not (room and room != "not shared room" and h["room type"] != ROOM_TYPE[room])]
        lodging += min(h["price"] * math.ceil(people / h["maximum occupancy"]) for h in ok) * n if ok else float("inf")
    per_city, city = {}, None
    for date in trip["date"]:
        city = move.get(date, city)
        if date not in move and city:
            per_city[city] = per_city.get(city, 0) + 3
    meals = sum(sum(sorted(r["Average Cost"] for r in box.restaurants(c))[:n]) * people for c, n in per_city.items())
    total = transport + lodging + meals
    return {"lower_bound": total, "budget": trip["budget"], "share": total / trip["budget"],
            "transport": transport, "lodging": lodging, "meals": meals}


# ------------------------------------------------------------------------------------------ checks on the checker

def truth_parse(trip: dict) -> dict:
    """The request's rules as the dataset records them, in the parse's fields: the answer key for the agent's own
    reading of the request. It only measures that reading and the checker; no design ever sees it."""
    lc = trip["local_constraint"]
    return {"origin": trip["org"], "destination": trip["dest"], "days": trip["days"], "dates": trip["date"],
            "people": trip["people_number"], "budget": trip["budget"], "cities_to_visit": trip["visiting_city_number"],
            "house_rule": lc.get("house rule") or "none", "room_type": lc.get("room type") or "none",
            "cuisines": lc.get("cuisine") or [], "transportation": lc.get("transportation") or "none"}


def days_from_plan(plan: list, trip: dict) -> list[dict]:
    """An itinerary in the evaluator's strings, read back into the structured days the agents submit."""
    def place_of(s):
        return "{}, {}".format(*name_city(s)) if _filled(s) else "-"
    out = []
    for i, row in enumerate(plan[:trip["days"]]):
        cur, trans = row.get("current_city", ""), row.get("transportation", "-")
        a, b = from_to(cur) if "from" in cur else (None, None)
        travel = {"mode": "none"}
        if a and _filled(trans):
            mode = "flight" if "Flight Number" in trans else "self-driving" if "self-driving" in trans.lower() else "taxi"
            travel = {"mode": mode, "from": before_paren(a).strip(), "to": before_paren(b).strip()}
            if mode == "flight":
                travel["flight_number"] = trans.split("Flight Number: ")[1].split(",")[0]
        out.append({"day": i + 1, "city": travel.get("to") or before_paren(cur).strip(), "travel": travel,
                    **{k: place_of(row.get(k)) for k in ("breakfast", "lunch", "dinner", "accommodation")},
                    "attractions": [place_of(x) for x in str(row.get("attraction", "")).split(";") if _filled(x.strip())]})
    return out


# ------------------------------------------------------------------------------------------ design 1 and 2: step by step

STEP = ("You plan trips. Look up real options with the tools, then call submit_plan once with the full itinerary, one "
        "entry per day. " + RULES)
MAX_TURNS, MAX_CHECKS, MAX_TOKENS = 40, 3, 16000
CACHING = {"type": "ephemeral"}


def _usage(replies) -> dict:
    u = [r.usage for r in replies]
    prompts = [x.get("input_tokens", 0) + x.get("cache_read_input_tokens", 0) + x.get("cache_creation_input_tokens", 0)
               for x in u]
    return {"requests": len(replies), "input_tokens": sum(prompts), "largest_prompt": max(prompts, default=0),
            "output_tokens": sum(x.get("output_tokens", 0) for x in u), "cost": sum(r.list_cost for r in replies),
            "seconds": round(sum(r.latency_s for r in replies), 2)}


def step_by_step(client, trip: dict, run: str, parse: dict | None = None, hidden_legs: bool = False) -> dict:
    """ReAct: look things up and decide as it goes, then submit. With a parse, the same agent gets the checker: each
    submission is checked against the parse, and the problems come back as the tool's answer, at most 3 times.
    hidden_legs replays the first main run's lookups, which named the cities without their legs (decision D26)."""
    box = Sandbox(trip["ref"])
    tools, answer = ([CITIES_ONLY] + LOOKUPS[1:], hidden_legs_text) if hidden_legs else (LOOKUPS, lookup_text)
    msgs = [{"role": "user", "content": trip["query"]}]
    replies, lookups, checks, days, stop, calls = [], 0, [], None, "max_turns", []
    role = "react_checker" if parse else "react"
    for _ in range(MAX_TURNS):
        r = client.create({"model": config.HAIKU, "max_tokens": MAX_TOKENS, "system": STEP, "messages": list(msgs),
                           "tools": tools + [SUBMIT], "output_config": {"effort": "medium"},
                           "cache_control": CACHING}, role=role, run=run)
        replies.append(r)
        msgs.append({"role": "assistant", "content": r.content})
        if r.stop_reason != "tool_use":
            stop = r.stop_reason or "end_turn"
            break
        results, done = [], False
        for c in r.tool_calls:
            if c["name"] != "submit_plan":
                lookups += 1
                text = answer(box, c["name"], c["arguments"])
                calls.append((c["name"], text.splitlines()[-1].startswith("no ")))   # (tool, found nothing)
                results.append({"type": "tool_result", "tool_use_id": c["id"], "content": text})
                continue
            days = c["arguments"].get("days") or []
            if parse is not None and len(checks) < MAX_CHECKS:
                problems = check_days(days, parse, trip)
                checks.append(problems)
                if problems:
                    results.append({"type": "tool_result", "tool_use_id": c["id"], "is_error": True,
                                    "content": "The plan breaks the request; fix these and submit again:\n- " +
                                               "\n- ".join(problems)})
                    continue
            done = True
        if done:
            stop = "submitted"
            break
        msgs.append({"role": "user", "content": results})
    return {"days": days, "stop": stop, "lookups": lookups, "lookup_calls": calls, "checks": checks,
            "last_text": replies[-1].text if replies else "", **_usage(replies)}


# ------------------------------------------------------------------------------------------ design 3: plan, then execute

LEG = _obj({"day": {"type": "integer"}, "mode": {"type": "string", "enum": ["flight", "self-driving", "taxi"]},
            "from": S, "to": S, "flight_number": S}, ["day", "mode", "from", "to"])
STAY = _obj({"city": S, "first_night": {"type": "integer", "description": "the day number of the first night"},
             "nights": {"type": "integer"}, "hotel": {"type": "string", "description": "as 'Name, City'"}},
            ["city", "first_night", "nights", "hotel"])
PLAN_SCHEMA = _obj({"legs": {"type": "array", "items": LEG}, "stays": {"type": "array", "items": STAY},
                    "ledger": _obj({"transport": {"type": "integer"}, "lodging": {"type": "integer"},
                                    "meals": {"type": "integer"}}, ["transport", "lodging", "meals"]),
                    "reasoning": S},
                   ["legs", "stays", "ledger", "reasoning"])
PLANNER = ("You are the planner of a trip. Before anyone books anything, write the whole plan: the travel on each "
           "travel day, one hotel for each stay, and a budget ledger with the money set aside for transport, lodging "
           "and meals, which together must not exceed the budget. Choose from the options listed, which are the only "
           "ones that exist. " + RULES)
DAY_SCHEMA = _obj({"breakfast": S, "lunch": S, "dinner": S, "attractions": {"type": "array", "items": S}},
                  ["breakfast", "lunch", "dinner", "attractions"])
EXECUTOR = ("You fill one day of a trip that is already planned: its meals and attractions. Write each as 'Name, City' "
            "exactly as listed, or - for a meal you skip. A day that is not a travel day needs all three meals and at "
            "least one attraction; on a travel day, meals are optional. Never reuse a restaurant or attraction from "
            "an earlier day, and keep the day's meals within the amount given for all travellers.")
MAX_REPAIRS = 2


def options_text(trip: dict) -> str:
    """Everything the planner may choose from: every leg's flights and ground routes, every city's hotels and the
    price range of its meals. Gathered by code from the same lookups the other designs call."""
    box, lines = Sandbox(trip["ref"]), []
    for a, b, date in legs_of(trip):
        lines.append(f"Leg {a} to {b} on {date}:")
        lines.append(tool_text(box, "search_flights", {"origin": a, "destination": b, "date": date}))
        for mode in ("self-driving", "taxi"):
            lines.append(tool_text(box, "ground_route", {"origin": a, "destination": b, "mode": mode}))
    for c in box.cities:
        lines.append("\n" + lookup_text(box, "search_hotels", {"city": c}))
        costs = sorted(r["Average Cost"] for r in box.restaurants(c))
        if costs:
            lines.append(f"Restaurants in {c}: {len(costs)}, from ${costs[0]} to ${costs[-1]} per person, "
                         f"median ${costs[len(costs) // 2]}")
    return "\n".join(lines)


def skeleton_days(plan: dict, trip: dict, p: dict) -> list[dict]:
    """The planned days with travel and hotels filled and meals still empty."""
    legs = {int(x.get("day", 0)): x for x in plan.get("legs") or []}
    nights = {}
    for s in plan.get("stays") or []:
        for k in range(int(s.get("first_night", 0)), int(s.get("first_night", 0)) + int(s.get("nights", 0))):
            nights[k] = s.get("hotel", "-")
    days, city = [], p.get("origin")
    for n in range(1, int(p.get("days") or trip["days"]) + 1):
        leg = legs.get(n)
        travel = {"mode": leg.get("mode"), "from": leg.get("from"), "to": leg.get("to"),
                  "flight_number": leg.get("flight_number", "")} if leg else {"mode": "none"}
        city = leg.get("to") if leg else city
        days.append({"day": n, "city": city, "travel": travel, "breakfast": "-", "lunch": "-", "dinner": "-",
                     "attractions": [], "accommodation": nights.get(n, "-")})
    return days


def skeleton_problems(plan: dict, trip: dict, p: dict) -> list[str]:
    """The checker on the plan before any day is filled: routes, hotels, rules, nights, and the ledger."""
    days = skeleton_days(plan, trip, p)
    box, people = Sandbox(trip["ref"]), max(1, int(p.get("people") or 1))
    probs = [x for x in check_days(days, p, trip) if not any(w in x for w in ("is missing", "no attraction",
                                                                             "no meal serves", "over the budget"))]
    ledger = plan.get("ledger") or {}
    spent = {"transport": 0.0, "lodging": 0.0}
    for d in days:
        t = d["travel"]
        if t["mode"] != "none":
            spent["transport"] += day_cost({"travel": t}, trip, people, box)
        spent["lodging"] += day_cost({"travel": {"mode": "none"}, "city": d["city"],
                                      "accommodation": d["accommodation"]}, trip, people, box)
    for k in ("transport", "lodging"):
        if spent[k] > ledger.get(k, 0):
            probs.append(f"the {k} chosen costs ${spent[k]:,.0f}, more than the ${ledger.get(k, 0):,} set aside")
    if sum(int(ledger.get(k, 0)) for k in ("transport", "lodging", "meals")) > (p.get("budget") or 0):
        probs.append(f"the ledger sets aside more than the budget of ${p.get('budget', 0):,}")
    return probs


def _json_call(client, system: str, user: str, schema: dict, role: str, run: str, draw: int = 0):
    r = client.create({"model": config.HAIKU, "max_tokens": MAX_TOKENS, "system": system,
                       "messages": [{"role": "user", "content": user}],
                       "output_config": {"effort": "medium", "format": {"type": "json_schema", "schema": schema}}},
                      role=role, run=run, draw=draw)
    return r, (r.json() or {})


def plan_and_execute(client, trip: dict, run: str, p: dict) -> dict:
    """Plan the whole trip with a ledger, check the plan, execute it one day at a time with a check after each day,
    and send back only the part that broke."""
    box, people = Sandbox(trip["ref"]), max(1, int(p.get("people") or 1))
    replies, events = [], []
    request = f"The request: {trip['query']}\n\nThe options:\n{options_text(trip)}"
    r, plan = _json_call(client, PLANNER, request, PLAN_SCHEMA, "planner", run)
    replies.append(r)
    for k in range(MAX_REPAIRS):
        probs = skeleton_problems(plan, trip, p)
        events.append(("plan", len(probs)))
        if not probs:
            break
        r, plan = _json_call(client, PLANNER, request + "\n\nYour plan was:\n" + json.dumps(plan) +
                             "\n\nThe checker found these problems; fix only these and keep the rest:\n- " +
                             "\n- ".join(probs), PLAN_SCHEMA, "planner", run, draw=k + 1)
        replies.append(r)
    days = skeleton_days(plan, trip, p)
    meal_left = float((plan.get("ledger") or {}).get("meals", 0))
    meals_left = sum(3 if d["travel"]["mode"] == "none" else 1 for d in days)
    used_r, used_a = [], []
    for i, d in enumerate(days):
        here = _here(d)
        share = meal_left / max(1, meals_left) * (3 if d["travel"]["mode"] == "none" else 1)
        options = "\n".join(lookup_text(box, "search_restaurants", {"city": c}) + "\n\n" +
                            lookup_text(box, "search_attractions", {"city": c}) for c in here if c in box.cities)
        brief = (f"Day {d['day']} of {len(days)}, {'travelling ' + d['travel']['from'] + ' to ' + d['travel']['to'] if d['travel']['mode'] != 'none' else 'in ' + d['city']}. "
                 f"{people} travellers. Spend at most ${share:,.0f} on this day's meals for everyone. "
                 f"Cuisines the trip must include somewhere: {', '.join(p.get('cuisines') or []) or 'none'}.\n"
                 f"Already used, do not repeat: {'; '.join(used_r + used_a) or 'nothing yet'}.\n\n{options}")
        filled, note = None, ""
        for k in range(MAX_REPAIRS + 1):
            r, filled = _json_call(client, EXECUTOR, brief + note, DAY_SCHEMA, "executor", run, draw=k)
            replies.append(r)
            trial = dict(d, **{x: filled.get(x, "-") for x in ("breakfast", "lunch", "dinner")},
                         attractions=filled.get("attractions") or [])
            probs = [x for x in check_days(days[:i] + [trial], p, trip, final=i == len(days) - 1)
                     if x.startswith(f"day {d['day']}:")]
            spend = day_cost(dict(trial, accommodation="-", travel={"mode": "none"}), trip, people, box)
            if spend > share * 1.15:
                probs.append(f"day {d['day']}: the meals cost ${spend:,.0f}, more than the ${share:,.0f} allowed")
            events.append((f"day {d['day']}", len(probs)))
            if not probs:
                break
            note = "\n\nYour last answer had these problems; fix them:\n- " + "\n- ".join(probs)
        days[i] = trial
        meal_left -= day_cost(dict(trial, accommodation="-", travel={"mode": "none"}), trip, people, box)
        meals_left -= 3 if d["travel"]["mode"] == "none" else 1
        used_r += [x for x in (trial["breakfast"], trial["lunch"], trial["dinner"]) if x and x.strip() != "-"]
        used_a += list(trial["attractions"])
    final = check_days(days, p, trip)
    events.append(("final", len(final)))
    return {"days": days, "plan": plan, "events": events, "final_problems": final, "stop": "executed",
            **_usage(replies)}


# ------------------------------------------------------------------------------------------ one trip, every design

DESIGNS = ("react", "react_checker", "plan_execute")


def run_trip(client, trip: dict, design: str, run: str, hidden_legs: bool = False) -> dict:
    p = parse_request(client, trip, run) if design != "react" else None
    if design == "plan_execute":
        out = plan_and_execute(client, trip, run, p)
    else:
        out = step_by_step(client, trip, run, parse=p, hidden_legs=hidden_legs)
    verdict = evaluate(trip, to_plan(out["days"], trip) if out["days"] else None)
    mine = check_days(out["days"], p, trip) if (p and out["days"]) else None
    return {**out, "parse": p, "verdict": verdict, "checker_problems": mine,
            "cost_total": out["cost"] + (p.get("_cost", 0) if p else 0)}
