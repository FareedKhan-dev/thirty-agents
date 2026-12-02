"""Chapter 10: formalize then solve, for what-if questions whose answers need an optimizer, not arithmetic.

A planner asks what happens to a supply chain if demand grows, a supplier delivers half, or a route closes. The
answer is the new optimal plan, and an optimal plan is found by search, not by reasoning about the old one. The agent
here never computes the answer: it writes the question as a small edit to the model, a solver re-solves it exactly,
and the model explains what changed.

The questions and the model are OptiGuide's coffee supply chain (Li and others, 2023; microsoft/OptiGuide, MIT,
commit 3da334a4). Its README prohibits scraping the repository to train models; we use the questions to evaluate
only. The model, written for Gurobi, is ported to SciPy's HiGHS solver here; the gold edits, stored as Gurobi code,
are read as text and translated by template, never run.
"""

from __future__ import annotations

import collections
import json
import math
import random
import re

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .. import config, fetch, sandbox

CHAPTER = "ch10"
REV = "3da334a48c68af9f82035d6dece9e952a46626a9"
BASE = f"https://raw.githubusercontent.com/microsoft/OptiGuide/{REV}/what-if/"
LICENSE = "MIT"
NOTICE = "OptiGuide's README prohibits scraping the repository to train models; these questions evaluate only."
DRAW = {"demand-increase": 5, "demand-increase-light": 5, "supplier-roastery-shipping": 6,
        "exclusive-roastery-cafe": 4, "incompatible-roastery-cafes": 4, "supply-roastery": 3, "supplier-capacity": 3}


# ------------------------------------------------------------------------------------------ the model

def base_data() -> dict:
    """The coffee chain's numbers, as OptiGuide's model sets them, under its own names."""
    return {
        "capacity_in_supplier": {"supplier1": 150, "supplier2": 50, "supplier3": 100},
        "shipping_cost_from_supplier_to_roastery": {
            ("supplier1", "roastery1"): 5, ("supplier1", "roastery2"): 4, ("supplier2", "roastery1"): 6,
            ("supplier2", "roastery2"): 3, ("supplier3", "roastery1"): 2, ("supplier3", "roastery2"): 7},
        "roasting_cost_light": {"roastery1": 3, "roastery2": 5},
        "roasting_cost_dark": {"roastery1": 5, "roastery2": 6},
        "shipping_cost_from_roastery_to_cafe": {
            ("roastery1", "cafe1"): 5, ("roastery1", "cafe2"): 3, ("roastery1", "cafe3"): 6,
            ("roastery2", "cafe1"): 4, ("roastery2", "cafe2"): 5, ("roastery2", "cafe3"): 2},
        "light_coffee_needed_for_cafe": {"cafe1": 20, "cafe2": 30, "cafe3": 40},
        "dark_coffee_needed_for_cafe": {"cafe1": 20, "cafe2": 20, "cafe3": 100},
    }


def solve(data: dict, closed=(), extra=()) -> dict:
    """The cheapest whole-unit flows for `data`: beans from suppliers to roasteries (x), light and dark roast from
    roasteries to cafes (y_light, y_dark). `closed` lists variables held at zero, such as ("x", ("supplier2",
    "roastery2")); `extra` lists more constraints as (coefficients by variable, lower bound, upper bound)."""
    ship_in, ship_out = data["shipping_cost_from_supplier_to_roastery"], data["shipping_cost_from_roastery_to_cafe"]
    names = [("x", k) for k in ship_in] + [("y_light", k) for k in ship_out] + [("y_dark", k) for k in ship_out]
    col = {v: i for i, v in enumerate(names)}
    cost = [ship_in[k] if kind == "x" else ship_out[k] + data[f"roasting_cost_{kind[2:]}"][k[0]] for kind, k in names]
    rows, lower, upper = [], [], []

    def add(coefs: dict, lo: float, hi: float) -> None:
        row = np.zeros(len(names))
        for v, a in coefs.items():
            row[col[v]] += a
        rows.append(row)
        lower.append(lo)
        upper.append(hi)

    for r in sorted({r for _, r in ship_in}):                       # beans in = coffee out, at every roastery
        add({**{("x", k): 1 for k in ship_in if k[1] == r},
             **{(kind, k): -1 for kind in ("y_light", "y_dark") for k in ship_out if k[0] == r}}, 0, 0)
    for s, cap in data["capacity_in_supplier"].items():               # no supplier ships more than it has
        add({("x", k): 1 for k in ship_in if k[0] == s}, -math.inf, cap)
    for kind, need in (("y_light", data["light_coffee_needed_for_cafe"]), ("y_dark", data["dark_coffee_needed_for_cafe"])):
        for c, n in need.items():                                     # every cafe gets at least what it needs
            add({(kind, k): 1 for k in ship_out if k[1] == c}, n, math.inf)
    for coefs, lo, hi in extra:
        add(coefs, lo, hi)
    top = [0 if v in set(closed) else math.inf for v in names]
    res = milp(np.array(cost, dtype=float), constraints=LinearConstraint(np.array(rows), lower, upper),
               integrality=np.ones(len(names)), bounds=Bounds(np.zeros(len(names)), np.array(top)))
    if res.status == 0:
        flows = {f"{kind}[{k[0]},{k[1]}]": int(round(v)) for (kind, k), v in zip(names, res.x) if round(v)}
        return {"status": "optimal", "cost": round(float(res.fun), 6), "flows": flows}
    if res.status == 2:
        return {"status": "infeasible", "cost": None, "flows": {}}
    return {"status": f"solver status {res.status}", "cost": None, "flows": {}}


# ------------------------------------------------------------------------------------------ the edit language

SUPPLIERS, ROASTERIES, CAFES = ("supplier1", "supplier2", "supplier3"), ("roastery1", "roastery2"), ("cafe1", "cafe2", "cafe3")
ROASTS = ("light", "dark", "both")


def apply_ops(ops: list[dict]) -> tuple[dict, set, list[str]]:
    """Apply a list of edit operations to a fresh copy of the data. Returns the data, the closed variables and the
    problems found; any problem means nothing should be solved."""
    data, closed, problems = base_data(), set(), []
    need = {"light": data["light_coffee_needed_for_cafe"], "dark": data["dark_coffee_needed_for_cafe"]}

    def check(op, field, allowed):
        if op.get(field) not in allowed:
            problems.append(f"{op.get('op')}: {field} must be one of {', '.join(allowed)}, not {op.get(field)!r}")
            return False
        return True

    def number(op, field):
        v = op.get(field)
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v < 0:
            problems.append(f"{op.get('op')}: {field} must be a number of at least 0, not {v!r}")
            return None
        return v

    for op in ops:
        kind = op.get("op")
        if kind in ("scale_demand", "set_demand"):
            if check(op, "cafe", CAFES) & check(op, "roast", ROASTS if kind == "scale_demand" else ROASTS[:2]):
                v = number(op, "factor" if kind == "scale_demand" else "value")
                for roast in (("light", "dark") if op["roast"] == "both" else (op["roast"],)):
                    if v is not None:
                        need[roast][op["cafe"]] = need[roast][op["cafe"]] * v if kind == "scale_demand" else v
        elif kind in ("scale_capacity", "set_capacity"):
            if check(op, "supplier", SUPPLIERS):
                v = number(op, "factor" if kind == "scale_capacity" else "value")
                if v is not None:
                    cap = data["capacity_in_supplier"]
                    cap[op["supplier"]] = cap[op["supplier"]] * v if kind == "scale_capacity" else v
        elif kind == "set_supply_cost":
            if check(op, "supplier", SUPPLIERS) & check(op, "roastery", ROASTERIES):
                v = number(op, "value")
                if v is not None:
                    data["shipping_cost_from_supplier_to_roastery"][(op["supplier"], op["roastery"])] = v
        elif kind == "set_delivery_cost":
            if check(op, "roastery", ROASTERIES) & check(op, "cafe", CAFES):
                v = number(op, "value")
                if v is not None:
                    data["shipping_cost_from_roastery_to_cafe"][(op["roastery"], op["cafe"])] = v
        elif kind == "set_roasting_cost":
            if check(op, "roastery", ROASTERIES) & check(op, "roast", ROASTS[:2]):
                v = number(op, "value")
                if v is not None:
                    data[f"roasting_cost_{op['roast']}"][op["roastery"]] = v
        elif kind == "close_supply":
            if check(op, "supplier", SUPPLIERS) & check(op, "roastery", ROASTERIES):
                closed.add(("x", (op["supplier"], op["roastery"])))
        elif kind == "close_delivery":
            if check(op, "roastery", ROASTERIES) & check(op, "cafe", CAFES):
                closed |= {("y_light", (op["roastery"], op["cafe"])), ("y_dark", (op["roastery"], op["cafe"]))}
        else:
            problems.append(f"unknown operation {kind!r}")
    return data, closed, problems


# ------------------------------------------------------------------------------------------ the gold edits, read as text

def _num(s: str) -> float:
    return float(s) if "." in s else int(s)


def gold_ops(q: dict) -> list[dict]:
    """A question's gold Gurobi code, read as text and translated into edit operations. The code is rebuilt from
    the parsed values and must match the original exactly, so no edit is guessed."""
    t, data, cons = q["TYPE"], q.get("DATA CODE") or "", q.get("CONSTRAINT CODE") or ""
    if t in ("demand-increase", "demand-increase-light"):
        m = re.match(r'light_coffee_needed_for_cafe\["(\w+)"\] = .* \* \(1 \+ (\d+(?:\.\d+)?)/100\)', data)
        c, n = m.group(1), m.group(2)
        roasts = ("light", "dark") if t == "demand-increase" else ("light",)
        rebuilt = "\n".join(f'{r}_coffee_needed_for_cafe["{c}"] = {r}_coffee_needed_for_cafe["{c}"] * (1 + {n}/100)'
                            for r in roasts)
        ops = [{"op": "scale_demand", "cafe": c, "roast": "both" if t == "demand-increase" else "light",
                "factor": 1 + _num(n) / 100}]
    elif t == "supplier-roastery-shipping":
        m = re.match(r'shipping_cost_from_supplier_to_roastery\["(\w+)","(\w+)"\] = (\d+(?:\.\d+)?)$', data)
        s, r, v = m.groups()
        rebuilt = f'shipping_cost_from_supplier_to_roastery["{s}","{r}"] = {v}'
        ops = [{"op": "set_supply_cost", "supplier": s, "roastery": r, "value": _num(v)}]
    elif t == "supplier-capacity":
        m = re.match(r'capacity_in_supplier\["(\w+)"\] = capacity_in_supplier\["\w+"\]/(\d+)$', data)
        s, d = m.groups()
        rebuilt = f'capacity_in_supplier["{s}"] = capacity_in_supplier["{s}"]/{d}'
        ops = [{"op": "scale_capacity", "supplier": s, "factor": 1 / int(d)}]
    elif t == "supply-roastery":
        m = re.match(r'm\.addConstr\(x\["(\w+)","(\w+)"\] == 0, "_"\)$', cons)
        s, r = m.groups()
        rebuilt = f'm.addConstr(x["{s}","{r}"] == 0, "_")'
        ops = [{"op": "close_supply", "supplier": s, "roastery": r}]
    elif t in ("incompatible-roastery-cafes", "exclusive-roastery-cafe"):
        m = re.search(r'if c != "(\w+)":\n\t\tm\.addConstr\(y_light\["(\w+)", c\]', cons)
        c, r = m.groups()
        rebuilt = (f'for c in cafes:\n\tif c != "{c}":\n\t\tm.addConstr(y_light["{r}", c] == 0, "_")\n'
                   f'\t\tm.addConstr(y_dark["{r}", c] == 0, "_")')
        ops = [{"op": "close_delivery", "roastery": r, "cafe": x} for x in CAFES if x != c]
        if t == "exclusive-roastery-cafe":
            rebuilt += (f'\nfor r in roasteries:\n\tif r != "{r}":\n\t\tm.addConstr(y_light[r, "{c}"] == 0, "_")\n'
                        f'\t\tm.addConstr(y_dark[r, "{c}"] == 0, "_")')
            ops += [{"op": "close_delivery", "roastery": x, "cafe": c} for x in ROASTERIES if x != r]
    else:
        raise ValueError(f"no template for {t}")
    if rebuilt != (data if t not in ("supply-roastery", "incompatible-roastery-cafes", "exclusive-roastery-cafe")
                   else cons) or (data and cons):
        raise ValueError(f"gold code does not match its template: {t}: {data!r} {cons!r}")
    return ops


def gold_status(q: dict) -> tuple[str, float | None]:
    """The recorded answer: an optimal cost, or infeasible (Gurobi printed its conflicting constraints)."""
    g = q["GT EXEC RESULT"]
    return ("infeasible", None) if isinstance(g, str) and g.startswith("infeasible") else ("optimal", float(g))


# ------------------------------------------------------------------------------------------ the sample

def load_benchmark() -> list[dict]:
    path = fetch.chapter_dir(CHAPTER) / "coffee.benchmark.json"
    if not path.exists():
        fetch.get_file(CHAPTER, BASE + "benchmark/QAs/coffee.benchmark.json", "coffee.benchmark.json",
                       license=LICENSE, note=f"microsoft/OptiGuide commit {REV}; {NOTICE}")
    return json.loads(path.read_text(encoding="utf-8"))["questions"]


def edits(questions: list[dict]) -> list[dict]:
    """The distinct gold edits, each with its questions (paraphrases of one what-if)."""
    by = collections.OrderedDict()
    for q in questions:
        by.setdefault((q.get("DATA CODE") or "", q.get("CONSTRAINT CODE") or ""), []).append(q)
    return [{"type": qs[0]["TYPE"], "questions": [q["QUESTION"] for q in qs], "ops": gold_ops(qs[0]),
             "gold": gold_status(qs[0])} for qs in by.values()]


def free_check(questions: list[dict] | None = None) -> dict:
    """Solve every gold edit with our port, for free: does our solver match the recorded answer, and does the edit
    change the plan's cost at all? An edit that changes nothing would make its question a free point."""
    base = solve(base_data())
    rows = []
    for e in edits(questions or load_benchmark()):
        data, closed, problems = apply_ops(e["ops"])
        assert not problems, problems
        got = solve(data, closed)
        status, cost = e["gold"]
        rows.append({**e, "ours": got["status"], "our_cost": got["cost"],
                     "matches": got["status"] == status and (cost is None or abs(got["cost"] - cost) <= 1e-6 * cost),
                     "changes": got["status"] != "optimal" or got["cost"] != base["cost"]})
    return {"base": base, "rows": rows}


def build_data() -> list[dict]:
    """30 distinct gold edits drawn with seed 0 within each type (DRAW), each asked by one of its paraphrases, from
    the edits that change the plan's cost or make it infeasible."""
    if (fetch.chapter_dir(CHAPTER) / "questions.json").exists():
        return fetch.load_json(CHAPTER, "questions.json")
    fc = free_check()
    out = []
    for t, n in DRAW.items():
        pool = [r for r in fc["rows"] if r["type"] == t and r["changes"] and r["matches"]]
        rng = random.Random(config.SEED)
        for i, r in enumerate(rng.sample(pool, n)):
            out.append({"id": f"{t}-{i + 1}", "type": t, "question": rng.choice(r["questions"]), "ops": r["ops"],
                        "gold_status": r["gold"][0], "gold_cost": r["gold"][1]})
    fetch.save_json(CHAPTER, "questions.json", out, source=BASE + "benchmark/QAs/coffee.benchmark.json",
                    license=LICENSE, note=f"30 distinct gold edits, seed 0 within each type; commit {REV}; {NOTICE}")
    return out


# ------------------------------------------------------------------------------------------ what every design is told

def model_text() -> str:
    """The chain, its rules and today's optimal plan, in words and numbers."""
    d, base = base_data(), solve(base_data())

    def pairs(m):
        return ", ".join(f"{a} to {b} {v}" for (a, b), v in m.items())

    def each(m):
        return ", ".join(f"{k} {v}" for k, v in m.items())

    return ("A coffee company buys beans from three suppliers, roasts them at two roasteries into light and dark "
            "roast, and ships the coffee to three cafes. It chooses whole-unit amounts on every route to meet each "
            "cafe's demand for each roast at the lowest total cost: shipping from supplier to roastery, plus "
            "roasting, plus shipping from roastery to cafe, all per unit. A roastery ships out exactly the beans it "
            "takes in, and no supplier ships more than its capacity.\n"
            f"- Supplier capacity (units): {each(d['capacity_in_supplier'])}\n"
            f"- Shipping cost from supplier to roastery: {pairs(d['shipping_cost_from_supplier_to_roastery'])}\n"
            f"- Roasting cost: light {each(d['roasting_cost_light'])}; dark {each(d['roasting_cost_dark'])}\n"
            f"- Shipping cost from roastery to cafe: {pairs(d['shipping_cost_from_roastery_to_cafe'])}\n"
            f"- Demand (units): light {each(d['light_coffee_needed_for_cafe'])}; "
            f"dark {each(d['dark_coffee_needed_for_cafe'])}\n"
            f"Today's optimal plan costs {base['cost']:g}, with these flows: "
            + ", ".join(f"{k} = {v}" for k, v in base["flows"].items()) + ".")


TASK = ("Each question asks how the optimal plan changes under one change to the chain. The answer is the total cost "
        "of the new optimal plan, or that no plan can meet every demand (infeasible). When a question asks why the "
        "plan uses a route, answer with the cost of the best plan that does not use it.")
ANSWER = {"type": "object", "properties": {"status": {"type": "string", "enum": ["optimal", "infeasible"]},
                                           "cost": {"type": "number", "description": "0 when infeasible"},
                                           "explanation": {"type": "string"}},
          "required": ["status", "cost", "explanation"], "additionalProperties": False}
MAX_TOKENS = 16000


def _call(client, system: str, user: str, schema: dict, role: str, run: str, draw: int = 0, effort: str = "medium",
          thinking: dict | None = None):
    params = {"model": config.HAIKU, "max_tokens": MAX_TOKENS, "system": system,
              "messages": [{"role": "user", "content": user}],
              "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": schema}}}
    if thinking:
        params["thinking"] = thinking
    r = client.create(params, role=role, run=run, draw=draw)
    return r, (r.json() or {})


def _usage(replies) -> dict:
    u = [r.usage for r in replies]
    return {"requests": len(replies),
            "input_tokens": sum(x.get("input_tokens", 0) + x.get("cache_read_input_tokens", 0) +
                                x.get("cache_creation_input_tokens", 0) for x in u),
            "output_tokens": sum(x.get("output_tokens", 0) for x in u), "usd": sum(r.list_cost for r in replies),
            "seconds": round(sum(r.latency_s for r in replies), 2)}


# ------------------------------------------------------------------------------------------ design 1: answer directly

DIRECT = "You are a supply chain analyst. " + TASK + " Work out the answer yourself.\n\n"


def direct(client, q: dict, run: str) -> dict:
    r, a = _call(client, DIRECT + model_text(), q["question"], ANSWER, "direct", run)
    return {"status": a.get("status"), "cost": a.get("cost") if a.get("status") == "optimal" else None,
            "explanation": a.get("explanation", ""), "repairs": 0, **_usage([r])}


# ------------------------------------------------------------------------------------------ design 2: free code

PROGRAM_HEAD = "import json\nimport math\n\nimport numpy as np\nfrom scipy.optimize import Bounds, LinearConstraint, milp\n\n\n"
CLOSED_NOTE = '# variables held at zero, e.g. ("x", ("supplier2", "roastery2")) or ("y_dark", ("roastery1", "cafe3"))'
EXTRA_NOTE = "# more constraints: ({variable: coefficient}, lower bound, upper bound)"


def program(data_code: str = "", constraint_code: str = "") -> str:
    """The model as one runnable program, with OptiGuide's two insertion points: data code before the data is
    packed for the solver, constraint code after `closed` and `extra` exist."""
    import inspect

    d = base_data()
    lines = [PROGRAM_HEAD + inspect.getsource(solve), ""]
    lines += [f"{name} = {value!r}" for name, value in d.items()]
    lines += [f"suppliers = {list(SUPPLIERS)!r}", f"roasteries = {list(ROASTERIES)!r}", f"cafes = {list(CAFES)!r}",
              "", "# DATA CODE GOES HERE", data_code.strip(), "",
              "data = {" + ", ".join(f"{n!r}: {n}" for n in d) + "}",
              "closed = set()  " + CLOSED_NOTE, "extra = []  " + EXTRA_NOTE, "",
              "# CONSTRAINT CODE GOES HERE", constraint_code.strip(), "",
              "result = solve(data, closed, extra)",
              'print(json.dumps({"status": result["status"], "cost": result["cost"]}))']
    return "\n".join(lines) + "\n"


CODE = ("You answer what-if questions about a supply chain by changing the code of its optimization model. " + TASK +
        " Below is the model's program. Write the code for its two insertion points: data code runs after the data "
        "is set and before it is packed for the solver; constraint code runs after closed and extra exist. Leave a "
        "piece empty when the question needs none. Import nothing except math. The program prints the result.\n\n")
CODE_SCHEMA = {"type": "object", "properties": {"data_code": {"type": "string"}, "constraint_code": {"type": "string"}},
               "required": ["data_code", "constraint_code"], "additionalProperties": False}
MAX_REPAIRS = 1


def run_program(data_code: str, constraint_code: str) -> tuple[dict | None, str]:
    """Run the program with the two pieces in our sandbox. Returns the printed result, or None and the error."""
    for piece in (data_code, constraint_code):
        try:
            bad = sandbox.imports_of(piece) - {"math"}
        except SyntaxError as e:
            return None, f"SyntaxError: {e}"
        if bad:
            return None, f"imports are not allowed: {', '.join(sorted(bad))}"
    res = sandbox.run_python(program(data_code, constraint_code), timeout=60, allow={"json", "math", "numpy", "scipy"})
    if res.blocked or res.timed_out or res.returncode != 0:
        return None, (res.blocked or ("timed out" if res.timed_out else res.stderr.strip()[-600:]))
    try:
        return json.loads(res.stdout.strip().splitlines()[-1]), ""
    except (ValueError, IndexError):
        return None, f"the program printed no result: {res.stdout[-300:]!r}"


def free_code(client, q: dict, run: str) -> dict:
    replies, user, out, err, repairs, a = [], q["question"], None, "", 0, {}
    for k in range(MAX_REPAIRS + 1):
        r, a = _call(client, CODE + program("<data code>", "<constraint code>"), user, CODE_SCHEMA, "code", run, draw=k)
        replies.append(r)
        out, err = run_program(a.get("data_code", ""), a.get("constraint_code", ""))
        if out is not None:
            break
        if k < MAX_REPAIRS:
            repairs += 1
            user = (f"{q['question']}\n\nYour code was:\ndata code:\n{a.get('data_code', '')}\nconstraint code:\n"
                    f"{a.get('constraint_code', '')}\n\nIt failed:\n{err}\nFix it.")
    status = (out or {}).get("status")
    return {"status": status if status in ("optimal", "infeasible") else None,
            "cost": (out or {}).get("cost") if status == "optimal" else None, "error": err if out is None else "",
            "code": {k: a.get(k, "") for k in ("data_code", "constraint_code")}, "repairs": repairs,
            **_usage(replies)}


# ------------------------------------------------------------------------------------------ design 3: edits, then the solver

OPS = ("scale_demand", "set_demand", "scale_capacity", "set_capacity", "set_supply_cost", "set_delivery_cost",
       "set_roasting_cost", "close_supply", "close_delivery")
OP_SCHEMA = {"type": "object", "properties": {
    "op": {"type": "string", "enum": list(OPS)},
    "supplier": {"type": "string", "enum": list(SUPPLIERS) + ["none"]},
    "roastery": {"type": "string", "enum": list(ROASTERIES) + ["none"]},
    "cafe": {"type": "string", "enum": list(CAFES) + ["none"]},
    "roast": {"type": "string", "enum": list(ROASTS) + ["none"]},
    "number": {"type": "number", "description": "the factor or the new value; 0 when the operation takes none"}},
    "required": ["op", "supplier", "roastery", "cafe", "roast", "number"], "additionalProperties": False}
EDIT_SCHEMA = {"type": "object", "properties": {"ops": {"type": "array", "items": OP_SCHEMA},
                                                "note": {"type": "string"}},
               "required": ["ops", "note"], "additionalProperties": False}
EDITS = ("You turn what-if questions about a supply chain into edits of its optimization model. " + TASK + " You never "
         "work out the answer yourself: our solver re-solves the edited model exactly, and its result is the answer. "
         "State the question's change with the fewest operations that express it exactly. Each operation fills op "
         "and the fields it needs; set every other field to none, and number to 0 when it takes none.\n"
         "- scale_demand: multiply a cafe's demand for a roast (light, dark or both) by number (1.2 for a 20% rise)\n"
         "- set_demand: set a cafe's demand for a roast (light or dark) to number\n"
         "- scale_capacity: multiply a supplier's capacity by number\n"
         "- set_capacity: set a supplier's capacity to number\n"
         "- set_supply_cost: set the shipping cost per unit from a supplier to a roastery to number\n"
         "- set_delivery_cost: set the shipping cost per unit from a roastery to a cafe to number\n"
         "- set_roasting_cost: set a roastery's roasting cost per unit for a roast (light or dark) to number\n"
         "- close_supply: allow no beans from a supplier to a roastery\n"
         "- close_delivery: allow no coffee of either roast from a roastery to a cafe\n\n")
EXPLAIN = ("You explain a supply chain what-if to a planner in two to four plain sentences: what the question changed, "
           "the new total cost against today's, and which flows moved. Use only the numbers given.")
EXPLAIN_SCHEMA = {"type": "object", "properties": {"explanation": {"type": "string"}}, "required": ["explanation"],
                  "additionalProperties": False}


def to_ops(raw: list[dict]) -> list[dict]:
    """The schema's flat operations into the edit language: drop the none fields, name the number."""
    out = []
    for o in raw:
        op = {k: v for k, v in o.items() if k != "number" and v != "none"}
        if str(o.get("op", "")).startswith(("scale_", "set_")):
            op["factor" if o["op"].startswith("scale_") else "value"] = o.get("number")
        out.append(op)
    return out


def edit_and_solve(client, q: dict, run: str) -> dict:
    replies, user, repairs, ops, problems, got = [], q["question"], 0, [], [], None
    for k in range(MAX_REPAIRS + 1):
        r, a = _call(client, EDITS + model_text(), user, EDIT_SCHEMA, "edits", run, draw=k)
        replies.append(r)
        ops = to_ops(a.get("ops") or [])
        data, closed, problems = apply_ops(ops)
        if not ops:
            problems = ["no operation was given"]
        if not problems:
            got = solve(data, closed)
            break
        if k < MAX_REPAIRS:
            repairs += 1
            user = (f"{q['question']}\n\nYour edits were:\n{json.dumps(ops)}\n\nThey were refused:\n- " +
                    "\n- ".join(problems))
    base, text = solve(base_data()), ""
    if got is not None:
        after = f"{got['status']}" + (f", cost {got['cost']:g}, flows {json.dumps(got['flows'])}"
                                      if got["status"] == "optimal" else "")
        r, e = _call(client, EXPLAIN, f"Question: {q['question']}\nEdits: {json.dumps(ops)}\nToday: cost "
                     f"{base['cost']:g}, flows {json.dumps(base['flows'])}\nAfter the edits: {after}", EXPLAIN_SCHEMA,
                     "explain", run, effort="low", thinking={"type": "disabled"})
        replies.append(r)
        text = e.get("explanation", "")
    return {"status": got["status"] if got else None, "cost": got["cost"] if got else None, "ops": ops,
            "problems": problems if got is None else [], "flows": got["flows"] if got else {}, "explanation": text,
            "repairs": repairs, **_usage(replies)}


# ------------------------------------------------------------------------------------------ scoring and the runner

DESIGNS = ("direct", "free_code", "edit_solve")


def score(q: dict, out: dict) -> dict:
    """Right when the status matches and an optimal cost is within a relative 1e-6 of the gold cost."""
    feasible = q["gold_status"] == "optimal"
    close = out["cost"] is not None and feasible and abs(out["cost"] - q["gold_cost"]) <= 1e-6 * q["gold_cost"]
    right = out["status"] == q["gold_status"] and (close or not feasible)
    rel = abs(out["cost"] - q["gold_cost"]) / q["gold_cost"] if feasible and out["cost"] is not None else None
    return {"right": bool(right), "rel_error": rel,
            "number_for_impossible": (not feasible) and out["status"] == "optimal"}


def states_cost(text: str, cost: float | None) -> bool:
    """Does an explanation state the solver's new cost (or say that no plan exists)?"""
    if cost is None:
        return any(w in text.lower() for w in ("infeasible", "no plan", "cannot"))
    nums = {float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}
    return any(abs(n - cost) <= 1e-6 * max(1.0, abs(cost)) for n in nums)


def run_question(client, q: dict, design: str, run: str) -> dict:
    out = {"direct": direct, "free_code": free_code, "edit_solve": edit_and_solve}[design](client, q, run)
    return {**out, **score(q, out)}
