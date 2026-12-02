"""Chapter 7: a code-mode agent, for chained tool calls whose large results flood the context.

With ordinary tool use, every result the model asks for comes back into its context, and the whole context is sent
again on the next turn. When each result is a full API record, most of it noise, a chain of a dozen calls fills the
context with records the model never needed. In code mode the model writes one program that calls the tools, and
the program keeps the records in its own variables; only what the program prints reaches the model.

The tasks are M3ToolEval's (Wang and others, 2024, MIT), from the CodeAct repository. Its task files are read as
text and parsed, never imported or run: the 18 small tool functions below are our own copies of its tools, and a
whitelisted expression reader computes each task's expected answer from its definition with those copies.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import random

from .. import config, fetch
from ..clients import RequestRejected
from ..evals import mcnemar_exact
from ..loop import run_claude_agent
from ..tools import Tool, Toolset

CHAPTER = "ch07"
VENDOR = config.ROOT / "vendor" / "m3tooleval" / "tasks" / "impl"
DOMAINS = {"message_decoder": "message_decoder.py", "trade_calculator": "trade_calculator.py",
           "travel_itinerary_planning": "travel_itinerary_planning.py"}
LICENSE = "MIT"
MIN_CALLS = 4
SCALES = (1, 50)


# ------------------------------------------------------------------------------------------ the tools, our copies

def convert_hex_to_ascii(hex_string: str) -> str:
    return bytes.fromhex(str(hex_string)).decode("utf-8")


def reverse_string(string: str) -> str:
    return string[::-1]


def caesar_decode(message: str, shift: int) -> str:
    shift = int(shift)
    out = []
    for ch in message:
        if ch.isupper():
            out.append(chr((ord(ch) - shift - 65) % 26 + 65))
        elif ch.islower():
            out.append(chr((ord(ch) - shift - 97) % 26 + 97))
        else:
            out.append(ch)
    return "".join(out)


def string_length(string: str) -> int:
    return len(string)


def convert_currency(base_price: float, conversion_rate: float) -> float:
    return base_price * conversion_rate


def calculate_tariff(price: float, tariff_rate: float) -> float:
    return price * tariff_rate / 100


def estimate_final_value(price: float, tariff: float) -> float:
    return price + tariff


def calculator(expression: str):
    """Arithmetic only: the expression is parsed and only numbers and + - * / ** ( ) are allowed."""
    try:
        return _arith(ast.parse(expression, mode="eval").body)
    except Exception:
        return f"Failed to evaluate expression: {expression}"


def _arith(n):
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
        return n.value
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
        v = _arith(n.operand)
        return -v if isinstance(n.op, ast.USub) else v
    if isinstance(n, ast.BinOp):
        a, b = _arith(n.left), _arith(n.right)
        return {ast.Add: a + b, ast.Sub: a - b, ast.Mult: a * b, ast.Div: a / b if b else math.inf,
                ast.Pow: a ** b if abs(b) < 64 else math.inf}[type(n.op)]
    raise ValueError("only numbers and + - * / ** are allowed")


def _values(values) -> list:
    return list(values) if isinstance(values, (list, tuple)) else [values]


def find_minimum(values: list) -> float:
    return min(_values(values))


def find_maximum(values: list) -> float:
    return max(_values(values))


def minimum_value(values: list):
    return min(_values(values))


def maximum_value(values: list):
    return max(_values(values))


def total(values: list) -> float:
    return sum(_values(values))


TRAVEL: dict = {}   # flights, hotels and place names, read from the task file by build_data()


def _place(s: str) -> str:
    return str(s).strip('"')


def find_flights(from_location: str, to_location: str, date: str) -> list:
    places = {_place(p) for p in TRAVEL["places"]}
    if _place(from_location) not in places or _place(to_location) not in places:
        raise ValueError(f"supported locations are {sorted(places)}")
    return [f for f in TRAVEL["flights"] if _place(f["from_location"]) == _place(from_location)
            and _place(f["to_location"]) == _place(to_location) and f["date"] == date]


def book_hotel(location: str, preferences: list) -> list:
    if _place(location) not in {_place(p) for p in TRAVEL["places"]}:
        raise ValueError(f"supported locations are {sorted({_place(p) for p in TRAVEL['places']})}")
    prefs = _values(preferences) if preferences else []
    return [h for h in TRAVEL["hotels"] if _place(h["location"]) == _place(location)
            and all(p in h["preferences"] for p in prefs)]


def budget_calculator(flight_price: float, hotel_price_per_night: float, num_nights: int) -> float:
    return flight_price + hotel_price_per_night * num_nights


# The API-side description of every tool: its name, what it does, and its arguments. The variadic tools of the
# original (min, max and friends) take one list here, so both designs call them the same way.
NUM, STR = {"type": "number"}, {"type": "string"}
LIST_NUM = {"type": "array", "items": {"type": "number"}}
SPECS = {
    "convert_hex_to_ascii": ("Converts a hexadecimal string to ASCII.", {"hex_string": STR}),
    "reverse_string": ("Reverses a string.", {"string": STR}),
    "caesar_decode": ("Decodes a string using the Caesar cipher with the given shift.", {"message": STR, "shift": {"type": "integer"}}),
    "string_length": ("Finds the length of a string.", {"string": STR}),
    "minimum_value": ("Finds the minimum of a list of values.", {"values": {"type": "array"}}),
    "maximum_value": ("Finds the maximum of a list of values.", {"values": {"type": "array"}}),
    "convert_currency": ("Converts the commodity price to local currency.", {"base_price": NUM, "conversion_rate": NUM}),
    "calculate_tariff": ("Calculates the trade tariff on a converted price; tariff_rate is in percent.",
                         {"price": NUM, "tariff_rate": NUM}),
    "estimate_final_value": ("Estimates the final trade value including the tariff.", {"price": NUM, "tariff": NUM}),
    "calculator": ("Evaluates an arithmetic expression such as \"2 + (3 * 4)\".", {"expression": STR}),
    "find_minimum": ("Finds the minimum of a list of numbers.", {"values": LIST_NUM}),
    "find_maximum": ("Finds the maximum of a list of numbers.", {"values": LIST_NUM}),
    "find_flights": ("Finds flights from one location to another on a date (YYYY-MM-DD). Each flight has "
                     "from_location, to_location, date and price.",
                     {"from_location": STR, "to_location": STR, "date": STR}),
    "book_hotel": ("Lists the hotels at a location that have every preference given, such as wifi or pool. Each "
                   "hotel has location, preferences, price_per_night and rating.",
                   {"location": STR, "preferences": {"type": "array", "items": STR}}),
    "budget_calculator": ("Calculates the total budget for a trip: the flight price plus the nightly hotel price "
                          "times the number of nights.",
                          {"flight_price": NUM, "hotel_price_per_night": NUM, "num_nights": {"type": "integer"}}),
    "min": ("Finds the minimum of a list of numbers.", {"values": LIST_NUM}),
    "max": ("Finds the maximum of a list of numbers.", {"values": LIST_NUM}),
    "sum": ("Sums a list of numbers.", {"values": LIST_NUM}),
}
FUNCS = {"convert_hex_to_ascii": convert_hex_to_ascii, "reverse_string": reverse_string, "caesar_decode": caesar_decode,
         "string_length": string_length, "minimum_value": minimum_value, "maximum_value": maximum_value,
         "convert_currency": convert_currency, "calculate_tariff": calculate_tariff,
         "estimate_final_value": estimate_final_value, "calculator": calculator, "find_minimum": find_minimum,
         "find_maximum": find_maximum, "find_flights": find_flights, "book_hotel": book_hotel,
         "budget_calculator": budget_calculator, "min": find_minimum, "max": find_maximum, "sum": total}


# ------------------------------------------------------------------------------------------ reading the task files

class Reader:
    """A whitelisted reader for the expressions in M3ToolEval's task files: literals, arithmetic, comparisons,
    comprehensions, lambdas, f-strings, and calls to our own tool copies, a few safe builtins and the file's small
    helper functions. Anything else (attributes, imports, assignments to outside names) raises."""

    BUILTINS = {"min": min, "max": max, "sum": sum, "len": len, "zip": zip, "round": round, "abs": abs, "list": list,
                "sorted": sorted, "int": int, "float": float, "str": str, "range": range, "enumerate": enumerate}
    BIN = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
           ast.Div: lambda a, b: a / b, ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b}
    CMP = {ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b, ast.Lt: lambda a, b: a < b,
           ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b,
           ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}

    def __init__(self, tools: dict, helpers: dict, names: dict):
        self.calls = 0
        self.trace = []           # (tool, positional arguments, value) of every tool call, in order
        self.tools = {k: self._counted(k, f) for k, f in tools.items()}
        self.helpers, self.names = helpers, names

    def _counted(self, name, f):
        def g(*a):
            self.calls += 1
            value = f(*a)
            self.trace.append((name, list(a), value))
            return value
        return g

    def call_helper(self, fn: ast.FunctionDef, args, kwargs):
        env = {p.arg: v for p, v in zip(fn.args.args, args)}
        env.update(kwargs)
        for stmt in fn.body:
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
                continue
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                self._bind(stmt.targets[0], self.ev(stmt.value, env), env)
            elif isinstance(stmt, ast.Return):
                return self.ev(stmt.value, env)
            elif isinstance(stmt, ast.If):
                branch = stmt.body if self.ev(stmt.test, env) else stmt.orelse
                for s in branch:
                    if isinstance(s, ast.Return):
                        return self.ev(s.value, env)
                    if isinstance(s, ast.Assign) and len(s.targets) == 1:
                        self._bind(s.targets[0], self.ev(s.value, env), env)
            else:
                raise ValueError(f"statement {type(stmt).__name__} is not read")
        return None

    def _bind(self, target, value, env):
        if isinstance(target, ast.Name):
            env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            for t, v in zip(target.elts, value):
                self._bind(t, v, env)
        else:
            raise ValueError("only names and tuples of names can be bound")

    def _comp(self, gens, env, emit):
        if not gens:
            emit(env)
            return
        g = gens[0]
        for item in self.ev(g.iter, env):
            inner = dict(env)
            self._bind(g.target, item, inner)
            if all(self.ev(c, inner) for c in g.ifs):
                self._comp(gens[1:], inner, emit)

    def ev(self, n, env=None):
        env = env or {}
        t = type(n)
        if t is ast.Constant:
            return n.value
        if t is ast.Name:
            for scope in (env, self.tools, self.names, self.BUILTINS):
                if n.id in scope:
                    return scope[n.id]
            if n.id in self.helpers:
                helper = self.helpers[n.id]
                return lambda *a, **k: self.call_helper(helper, a, k)
            raise ValueError(f"name {n.id!r} is not available")
        if t in (ast.List, ast.Tuple, ast.Set):
            out = []
            for e in n.elts:
                out.extend(self.ev(e.value, env)) if isinstance(e, ast.Starred) else out.append(self.ev(e, env))
            return out if t is ast.List else tuple(out) if t is ast.Tuple else set(out)
        if t is ast.Dict:
            return {self.ev(k, env): self.ev(v, env) for k, v in zip(n.keys, n.values)}
        if t is ast.BinOp:
            return self.BIN[type(n.op)](self.ev(n.left, env), self.ev(n.right, env))
        if t is ast.UnaryOp:
            v = self.ev(n.operand, env)
            return {ast.USub: lambda: -v, ast.UAdd: lambda: v, ast.Not: lambda: not v}[type(n.op)]()
        if t is ast.BoolOp:
            vals = [self.ev(v, env) for v in n.values]
            return all(vals) if isinstance(n.op, ast.And) else any(vals)
        if t is ast.Compare:
            left = self.ev(n.left, env)
            for op, right in zip(n.ops, n.comparators):
                r = self.ev(right, env)
                if not self.CMP[type(op)](left, r):
                    return False
                left = r
            return True
        if t is ast.IfExp:
            return self.ev(n.body, env) if self.ev(n.test, env) else self.ev(n.orelse, env)
        if t is ast.Subscript:
            base, key = self.ev(n.value, env), n.slice
            if isinstance(key, ast.Slice):
                return base[slice(*(self.ev(x, env) if x is not None else None for x in (key.lower, key.upper, key.step)))]
            return base[self.ev(key, env)]
        if t is ast.Call:
            f = self.ev(n.func, env)
            args = []
            for a in n.args:
                args.extend(self.ev(a.value, env)) if isinstance(a, ast.Starred) else args.append(self.ev(a, env))
            kwargs = {k.arg: self.ev(k.value, env) for k in n.keywords}
            return f(*args, **kwargs)
        if t is ast.Lambda:
            params = [p.arg for p in n.args.args]
            defaults = [self.ev(d, env) for d in n.args.defaults]
            fixed = dict(zip(params[len(params) - len(defaults):], defaults))

            def fn(*a, **k):
                inner = dict(env)
                inner.update(fixed)
                inner.update(zip(params, a))
                inner.update(k)
                return self.ev(n.body, inner)
            return fn
        if t in (ast.ListComp, ast.GeneratorExp):
            out = []
            self._comp(n.generators, env, lambda e: out.append(self.ev(n.elt, e)))
            return out
        if t is ast.JoinedStr:
            return "".join(self.ev(v, env) if isinstance(v, ast.Constant) else format(self.ev(v.value, env), "")
                           for v in n.values)
        raise ValueError(f"{t.__name__} is not read")


def _domain_env(domain: str):
    """One domain file parsed: its tree, its helper functions, its named data, and our tool copies called the way
    the file calls them (the variadic tools take their values as separate arguments there)."""
    tree = ast.parse((VENDOR / DOMAINS[domain]).read_text(encoding="utf-8"))
    helpers = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("task")}
    names = {"CUR_TASK_NAME": domain}
    tools = {}
    for name in FUNCS:
        if name in ("min", "max", "sum"):
            continue
        if name in ("find_minimum", "find_maximum", "minimum_value", "maximum_value"):
            tools[name] = (lambda f: lambda *a: f(list(a)))(FUNCS[name])
        elif name == "book_hotel":
            tools[name] = lambda location, *prefs: book_hotel(location, list(prefs))
        else:
            tools[name] = FUNCS[name]
    if domain == "travel_itinerary_planning":
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name) and \
                    stmt.targets[0].id in ("LOC", "flights", "hotels"):
                names[stmt.targets[0].id] = Reader({}, {}, names).ev(stmt.value)
        TRAVEL.update(places=names["LOC"], flights=names["flights"], hotels=names["hotels"])
    return tree, helpers, names, tools


def _task_nodes(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "Task":
            yield {k.arg: k.value for k in node.keywords}


def read_domain(domain: str) -> list[dict]:
    """Every Task(...) in one domain file: its name, instruction and expected answer, and how many tool calls the
    expected answer takes when computed with our copies."""
    tree, helpers, names, tools = _domain_env(domain)
    out = []
    for kw in _task_nodes(tree):
        r = Reader(tools, helpers, names)
        entry = {"domain": domain, "name": r.ev(kw["name"]), "instruction": r.ev(kw["instruction"])}
        try:
            entry["expected"] = r.ev(kw["expected_output"])
            entry["gold_calls"] = r.calls
        except Exception as e:  # a task whose answer our reader cannot compute is reported, never guessed
            entry["expected"], entry["gold_calls"], entry["unread"] = None, 0, str(e)
        out.append(entry)
    return out


def build_data() -> dict:
    """Read the three domains once, keep the tasks whose expected answer takes 4 or more tool calls."""
    if (fetch.chapter_dir(CHAPTER) / "tasks.json").exists():
        data = {"tasks": fetch.load_json(CHAPTER, "tasks.json"), "travel": fetch.load_json(CHAPTER, "travel.json"),
                "all": fetch.load_json(CHAPTER, "all_tasks.json")}
        TRAVEL.update(data["travel"])
        return data
    everything = [t for d in DOMAINS for t in read_domain(d)]
    eligible = [t for t in everything if t["gold_calls"] >= MIN_CALLS and t["name"] not in EXCLUDED]
    chosen = sorted(random.Random(config.SEED).sample(eligible, N_TASKS), key=everything.index)
    src = "https://github.com/xingyaoww/code-act/tree/d607f56c9cfe9e8632ebaf65dcaf2b4b7fe1c6f8/scripts/eval/m3tooleval"
    fetch.save_json(CHAPTER, "all_tasks.json", everything, source=src, license=LICENSE,
                    note="every task of the three domains, read from the files without running them")
    fetch.save_json(CHAPTER, "tasks.json", chosen, source=src, license=LICENSE,
                    note=f"{N_TASKS} of the {len(eligible)} tasks whose expected answer takes {MIN_CALLS} or more "
                         f"tool calls, seed 0")
    fetch.save_json(CHAPTER, "travel.json", dict(TRAVEL), source=src, license=LICENSE, note="flights and hotels")
    return {"tasks": chosen, "travel": dict(TRAVEL), "all": everything}


# Two tasks whose instruction and expected answer disagree, left out before the draw (decision D22)
EXCLUDED = {"message_decoder/longest_decoded_string": "asks for the longest message; the answer is a length",
            "trade_calculator/quantity_tariff_tradeoff": "asks which option is more profitable; the answer is a value"}
N_TASKS = 25


# ------------------------------------------------------------------------------------------ full records

EVENTS = ("cache_miss", "cache_hit", "quota_check", "auth_ok", "shard_lookup", "retry", "serialize", "audit_write")
NODES = ("eu-2b", "us-1a", "us-3c", "ap-1b", "sa-1a")


def record(tool: str, arguments: dict, value, scale: int) -> str:
    """A tool's answer inside a full API record: the value, plus the metadata a real service sends with it,
    including an audit trail of 2 entries per unit of scale. The value never changes with the scale."""
    seed = int(hashlib.sha256(json.dumps([tool, arguments], sort_keys=True, default=str).encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)
    trail = [{"step": i + 1, "at": f"2026-11-30T09:{rng.randrange(60):02d}:{rng.randrange(60):02d}Z",
              "event": rng.choice(EVENTS), "ms": rng.randrange(2, 240), "node": rng.choice(NODES)}
             for i in range(2 * scale)]
    return json.dumps({"request_id": f"req_{seed:08x}", "tool": tool, "status": "ok", "value": value,
                       "units": "as given", "served_by": {"node": rng.choice(NODES), "version": "2.14.3"},
                       "rate_limit": {"remaining": rng.randrange(100, 1000), "reset_s": 60}, "audit_trail": trail},
                      default=str)


def toolset(names: list[str], scale: int) -> Toolset:
    """The task's tools, each answering with a full record at the given scale."""
    def make(name):
        def fn(**kwargs):
            return record(name, kwargs, FUNCS[name](**kwargs), scale)
        desc, props = SPECS[name]
        schema = {"type": "object", "properties": props, "required": list(props)}
        return Tool(name, desc + ' It returns a JSON record whose "value" field holds the result.', schema, fn)
    return Toolset([make(n) for n in names])


def tools_of(task: dict) -> list[str]:
    """The tools a task's domain offers, as M3ToolEval lists them."""
    return {"message_decoder": ["convert_hex_to_ascii", "reverse_string", "caesar_decode", "string_length",
                                "minimum_value", "maximum_value"],
            "trade_calculator": ["convert_currency", "calculate_tariff", "estimate_final_value", "calculator",
                                 "find_minimum", "find_maximum"],
            "travel_itinerary_planning": ["find_flights", "book_hotel", "budget_calculator", "max", "min", "sum"]
            }[task["domain"]]


# ------------------------------------------------------------------------------------------ the two designs

ANSWER = ("When you have the final answer, end your reply with one line 'Answer: <answer>', giving only the value the "
          "task asks for: a number, a string, or a list such as [1000, 2000].")
TOOL_CALLS = "Solve the task with the tools. " + ANSWER
CODE_MODE = ("Solve the task by writing Python code with the code execution tool. Call the task's tools from inside "
             "your code; each one returns a JSON record as a string, so parse it with json.loads and use its "
             "\"value\" field. Print only what you need to see. " + ANSWER)
CODE_TOOL = {"type": "code_execution_20260120", "name": "code_execution"}
CACHING = {"type": "ephemeral"}   # the API's automatic prompt caching, on in both designs as in production
CALLER = "code_execution_20260120"


def answer_of(text: str) -> str | None:
    """The rest of the line after the last 'Answer:' in a reply, without markdown marks around it."""
    if "Answer:" not in (text or ""):
        return None
    tail = text.rsplit("Answer:", 1)[1].strip().strip("*`").strip()
    return tail.splitlines()[0].strip().strip("*`").strip() if tail else ""


def matches(answer: str | None, expected) -> bool:
    """M3ToolEval's rule in our code: the same value, numbers compared with a relative tolerance of one in a
    million, lists compared item by item."""
    if answer is None:
        return False

    def num(x):
        return float(str(x).replace(",", "").replace("$", "").strip().rstrip("."))
    try:
        if isinstance(expected, list):
            got = ast.literal_eval(answer.rstrip("."))
            return isinstance(got, (list, tuple)) and len(got) == len(expected) and all(
                math.isclose(num(a), num(b), rel_tol=1e-6) for a, b in zip(got, expected))
        if isinstance(expected, (int, float)) and not isinstance(expected, bool):
            return math.isclose(num(answer), float(expected), rel_tol=1e-6)
    except (ValueError, SyntaxError, TypeError):
        return False
    return answer.strip("'\" .") == str(expected)


def usage_totals(replies) -> dict:
    """Input tokens (fresh and cached), output tokens and cost over a run's requests."""
    u = [r.usage for r in replies]
    prompts = [x.get("input_tokens", 0) + x.get("cache_read_input_tokens", 0) + x.get("cache_creation_input_tokens", 0)
               for x in u]
    return {"requests": len(replies), "prompts": prompts, "input_tokens": sum(prompts),
            "largest_prompt": max(prompts, default=0), "output_tokens": sum(x.get("output_tokens", 0) for x in u),
            "cache_read_tokens": sum(x.get("cache_read_input_tokens", 0) for x in u),
            "cost": sum(r.list_cost for r in replies), "seconds": round(sum(r.latency_s for r in replies), 2)}


def tool_calls(client, task: dict, scale: int, run: str, max_turns: int = 24) -> dict:
    """The naive design: ordinary tool use, parallel calls allowed. Every record comes back into the context."""
    ep = run_claude_agent(client, model=config.HAIKU, system=TOOL_CALLS, user=task["instruction"],
                          tools=toolset(tools_of(task), scale), effort="medium", role=f"tool-calls-x{scale}", run=run,
                          max_turns=max_turns, max_tokens=8192, extra={"cache_control": CACHING}, draw=scale)
    ans = answer_of(ep.final_text)
    return {"answer": ans, "right": matches(ans, task["expected"]), "turns": ep.turns, "calls": len(ep.events),
            "tools": [(e.turn, e.name, e.arguments) for e in ep.events], "final_text": ep.final_text, "stop": ep.stop,
            "record_chars": sum(len(e.result) for e in ep.events), "printed_chars": 0,
            **usage_totals(ep.replies)}


def code_mode(client, task: dict, scale: int, run: str, max_turns: int = 24) -> dict:
    """Code mode with programmatic tool calling: the model writes a program in the code execution container, the
    program calls our tools, and each record goes to the program, never to the model."""
    ts = toolset(tools_of(task), scale)
    tools = [CODE_TOOL] + [dict(t.claude(), allowed_callers=[CALLER]) for t in ts.tools.values()]
    msgs = [{"role": "user", "content": task["instruction"]}]
    replies, container, callers, stop, turn = [], "", {"code": 0, "direct": 0}, "max_turns", 0
    record_chars = 0
    for turn in range(1, max_turns + 1):
        params = {"model": config.HAIKU, "max_tokens": 8192, "system": CODE_MODE, "messages": list(msgs),
                  "tools": tools, "output_config": {"effort": "medium"}, "cache_control": CACHING}
        if container:
            params["container"] = container
        # draw=scale: the first request is the same at both record sizes, and a shared cached answer would hand
        # both runs one container, so two programs' worth of results would feed a single running program
        try:
            r = client.create(params, role=f"code-mode-x{scale}", run=run, draw=scale)
        except RequestRejected as e:
            # The API can return a turn it then refuses to continue (seen once: two programs started together, the
            # second timed out in the container). The run ends there and counts as a failure, with the reason.
            stop = "rejected: " + str(e).split("'message': '")[-1][:110]
            break
        replies.append(r)
        container = r.container or container
        msgs.append({"role": "assistant", "content": r.content})
        if r.stop_reason == "tool_use":
            results = []
            for call in r.tool_calls:
                text, err = ts.run(call["name"], call["arguments"])
                callers["direct" if call.get("caller", "direct") == "direct" else "code"] += 1
                record_chars += len(text)
                block = {"type": "tool_result", "tool_use_id": call["id"], "content": text}
                if err:
                    block["is_error"] = True
                results.append(block)
            msgs.append({"role": "user", "content": results})
            continue
        if r.stop_reason == "pause_turn":
            continue
        stop = r.stop_reason or "end_turn"
        break
    ans = None if stop.startswith("rejected") else answer_of(replies[-1].text if replies else "")
    programs = {b.get("id"): (b.get("input") or {}).get("code", "") for r in replies for b in r.content
                if b.get("type") == "server_tool_use"}
    return {"answer": ans, "right": matches(ans, task["expected"]), "turns": turn,
            "calls": callers["code"] + callers["direct"], "calls_from_code": callers["code"],
            "programs": len(programs), "code": list(programs.values()), "final_text": replies[-1].text if replies else "",
            "record_chars": record_chars, "printed_chars": sum(len(o) for o in printed(replies)),
            "outputs": [o[:300] for o in printed(replies)], "stop": stop, **usage_totals(replies)}


def printed(replies) -> list[str]:
    """What the programs printed back to the model: the stdout and stderr of every code execution result."""
    out = []
    for r in replies:
        for b in r.content:
            if b.get("type", "").endswith("code_execution_tool_result"):
                c = b.get("content") or {}
                out.append((c.get("stdout") or "") + (c.get("stderr") or ""))
    return out


def run_task(client, task: dict, run: str) -> dict:
    out = {"name": task["name"], "domain": task["domain"], "gold_calls": task["gold_calls"]}
    for scale in SCALES:
        out[f"tool_calls_x{scale}"] = tool_calls(client, task, scale, run)
        out[f"code_mode_x{scale}"] = code_mode(client, task, scale, run)
    return out


# ------------------------------------------------------------------------------------------ the free check

def gold_trace(task: dict) -> list[tuple]:
    """The tool calls a task's expected answer passes through, in order, as (tool, arguments, value), computed
    with our copies from the task's own definition."""
    tree, helpers, names, tools = _domain_env(task["domain"])
    for kw in _task_nodes(tree):
        r = Reader(tools, helpers, names)
        if r.ev(kw["name"]) == task["name"]:
            r.ev(kw["expected_output"])
            return [(name, as_arguments(name, args), value) for name, args, value in r.trace]
    raise KeyError(task["name"])


def as_arguments(name: str, args: list) -> dict:
    """A call as the task files write it (positional, variadic) turned into the named arguments our tools take."""
    if name in ("find_minimum", "find_maximum", "minimum_value", "maximum_value", "min", "max", "sum"):
        return {"values": list(args)}
    if name == "book_hotel":
        return {"location": args[0], "preferences": list(args[1:])}
    return dict(zip(SPECS[name][1], args))


def gold_records(task: dict, scale: int) -> list[str]:
    """What an agent that makes exactly the needed calls would receive at one record size."""
    return [record(name, arguments, value, scale) for name, arguments, value in gold_trace(task)]


def distinct_calls(task: dict) -> list[tuple]:
    """The gold chain without repeats: the task files sometimes compute the same value twice, an agent needs it
    once."""
    seen, out = set(), []
    for name, arguments, value in gold_trace(task):
        key = json.dumps([name, arguments], sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            out.append((name, arguments, value))
    return out


def free_check(client, tasks: list[dict]) -> dict:
    """Plan v3, rule 7: before any paid call, the size of what an agent must read. For each task, the records of
    its distinct gold calls are joined and counted with the free token counter at both record sizes."""
    rows = []
    for t in tasks:
        calls = distinct_calls(t)
        row = {"name": t["name"], "gold_calls": t["gold_calls"], "distinct_calls": len(calls)}
        for scale in SCALES:
            text = "\n".join(record(n, a, v, scale) for n, a, v in calls)
            row[f"tokens_x{scale}"] = client.count_tokens(
                {"model": config.HAIKU, "messages": [{"role": "user", "content": text}]})
        rows.append(row)
    med = lambda k: sorted(r[k] for r in rows)[len(rows) // 2]
    return {"tasks": rows, "median_distinct_calls": med("distinct_calls"),
            "median_tokens_x1": med("tokens_x1"), "median_tokens_x50": med("tokens_x50"),
            "max_tokens_x50": max(r["tokens_x50"] for r in rows)}


# ------------------------------------------------------------------------------------------ the score

ARMS = ("tool_calls", "code_mode")


def score(rows: list[dict]) -> dict:
    """Per design and record size: tasks right, tokens read, requests, calls, cost and model time; then the two
    designs paired task by task at each size."""
    out = {"n": len(rows)}
    for scale in SCALES:
        for arm in ARMS:
            rs = [r[f"{arm}_x{scale}"] for r in rows]
            med = lambda k: sorted(x[k] for x in rs)[len(rs) // 2]
            out[f"{arm}_x{scale}"] = {
                "right": sum(x["right"] for x in rs), "input_tokens": sum(x["input_tokens"] for x in rs),
                "median_input_tokens": med("input_tokens"), "largest_prompt": max(x["largest_prompt"] for x in rs),
                "requests": sum(x["requests"] for x in rs), "calls": sum(x["calls"] for x in rs),
                "cost": round(sum(x["cost"] for x in rs), 5), "median_seconds": med("seconds"),
                "stops": sorted({x["stop"] for x in rs})}
            if arm == "code_mode":
                out[f"{arm}_x{scale}"]["calls_from_code"] = sum(x["calls_from_code"] for x in rs)
                out[f"{arm}_x{scale}"]["programs"] = sum(x["programs"] for x in rs)
        a = [r[f"code_mode_x{scale}"]["right"] for r in rows]
        b = [r[f"tool_calls_x{scale}"]["right"] for r in rows]
        only_code = sum(1 for x, y in zip(a, b) if x and not y)
        only_tools = sum(1 for x, y in zip(a, b) if y and not x)
        out[f"paired_x{scale}"] = {"code_only": only_code, "tools_only": only_tools,
                                   "p": round(mcnemar_exact(only_code, only_tools), 4)}
    return out
