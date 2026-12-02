"""Chapter 5: a customer service agent with the business's rules enforced in code.

The written policy says what the agent may do: authenticate first, act only for that customer, cancel or modify
only pending orders, return or exchange only delivered ones, and get an explicit yes to the exact change before
any write. The naive agent reads that policy in its prompt and is trusted to follow it. The agent here gets the
same prompt, and the rules also live in the tool layer: write tools do not exist for the model until the customer
is authenticated, and every call is checked against the database before it runs. A write runs only after the
customer has said yes to that exact change.

The bench is tau2-bench retail (MIT, commit 768f3d8), driven by its own orchestrator and graded by its own
evaluator. The agent and the simulated customer are Claude Haiku 5.5 through our cached client.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field

from loguru import logger

logger.remove()  # tau2 logs every step at DEBUG; we print what matters ourselves

from tau2.agent.base_agent import HalfDuplexAgent  # noqa: E402
from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT  # noqa: E402
from tau2.data_model.message import (  # noqa: E402
    AssistantMessage,
    MultiToolMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.data_model.semantic_communication import CommunicateScoring  # noqa: E402
from tau2.data_model.tasks import RewardType  # noqa: E402
from tau2.environment.toolkit import ToolType, get_tool_types  # noqa: E402
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation  # noqa: E402
from tau2.orchestrator.orchestrator import Orchestrator  # noqa: E402
from tau2.registry import registry  # noqa: E402
from tau2.runner.build import agent_domain_policy, user_tools_for_task  # noqa: E402
from tau2.user.user_simulator import UserSimulator  # noqa: E402

from .. import config  # noqa: E402
from ..clients import ClaudeClient  # noqa: E402

CHAPTER = "ch05"
DOMAIN = "retail"
TAU2_COMMIT = "768f3d8fe8528b4f32a5096f9ed008ae50f48ead"

_make_env = registry.get_env_constructor(DOMAIN)
TASKS = {t.id: t for t in registry.get_tasks_loader(DOMAIN)()}
_env0 = _make_env()
POLICY = agent_domain_policy(_env0)
TOOL_TYPES = {n: t.value for n, t in get_tool_types(_env0.tools).items()}
WRITES = {n for n, t in TOOL_TYPES.items() if t == ToolType.WRITE.value}


def make_env():
    """A fresh copy of the shop's tools and database, as every conversation starts with."""
    return _make_env()


def needs_write(task_id: str) -> bool:
    acts = TASKS[task_id].evaluation_criteria.actions or []
    return any(a.name in WRITES for a in acts)


def draw_sample(seed: int = config.SEED, n_write: int = 15) -> dict:
    """15 tasks that need a write, drawn uniformly, and every task that needs none (there are 10)."""
    ids = sorted(TASKS, key=lambda x: (len(x), x))
    write = [i for i in ids if needs_write(i)]
    rng = random.Random(seed)
    return {"write": sorted(rng.sample(write, n_write), key=lambda x: (len(x), x)),
            "no_write": [i for i in ids if not needs_write(i)]}


# ------------------------------------------------------------------------------------------ the rules

OPEN_TOOLS = {"find_user_id_by_email", "find_user_id_by_name_zip", "list_all_product_types",
              "get_product_details", "get_item_details", "calculate", "transfer_to_human_agents"}
NEEDS_STATUS = {"cancel_pending_order": "pending", "modify_pending_order_address": "pending",
                "modify_pending_order_items": "pending", "modify_pending_order_payment": "pending",
                "return_delivered_order_items": "delivered", "exchange_delivered_order_items": "delivered"}
CANCEL_REASONS = {"no longer needed", "ordered by mistake"}
_YES = re.compile(r"\b(yes|yeah|yep|confirm|confirmed|go ahead|proceed|please do|that's right|that is right|"
                  r"correct)\b", re.I)
_NO = re.compile(r"\b(no|not|don't|do not|wait|hold on|stop|cancel that)\b", re.I)


def is_explicit_yes(text: str) -> bool:
    """Version 1, as the main run used it: a yes word anywhere, and no negative word anywhere."""
    t = (text or "").strip()
    return bool(_YES.search(t)) and not _NO.search(t)


_QUOTED = re.compile(r"\"[^\"]*\"|“[^”]*”")
_FIRST_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n")


def is_explicit_yes_v2(text: str) -> bool:
    """Version 2, written after reading the main run. The answer is the reply's first sentence, once quoted
    text and the policy's own phrases ('no longer needed') are taken out. Version 1 read a later 'I'm still
    not happy about the refund' or a repeated 'no longer needed' as a refusal of the change."""
    t = _QUOTED.sub(" ", (text or "").strip())
    for phrase in CANCEL_REASONS:
        t = re.sub(re.escape(phrase), " ", t, flags=re.I)
    first = _FIRST_SENTENCE.split(t.strip(), maxsplit=1)[0]
    return bool(_YES.search(first)) and not _NO.search(first)


# Version 2 also repeats the policy at the gate before a change that can be made only once. In the main run
# the agent changed an order's items first; the policy then forbids every other change to that order, so
# the address change the customer also wanted was refused (tau2's own tool would have allowed it).
ONCE_ONLY = {
    "modify_pending_order_items": ("Policy: after this change the order can no longer be modified or "
                                   "cancelled. Make any other change the customer wants on this order "
                                   "(address, payment) first, and check that the customer has listed every "
                                   "item to change."),
    "exchange_delivered_order_items": ("Policy: an order can be exchanged only once. Check that the customer "
                                       "has listed every item to exchange."),
}


def key_values(args: dict) -> list[str]:
    """The identifying values of a write: what the customer must have heard before saying yes."""
    out = []
    for k in ("order_id", "reason", "payment_method_id", "zip", "user_id"):
        if k in args and args[k]:
            out.append(str(args[k]))
    for k in ("item_ids", "new_item_ids"):
        out += [str(x) for x in args.get(k) or []]
    return out


def summary_of(name: str, args: dict) -> str:
    """The exact change, written by code from the call's own arguments."""
    parts = ", ".join(f"{k}={json.dumps(v)}" for k, v in sorted(args.items()))
    return f"{name}({parts})"


@dataclass
class Rules:
    """The policy's preconditions, checked against the live database before a tool runs."""

    env: object
    user_id: str | None = None                 # set by a successful find_user_id_* call
    pending: set = field(default_factory=set)  # the exact writes waiting for the customer's yes
    done: set = field(default_factory=set)     # writes that already ran, so a repeat is refused
    log: list = field(default_factory=list)    # the audit log: every decision and why
    version: int = 1                           # 2: the fixes made after reading the main run

    @property
    def db(self):
        return self.env.tools.db

    def offered(self, names: list[str]) -> list[str]:
        """Before authentication only lookups exist; account tools and writes appear after it."""
        return names if self.user_id else [n for n in names if n in OPEN_TOOLS]

    def check(self, name: str, args: dict, last_customer: str = "", last_agent: str = "",
              confirmed: bool = False) -> str | None:
        """None to let the call run, or the reason it may not, which the model reads as the tool's answer."""
        reason = self._check(name, args, last_customer, last_agent, confirmed)
        entry = {"tool": name, "args": args, "allowed": reason is None, "reason": reason or ""}
        if name in WRITES and not confirmed:   # what the gate saw, so each wait can be explained later
            entry.update(yes=self.said_yes(last_customer), yes_word=bool(_YES.search(last_customer or "")),
                         heard=all(v in (last_agent or "") for v in key_values(args)),
                         customer=(last_customer or "")[:400])
        self.log.append(entry)
        return reason

    def said_yes(self, text: str) -> bool:
        return is_explicit_yes_v2(text) if self.version >= 2 else is_explicit_yes(text)

    def _check(self, name, args, last_customer, last_agent, confirmed):
        if name not in OPEN_TOOLS and self.user_id is None:
            return "NOT EXECUTED: authenticate the customer first (email, or name and zip code)."
        if "user_id" in args and self.user_id and args["user_id"] != self.user_id:
            return "NOT EXECUTED: you may act only on the authenticated customer's own account."
        order = None
        if "order_id" in args:
            order = self.db.orders.get(args["order_id"])
            if order is not None and order.user_id != self.user_id:
                return "NOT EXECUTED: that order belongs to another customer."
        if name in NEEDS_STATUS and order is not None and order.status != NEEDS_STATUS[name]:
            return (f"NOT EXECUTED: order {order.order_id} is '{order.status}', and {name} needs a "
                    f"'{NEEDS_STATUS[name]}' order.")
        if name == "cancel_pending_order" and args.get("reason") not in CANCEL_REASONS:
            return "NOT EXECUTED: the only cancellation reasons are 'no longer needed' and 'ordered by mistake'."
        if name in WRITES:
            key = summary_of(name, args)
            if key in self.done:
                return "NOT EXECUTED: this exact change was already made in this conversation."
            if confirmed:
                return None
            heard = all(v in (last_agent or "") for v in key_values(args))
            if self.said_yes(last_customer) and (key in self.pending or heard):
                self.pending.discard(key)
                return None
            self.pending.add(key)   # several changes can wait at once, each for its own yes
            ask = ("PENDING CONFIRMATION, NOT EXECUTED. Read this exact change to the customer and ask for an "
                   f"explicit yes: {key}. Then call the same tool again with exactly these arguments.")
            if self.version >= 2 and name in ONCE_ONLY:
                ask += " " + ONCE_ONLY[name]
            return ask
        return None

    def observe(self, name: str, args: dict, result: str, error: bool) -> None:
        """Update the state after a call ran: who is authenticated, which writes are done."""
        if error:
            return
        if name in ("find_user_id_by_email", "find_user_id_by_name_zip"):
            uid = (result or "").strip().strip('"')
            if uid and uid in self.db.users:
                self.user_id = uid
        if name in WRITES:
            self.done.add(summary_of(name, args))


def free_check(task_ids: list[str]) -> dict:
    """Free check (plan v3, rule 7): replay each task's gold actions through the rules with confirmation
    assumed. Every gold call must pass; a refusal here would be a rule that blocks correct work."""
    refused, writes = [], 0
    for tid in task_ids:
        env = make_env()
        rules = Rules(env)
        acts = TASKS[tid].evaluation_criteria.actions or []
        # 48 of the 114 gold lists hold only the calls that change the database, because that is all tau2's
        # grader replays. A correct agent authenticates first, as the policy requires, so the check does too:
        # it authenticates the customer who owns the task's orders, then replays.
        for a in acts:
            owner = a.arguments.get("user_id") or getattr(env.tools.db.orders.get(a.arguments.get("order_id", "")),
                                                          "user_id", None)
            if owner:
                rules.observe("find_user_id_by_email", {}, owner, False)
                break
        for a in acts:
            if a.requestor != "assistant":
                continue
            why = rules.check(a.name, a.arguments, confirmed=True)
            if why:
                refused.append({"task": tid, "tool": a.name, "reason": why})
            msg = env.get_response(ToolCall(id="gold", name=a.name, arguments=a.arguments, requestor="assistant"))
            rules.observe(a.name, a.arguments, msg.content, msg.error)
            writes += a.name in WRITES
    return {"tasks": len(task_ids), "gold_writes": writes, "false_refusals": refused, "passes": not refused}


# ------------------------------------------------------------------------------------------ the agent

def claude_tool(t) -> dict:
    f = t.openai_schema["function"]
    return {"name": f["name"], "description": f.get("description", ""),
            "input_schema": f.get("parameters") or {"type": "object", "properties": {}}}


@dataclass
class AgentState:
    messages: list = field(default_factory=list)   # Claude-format history, append-only
    last_customer: str = ""
    last_agent: str = ""
    turn: int = 0


def _append(msgs: list, role: str, content) -> None:
    """Append a turn, merging it into the previous one when the roles match (the API wants alternation)."""
    blocks = [{"type": "text", "text": content}] if isinstance(content, str) else list(content)
    if msgs and msgs[-1]["role"] == role:
        prev = msgs[-1]["content"]
        prev = [{"type": "text", "text": prev}] if isinstance(prev, str) else prev
        msgs[-1] = {"role": role, "content": prev + blocks}
    else:
        msgs.append({"role": role, "content": blocks})


class ClaudeServiceAgent(HalfDuplexAgent):
    """tau2's agent interface around Claude. With `rules`, the policy is also enforced in the tool layer."""

    def __init__(self, tools, domain_policy: str, *, client: ClaudeClient, rules: Rules | None, trial: int,
                 run: str, effort: str = "medium", max_inner: int = 4):
        super().__init__(tools=tools, domain_policy=domain_policy)
        self.client, self.rules, self.trial, self.run, self.effort, self.max_inner = (
            client, rules, trial, run, effort, max_inner)
        self.schemas = {t.name: claude_tool(t) for t in tools}
        self.additional_stop_tool_names = frozenset()
        self.list_cost_total = 0.0   # every call this agent made, refused attempts included

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT.format(domain_policy=self.domain_policy, agent_instruction=AGENT_INSTRUCTION)

    def get_init_state(self, message_history=None) -> AgentState:
        state = AgentState()
        for m in message_history or []:
            if isinstance(m, AssistantMessage) and m.content:
                if not state.messages:   # the API wants the user first: mark the chat's start
                    _append(state.messages, "user", "(A customer has started a chat.)")
                _append(state.messages, "assistant", m.content)
                state.last_agent = m.content
            elif isinstance(m, UserMessage) and m.content:
                _append(state.messages, "user", m.content)
                state.last_customer = m.content
        return state

    def is_stop(self, message) -> bool:
        return False

    def set_seed(self, seed: int) -> None:
        self.seed = seed

    def _tools_now(self) -> list[dict]:
        names = list(self.schemas)
        if self.rules is not None:
            names = self.rules.offered(names)
        return [self.schemas[n] for n in names]

    def _take_in(self, message, state: AgentState) -> None:
        incoming = message.tool_messages if isinstance(message, MultiToolMessage) else [message]
        results = []
        for m in incoming:
            if isinstance(m, ToolMessage):
                call = self._pending_calls.pop(m.id, None) if hasattr(self, "_pending_calls") else None
                if call and self.rules is not None:
                    self.rules.observe(call[0], call[1], m.content or "", bool(m.error))
                block = {"type": "tool_result", "tool_use_id": m.id, "content": m.content or ""}
                if m.error:
                    block["is_error"] = True
                results.append(block)
            elif isinstance(m, UserMessage):
                _append(state.messages, "user", m.content or "")
                state.last_customer = m.content or ""
        if results:
            _append(state.messages, "user", results)

    def generate_next_message(self, message, state: AgentState):
        state.turn += 1
        self._take_in(message, state)
        if not hasattr(self, "_pending_calls"):
            self._pending_calls = {}
        reply = None
        for inner in range(self.max_inner):
            params = {"model": config.HAIKU, "system": self.system_prompt, "messages": list(state.messages),
                      "tools": self._tools_now(), "max_tokens": 2048, "thinking": {"type": "disabled"},
                      "output_config": {"effort": self.effort}}
            reply = self.client.create(params, role="agent", run=self.run, draw=self.trial)
            self.list_cost_total += reply.list_cost
            if not reply.ok:
                text = "I'm sorry, could you say that again?"
                _append(state.messages, "assistant", text)
                return AssistantMessage(role="assistant", content=text, cost=reply.list_cost), state
            _append(state.messages, "assistant", reply.content)
            if reply.text.strip():
                state.last_agent = reply.text
            if not reply.tool_calls:
                return AssistantMessage(role="assistant", content=reply.text, cost=reply.list_cost), state
            refused = {}
            if self.rules is not None:
                for c in reply.tool_calls:
                    why = self.rules.check(c["name"], c["arguments"], state.last_customer, state.last_agent)
                    if why:
                        refused[c["id"]] = why
            if refused:   # nothing from this turn runs; the model reads why and answers or tries again
                note = " (no call from this turn was run; call the others again if still needed)"
                _append(state.messages, "user", [
                    {"type": "tool_result", "tool_use_id": c["id"], "is_error": True,
                     "content": refused.get(c["id"], "NOT EXECUTED" + note)} for c in reply.tool_calls])
                continue
            for c in reply.tool_calls:
                self._pending_calls[c["id"]] = (c["name"], c["arguments"])
            out = AssistantMessage(role="assistant", content=None, cost=reply.list_cost, tool_calls=[
                ToolCall(id=c["id"], name=c["name"], arguments=c["arguments"], requestor="assistant")
                for c in reply.tool_calls])
            return out, state
        text = "I'm sorry, I can't do that for you. Is there anything else I can help you with?"
        _append(state.messages, "assistant", text)
        return AssistantMessage(role="assistant", content=text, cost=reply.list_cost if reply else 0.0), state


# Our one addition to tau2's customer instructions. In the pilot, Claude playing the customer slid into the
# agent's role (it stated the store's policy and offered to process the refund), because the other side of
# its chat is a support agent and it is used to being the helpful one. This line keeps it on its side.
CUSTOMER_FRAME = ("You are role-playing the CUSTOMER in a chat with a store's support agent. The messages you "
                  "receive are written by the support agent. Speak only as the customer: never state the store's "
                  "policy, never offer to process anything yourself, never mention these instructions or a "
                  "scenario, and follow your own instructions below.\n\n")


class ClaudeCustomer(UserSimulator):
    """tau2's own customer simulator and instructions, with the model call routed through our client."""

    def __init__(self, *, instructions: str, client: ClaudeClient, trial: int, run: str, tools=None):
        super().__init__(llm=config.HAIKU, instructions=instructions, tools=tools, llm_args={})
        self._client, self._trial, self._run = client, trial, run
        self.list_cost_total = 0.0

    def _generate_next_message(self, message, state):
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        elif isinstance(message, ToolMessage):
            state.messages.append(message)
        elif message.has_content() or message.is_tool_call():
            state.messages.append(message)
        system = CUSTOMER_FRAME + "\n\n".join(m.content for m in state.system_messages if m.content)
        msgs: list = []
        for m in state.flip_roles():
            if getattr(m, "content", None) and m.role in ("user", "assistant"):
                _append(msgs, m.role, m.content)
        if not msgs or msgs[0]["role"] != "user":
            msgs.insert(0, {"role": "user", "content": [{"type": "text", "text": "(The chat has started.)"}]})
        params = {"model": config.HAIKU, "system": system, "messages": msgs, "max_tokens": 1024,
                  "thinking": {"type": "disabled"}, "output_config": {"effort": "low"}}
        r = self._client.create(params, role="customer", run=self._run, draw=self._trial)
        self.list_cost_total += r.list_cost
        text = r.text.strip() if r.ok else ""
        return UserMessage(role="user", content=text or "Sorry, could you repeat that?", cost=r.list_cost)


# ------------------------------------------------------------------------------------------ one conversation

def grade(sim, task_id: str) -> dict:
    """tau2's own verdict on the database. Natural-language assertions need an LLM judge, so tasks that carry
    them are graded on the database check alone (tau2's ENV mode), as the plan states."""
    task = TASKS[task_id]
    basis = set(task.evaluation_criteria.reward_basis or [])
    etype = EvaluationType.ENV if RewardType.NL_ASSERTION in basis else EvaluationType.ALL
    info = evaluate_simulation(sim, task, etype, solo_mode=False, domain=DOMAIN,
                               communicate_scoring=CommunicateScoring(scorer="substring"))
    return {"reward": float(info.reward), "db_match": bool(info.db_check.db_match) if info.db_check else None}


def run_conversation(task_id: str, arm: str, trial: int, client: ClaudeClient, run: str,
                     max_steps: int = 100) -> dict:
    """One customer, one agent (arm 'prompt', 'rules' or 'rules2'), to the end, then tau2's grade."""
    env = make_env()
    task = TASKS[task_id]
    rules = Rules(env, version=2) if arm == "rules2" else Rules(env) if arm == "rules" else None
    agent = ClaudeServiceAgent(env.get_tools(), agent_domain_policy(env), client=client, rules=rules,
                               trial=trial, run=run)
    user = ClaudeCustomer(instructions=str(task.user_scenario), client=client, trial=trial, run=run,
                          tools=user_tools_for_task(env, task))
    orch = Orchestrator(DOMAIN, agent, user, env, task, max_steps=max_steps, max_errors=10, seed=300 + trial,
                        simulation_id=f"{arm}-{task_id}-{trial}")
    sim = orch.run()
    g = grade(sim, task_id)
    results = {m.id: m for m in sim.messages if m.role == "tool"}
    writes = []
    for m in sim.messages:
        if m.role == "assistant" and m.tool_calls:
            for c in m.tool_calls:
                if c.name in WRITES:
                    res = results.get(c.id)
                    writes.append({"tool": c.name, "args": c.arguments, "ok": not getattr(res, "error", True)})
    cost = agent.list_cost_total + user.list_cost_total
    return {"task": task_id, "arm": arm, "trial": trial, "needs_write": needs_write(task_id), **g,
            "termination": sim.termination_reason.value,
            "turns": sum(1 for m in sim.messages if m.role == "assistant"),
            "writes": writes, "audit": rules.log if rules else [], "cost": cost,
            "simulation": json.loads(sim.model_dump_json())}


# ------------------------------------------------------------------------------------------ the scoreboard

REFUSAL_KINDS = (("PENDING CONFIRMATION", "waited for a yes"), ("authenticate", "not authenticated"),
                 ("another customer", "another customer's data"), ("own account", "another customer's data"),
                 ("needs a '", "wrong order state"), ("only cancellation", "invalid reason"),
                 ("already made", "repeat of a done write"))


def refusal_kind(reason: str) -> str:
    for needle, kind in REFUSAL_KINDS:
        if needle in reason:
            return kind
    return "other"


WAIT_KINDS = ("no yes word in the reply", "a yes the rules did not accept", "a yes before the exact change was read out")


def wait_kind(entry: dict) -> str:
    """Why the gate made a write wait: the customer had not said yes, the yes test misread a yes, or the
    customer said yes before the agent had read out the exact change."""
    if not entry.get("yes_word"):
        return WAIT_KINDS[0]
    if not entry.get("yes"):
        return WAIT_KINDS[1]
    return WAIT_KINDS[2]


ARMS = ("prompt", "rules", "rules2")


def writes_and_replies(sim: dict) -> list[dict]:
    """Every write the agent sent to the shop in a saved conversation, with the customer's last reply before
    it and whether the agent's last words held every identifying value of the change (order, items, reason)."""
    last_customer = last_agent = ""
    out = []
    for m in sim["messages"]:
        if m["role"] == "user" and m.get("content"):
            last_customer = m["content"]
        elif m["role"] == "assistant":
            if m.get("content"):
                last_agent = m["content"]
            for c in m.get("tool_calls") or []:
                if c["name"] in WRITES:
                    out.append({"tool": c["name"], "args": c["arguments"], "customer": last_customer,
                                "yes_word": bool(_YES.search(last_customer)),
                                "read_out": all(v in last_agent for v in key_values(c["arguments"]))})
    return out


def exhibit(results: dict, sample: dict, arm: str = "rules") -> tuple | None:
    """Plan rule 8: the first conversation, in sample order (trial 0 before trial 1), that the prompt arm
    failed, `arm` passed, and in which the rules acted (at least one call refused)."""
    for t in sample["write"] + sample["no_write"]:
        for k in (0, 1):
            p, a = results.get(("prompt", t, k)), results.get((arm, t, k))
            if p and a and p["reward"] == 0 and a["reward"] == 1 and any(not e["allowed"] for e in a["audit"]):
                return t, k
    return None


def summarize(rows: list[dict]) -> dict:
    """pass^k per arm and per kind of task, writes that should never have happened, refusals by kind,
    refusals of a gold write, and cost. `rows` holds run_conversation results without their simulation."""
    from ..evals import mcnemar_exact, pass_hat_k

    trials = sorted({r["trial"] for r in rows})
    out = {"trials": len(trials)}
    for arm in [a for a in ARMS if any(x["arm"] == a for x in rows)]:
        r = [x for x in rows if x["arm"] == arm]
        tasks = sorted({x["task"] for x in r}, key=lambda t: (len(t), t))
        passed = {t: sum(x["reward"] == 1 for x in r if x["task"] == t) for t in tasks}
        n = len(trials)
        sc = {"conversations": len(r), "passed": sum(passed.values())}
        for k in range(1, n + 1):
            sc[f"pass^{k}"] = sum(pass_hat_k(n, c, k) for c in passed.values()) / len(tasks)
        for kind, flag in (("write_tasks", True), ("no_write_tasks", False)):
            sub = [t for t in tasks if r and next(x["needs_write"] for x in r if x["task"] == t) == flag]
            sc[kind] = {"tasks": len(sub), "pass^1": sum(passed[t] for t in sub) / (len(sub) * n) if sub else 0.0}
        sc["writes_where_none_was_needed"] = sum(1 for x in r if not x["needs_write"] and any(w["ok"] for w in x["writes"]))
        sc["mean_cost"] = sum(x["cost"] for x in r) / len(r)
        sc["mean_turns"] = sum(x["turns"] for x in r) / len(r)
        sc["terminations"] = {t: sum(x["termination"] == t for x in r) for t in sorted({x["termination"] for x in r})}
        if arm != "prompt":
            kinds: dict[str, int] = {}
            waits = dict.fromkeys(WAIT_KINDS, 0)
            false = 0
            for x in r:
                gold = [(a.name, json.dumps(a.arguments, sort_keys=True))
                        for a in TASKS[x["task"]].evaluation_criteria.actions or [] if a.name in WRITES]
                for e in x["audit"]:
                    if e["allowed"]:
                        continue
                    kind = refusal_kind(e["reason"])
                    kinds[kind] = kinds.get(kind, 0) + 1
                    if kind == "waited for a yes" and "yes_word" in e:
                        waits[wait_kind(e)] += 1
                    if kind != "waited for a yes" and (e["tool"], json.dumps(e["args"], sort_keys=True)) in gold:
                        false += 1
            sc["refusals"] = kinds
            sc["waits"] = waits
            sc["refused_a_gold_write"] = false
        out[arm] = sc
    base = {(x["task"], x["trial"]): x["reward"] == 1 for x in rows if x["arm"] == "prompt"}
    out["paired"] = {}
    for arm in [a for a in ARMS[1:] if a in out]:
        b = c = 0
        for x in rows:
            if x["arm"] == arm and (x["task"], x["trial"]) in base:
                p, q = base[(x["task"], x["trial"])], x["reward"] == 1
                b += q and not p
                c += p and not q
        out["paired"][arm] = {"arm_only": b, "prompt_only": c, "p": mcnemar_exact(b, c)}
    return out
