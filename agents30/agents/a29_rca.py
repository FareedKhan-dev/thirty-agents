"""Chapter 29: root-cause investigation as a tree of hypotheses, each checked in its own short context.

When one service fails, its trouble shows up in the services it calls and in the services that call it, so the
loudest signal is often not the cause. The agent works the way incident tools now do: it proposes a few hypotheses
(a service and a kind of failure), checks each in its own short context with read-only tools, keeps the evidence for
and against in a ledger, opens new hypotheses where a check's evidence points along the service graph, and ranks the
causes from the ledger. The baseline is one agent with the same tools and the same opening, in one long context.

The sample is RCAEval (Pham and others, WWW 2025; MIT): faults injected into the Online Boutique demo shop, with its
metrics and logs. A case's folder name holds the answer, so the agents only ever see an opaque incident id.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Literal

from .. import config, fetch
from ..tools import Toolset, tool

CHAPTER = "ch29"
REPO = "https://huggingface.co/datasets/phamquiluan/RCAEval/resolve/main/"
N_ITEMS = 10
EFFORT = "medium"
MAX_REQUESTS = 16                      # the single agent's requests
MAX_CHECKS = 8                         # hypotheses the tree may check
CHECK_REQUESTS = 6                     # requests in one check (4 before the fix after item 1, D41)
# Who calls whom, measured from the spans before the fault in one incident's traces (re2ob_checkoutservice_delay_1).
# The cart, shipping, ad and redis services send no spans in this dataset, so they have no edges here.
CALLS = {"frontend": ["checkoutservice", "currencyservice", "productcatalogservice", "recommendationservice"],
         "checkoutservice": ["currencyservice", "emailservice", "paymentservice", "productcatalogservice"],
         "recommendationservice": ["productcatalogservice"]}
ERRORISH = re.compile(r"error|fail|exception|timed? ?out|refused|unavailable|deadline|panic|warn", re.I)


# ------------------------------------------------------------------------------------------ the sample and the data

def cases():
    import pandas as pd

    df = pd.read_parquet(fetch.chapter_dir(CHAPTER) / "cases.parquet")
    return df[df.dataset == "RE2-OB"]


def files(case: str, names=("metrics.parquet", "logs.parquet", "inject_time.txt")) -> None:
    """The case's metrics, logs and fault time, fetched once (traces are left out: 10 MB each)."""
    for name in names:
        if not (fetch.chapter_dir(CHAPTER) / case / name).exists():
            fetch.get_file(CHAPTER, REPO + f"{case}/{name}", f"{case}/{name}", license="MIT",
                           note="RCAEval RE2-OB incident telemetry")


def split(case: str):
    """The case's metrics before and after the fault time."""
    import pandas as pd

    files(case, ("metrics.parquet", "inject_time.txt"))
    d = fetch.chapter_dir(CHAPTER) / case
    t0 = int((d / "inject_time.txt").read_text().strip())
    m = pd.read_parquet(d / "metrics.parquet")
    return m[m.time < t0], m[m.time >= t0], t0


def ranking(before, after) -> list[str]:
    """The statistical ranking: every service scored by the largest robust z among its metrics, highest first."""
    best = {}
    for c in before.columns[1:]:
        z = robust_z(before[c], after[c])
        if z is not None:
            s = service_of(c)
            best[s] = max(best.get(s, 0.0), abs(z))
    return sorted(best, key=lambda s: -best[s])


def free_check_all() -> list[dict]:
    """No model: where the statistical ranking puts the real root cause, in all 90 RE2-OB incidents."""
    out = []
    for case, root, fault in zip(cases().case, cases().root_cause_service, cases().fault):
        rank = ranking(*split(case)[:2])
        out.append({"case": case, "fault": fault, "root": root, "first": rank[0],
                    "position": rank.index(root) + 1 if root in rank else None})
    path = fetch.chapter_dir(CHAPTER) / "free_check_all.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    return out


def sample() -> list[dict]:
    """The 5 RE2 Online Boutique incidents the statistical ranking gets wrong, and 5 drawn with seed 0 from the 85 it
    gets right (D41), in case order. The case name stays out of every prompt."""
    path = fetch.chapter_dir(CHAPTER) / "free_check_all.json"
    rows = json.loads(path.read_text(encoding="utf-8")) if path.exists() else free_check_all()
    missed = sorted(r["case"] for r in rows if r["position"] != 1)
    right = sorted(r["case"] for r in rows if r["position"] == 1)
    pick = sorted(missed + random.Random(0).sample(right, N_ITEMS - len(missed)))
    by_case = {r["case"]: r for r in rows}
    return [{"id": f"incident-{i + 1}", "case": c, "root": by_case[c]["root"], "fault": by_case[c]["fault"],
             "stats_right": by_case[c]["position"] == 1} for i, c in enumerate(pick)]


def service_of(column: str) -> str:
    return column.split("_")[0].replace("frontend-external", "frontend")


def robust_z(before, after):
    """How far the median after the fault sits from the median before, in robust spreads of the before window."""
    b, a = before.dropna(), after.dropna()
    if len(b) < 10 or len(a) < 10:
        return None
    med = b.median()
    spread = 1.4826 * (b - med).abs().median()
    if not spread > 0:
        spread = b.std() if b.std() > 0 else max(abs(med) * 0.01, 1e-9)
    return float((a.median() - med) / spread)


class Incident:
    """One incident's telemetry, split at the fault time, behind read-only questions an engineer would ask."""

    def __init__(self, case: str):
        import pandas as pd

        files(case)
        d = fetch.chapter_dir(CHAPTER) / case
        self.t0 = int((d / "inject_time.txt").read_text().strip())
        m = pd.read_parquet(d / "metrics.parquet")
        self.before, self.after = m[m.time < self.t0], m[m.time >= self.t0]
        logs = pd.read_parquet(d / "logs.parquet")
        logs["service"] = logs.container_name.astype(str)
        self.logs_before = logs[logs.timestamp < self.t0]
        self.logs_after = logs[logs.timestamp >= self.t0]
        self.minutes = (max(1, len(self.before)) / 60, max(1, len(self.after)) / 60)
        self.services = sorted({service_of(c) for c in m.columns[1:]})

    def changes(self, service: str) -> list[tuple[str, float, float, float]]:
        out = []
        for c in self.before.columns[1:]:
            if service_of(c) == service:
                z = robust_z(self.before[c], self.after[c])
                if z is not None:
                    out.append((c, float(self.before[c].median()), float(self.after[c].median()), z))
        return sorted(out, key=lambda r: -abs(r[3]))

    def errors(self, service: str) -> tuple[int, int, Counter]:
        b = self.logs_before[self.logs_before.service == service].message.astype(str)
        a = self.logs_after[self.logs_after.service == service].message.astype(str)
        eb, ea = b[b.str.contains(ERRORISH)], a[a.str.contains(ERRORISH)]
        shapes = Counter(re.sub(r"\d+", "#", re.sub(r"[0-9a-f]{8,}", "<id>", s))[:140] for s in ea)
        return len(eb), len(ea), shapes


def _num(v: float) -> str:
    return f"{v:.4g}" if abs(v) < 1e5 else f"{v:.3e}"


def _z(v: float) -> str:
    return f"{v:+.1f}" if abs(v) < 1e4 else (">+9999" if v > 0 else "<-9999")


def opening(inc: Incident) -> str:
    """What both designs are told first: the services, who calls whom, and when the incident began."""
    when = datetime.fromtimestamp(inc.t0, tz=timezone.utc).strftime("%H:%M:%S UTC")
    calls = "; ".join(f"{a} calls {', '.join(b)}" for a, b in CALLS.items())
    return (f"An incident began at {when}. Telemetry covers about {inc.minutes[0]:.0f} minutes before it and "
            f"{inc.minutes[1]:.0f} minutes after.\nServices: {', '.join(inc.services)}.\nCalls seen in traces: {calls}. "
            "The cart, shipping, ad and redis services send no traces, so their calls are not shown.")


def overview(inc: Incident) -> str:
    """Every service's largest metric change and its error-like log lines, before and after."""
    rows = []
    for s in inc.services:
        ch = inc.changes(s)
        eb, ea, _ = inc.errors(s)
        top = f"{ch[0][0]} {_num(ch[0][1])} -> {_num(ch[0][2])} (z {_z(ch[0][3])})" if ch else "no metrics"
        rows.append(f"{s}: largest change {top}; error-like log lines {eb} before, {ea} after")
    return "\n".join(rows)


def statistical_ranking(inc: Incident) -> list[str]:
    """The free baseline: services ranked by their largest robust z among all their metrics."""
    return ranking(inc.before, inc.after)


# ------------------------------------------------------------------------------------------ the tools

def toolset(inc: Incident, state: dict, finish: str) -> Toolset:
    """The read-only tools both designs use, and the one that ends the work (answer or verdict)."""

    @tool
    def metric_changes(service: str) -> str:
        """Every metric of one service: its median before and after the incident began, and the robust z of the change.

        service: a service name from the list
        """
        if service not in inc.services:
            return f"unknown service; choose one of: {', '.join(inc.services)}"
        rows = inc.changes(service)
        return "\n".join(f"{c}: before {_num(b)}, after {_num(a)}, z {_z(z)}" for c, b, a, z in rows) or "no metrics"

    @tool
    def log_changes(service: str) -> str:
        """One service's log lines per minute before and after, its error-like lines, and the commonest after.

        service: a service name from the list
        """
        if service not in inc.services:
            return f"unknown service; choose one of: {', '.join(inc.services)}"
        nb = (inc.logs_before.service == service).sum() / inc.minutes[0]
        na = (inc.logs_after.service == service).sum() / inc.minutes[1]
        eb, ea, shapes = inc.errors(service)
        top = "\n".join(f"  {n} x {s}" for s, n in shapes.most_common(5))
        return (f"log lines per minute: {nb:.1f} before, {na:.1f} after\nerror-like lines: {eb} before, {ea} after"
                + (f"\ncommonest error-like lines after:\n{top}" if top else ""))

    @tool
    def search_logs(service: str, pattern: str) -> str:
        """Count one service's log lines containing a word or phrase, before and after, with examples after.

        service: a service name from the list
        pattern: plain text to look for, not case sensitive
        """
        b = inc.logs_before[inc.logs_before.service == service].message.astype(str)
        a = inc.logs_after[inc.logs_after.service == service].message.astype(str)
        hb = b[b.str.contains(pattern, case=False, regex=False)]
        ha = a[a.str.contains(pattern, case=False, regex=False)]
        ex = "\n".join(f"  {s[:160]}" for s in ha.head(3))
        return f"{len(hb)} lines before, {len(ha)} after" + (f"\nexamples after:\n{ex}" if ex else "")

    @tool
    def answer(services: list[str], reason: str) -> str:
        """Give the final answer: up to three services where the fault most likely started, most likely first.

        services: service names, most likely first
        reason: one or two sentences
        """
        state["answer"], state["reason"] = [s for s in services if isinstance(s, str)][:3], reason
        return "done"

    @tool
    def verdict(status: Literal["supported", "refuted", "inconclusive"], evidence_for: str, evidence_against: str,
                next_to_check: list[str]) -> str:
        """Give the verdict on the hypothesis you were asked to check.

        status: supported, refuted or inconclusive
        evidence_for: one or two sentences with the numbers that support it, or empty
        evidence_against: one or two sentences with the numbers against it, or empty
        next_to_check: up to two services the evidence points to next, or empty
        """
        state["verdict"] = {"status": status, "for": evidence_for, "against": evidence_against,
                            "next": [s for s in next_to_check if s in inc.services][:2]}
        return "done"

    read = [metric_changes, log_changes, search_logs]
    return Toolset(read + [answer if finish == "answer" else verdict])


def loop(client, system: str, first: str, tools: Toolset, state: dict, key: str, budget: int, role: str,
         run: str) -> tuple[list, list]:
    """A plain tool loop that stops when the finishing tool has filled `state[key]` or the budget runs out."""
    msgs, replies, calls = [{"role": "user", "content": first}], [], []
    for _ in range(budget):
        r = client.create({"model": config.HAIKU, "system": system, "messages": list(msgs), "max_tokens": 8000,
                           "output_config": {"effort": EFFORT}, "tools": tools.claude(),
                           "cache_control": {"type": "ephemeral"}}, role=role, run=run)
        replies.append(r)
        msgs.append({"role": "assistant", "content": r.content})
        if r.stop_reason != "tool_use":
            msgs.append({"role": "user", "content": "Use the tools, and finish with the " + (
                "answer" if key == "answer" else "verdict") + " tool."})
            continue
        results = []
        for call in r.tool_calls:
            text, is_error = tools.run(call["name"], call["arguments"])
            calls.append({"name": call["name"], "args": call["arguments"], "result": text[:400]})
            results.append({"type": "tool_result", "tool_use_id": call["id"], "content": text,
                            **({"is_error": True} if is_error else {})})
        msgs.append({"role": "user", "content": results})
        if state.get(key) is not None:
            break
    return replies, calls


def _usage(replies: list) -> dict:
    return {"requests": len(replies), "usd": sum(r.list_cost for r in replies),
            "seconds": sum(r.latency_s for r in replies),
            "input_tokens": sum((r.usage or {}).get("input_tokens", 0) + (r.usage or {}).get(
                "cache_read_input_tokens", 0) + (r.usage or {}).get("cache_creation_input_tokens", 0)
                for r in replies),
            "output_tokens": sum((r.usage or {}).get("output_tokens", 0) for r in replies)}


# ------------------------------------------------------------------------------------------ the two designs

SRE = ("You investigate an incident in an online shop built from microservices. A fault in one service shows up in "
       "the services it calls and in the services that call it, so the loudest signal is not always where the fault "
       "started. A caller waits for the services it calls, so a slower callee explains at most as much of its "
       "caller's slowdown as its own latency rose, in seconds: compare changes by their size, since a z score only "
       "says how unusual a change is for that metric. Work from the numbers and log lines the tools return.")
SINGLE = SRE + (" Find the service where the fault started, then call answer with up to three services, most likely "
                "first.")


def single(client, inc: Incident, run: str) -> dict:
    """The baseline: one agent, every tool, one context."""
    state = {"answer": None}
    first = opening(inc) + "\n\nEvery service's largest change:\n" + overview(inc)
    replies, calls = loop(client, SINGLE, first, toolset(inc, state, "answer"), state, "answer", MAX_REQUESTS,
                          "single", run)
    return {"answer": state["answer"] or [], "reason": state.get("reason", ""), "calls": calls, **_usage(replies)}


PROPOSE = SRE + (" Propose three to five hypotheses for where the fault started, each a service and the kind of "
                 "failure you suspect, most likely first.")
PROPOSE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["hypotheses"],
                  "properties": {"hypotheses": {"type": "array", "items": {
                      "type": "object", "additionalProperties": False, "required": ["service", "failure"],
                      "properties": {"service": {"type": "string"}, "failure": {"type": "string"}}}}}}
CHECK = SRE + (" You check one hypothesis about where the fault started. Look at that service and at the services "
               "next to it in the call graph. Call it supported when its own change is larger than anything the "
               "services it calls or its callers can explain, refuted when the numbers show another service explains "
               "it, inconclusive otherwise. Keep the evidence short, with the numbers that decide it. Finish with the "
               "verdict tool, naming up to two services the evidence points to next.")
RANK = SRE + (" Below is a ledger of hypotheses, each checked separately, with the evidence for and against. Weigh "
              "the numbers in the evidence as well as the verdicts, and rank up to three services where the fault "
              "most likely started, most likely first.")
RANK_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["services", "reason"],
               "properties": {"services": {"type": "array", "items": {"type": "string"}},
                              "reason": {"type": "string"}}}


def tree(client, inc: Incident, run: str) -> dict:
    """The agent: propose hypotheses, check each in its own context, follow the evidence along the graph, rank."""
    first = opening(inc) + "\n\nEvery service's largest change:\n" + overview(inc)
    r0 = client.create({"model": config.HAIKU, "system": PROPOSE, "messages": [{"role": "user", "content": first}],
                        "max_tokens": 4000, "output_config": {"effort": EFFORT, "format": {
                            "type": "json_schema", "schema": PROPOSE_SCHEMA}}}, role="propose", run=run)
    queue = [h for h in (r0.json() or {}).get("hypotheses") or [] if h.get("service") in inc.services]
    replies, ledger, seen = [r0], [], set()
    while queue and len(ledger) < MAX_CHECKS:
        h = queue.pop(0)
        if h["service"] in seen:
            continue
        seen.add(h["service"])
        state = {"verdict": None}
        ask = (opening(inc) + f"\n\nHypothesis to check: the fault started in {h['service']} "
               f"({h.get('failure') or 'a failure'}).")
        rs, calls = loop(client, CHECK, ask, toolset(inc, state, "verdict"), state, "verdict", CHECK_REQUESTS,
                         "check", run)
        replies += rs
        v = state["verdict"] or {"status": "inconclusive", "for": "", "against": "no verdict", "next": []}
        ledger.append({"service": h["service"], "failure": h.get("failure", ""), **v, "calls": calls})
        queue += [{"service": s, "failure": f"suggested by the check of {h['service']}"}
                  for s in v["next"] if s not in seen]
    text = "\n".join(f"- {x['service']} ({x['failure']}): {x['status']}. For: {x['for'] or '-'}. Against: "
                     f"{x['against'] or '-'}" for x in ledger)
    r1 = client.create({"model": config.HAIKU, "system": RANK,
                        "messages": [{"role": "user", "content": opening(inc) + "\n\nLedger:\n" + text}],
                        "max_tokens": 4000, "output_config": {"effort": EFFORT, "format": {
                            "type": "json_schema", "schema": RANK_SCHEMA}}}, role="rank", run=run)
    got = r1.json() or {}
    replies.append(r1)
    return {"answer": [s for s in got.get("services") or [] if isinstance(s, str)][:3], "reason": got.get("reason", ""),
            "proposed": [h["service"] for h in (r0.json() or {}).get("hypotheses") or []], "ledger": ledger,
            **_usage(replies)}


# ------------------------------------------------------------------------------------------ the free check and the run

def canon(name: str, services: list[str]) -> str:
    """A named service as the telemetry names it: 'Checkout service' and 'checkoutservice (delay)' are checkoutservice."""
    s = re.sub(r"[^a-z]", "", name.lower())
    for svc in sorted(services, key=len, reverse=True):
        if re.sub(r"[^a-z]", "", svc) in s:
            return svc
    return s


def hit(answer: list[str], root: str, services: list[str]) -> tuple[bool, bool]:
    """Is the real root cause first, and is it among the first three?"""
    names = [canon(a, services) for a in answer]
    return bool(names) and names[0] == root, root in names[:3]


def free_check(items: list[dict]) -> list[dict]:
    """No model: where the statistical ranking puts the real root cause, for each sampled incident."""
    out = []
    for it in items:
        rank = statistical_ranking(Incident(it["case"]))
        out.append({"id": it["id"], "fault": it["fault"], "root": it["root"], "first": rank[0],
                    "position": rank.index(it["root"]) + 1 if it["root"] in rank else None})
    fetch.chapter_dir(CHAPTER).joinpath("free_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8",
                                                                     newline="\n")
    return out


def run_designs(client, run: str = "main", first_only: bool = False) -> dict:
    items = sample()[:1] if first_only else sample()
    for it in items:                       # fetched one at a time, before any thread starts
        files(it["case"])

    def one(it):
        inc = Incident(it["case"])
        res = {"stats": statistical_ranking(inc)[:3], "single": single(client, inc, f"{run}-single"),
               "tree": tree(client, inc, f"{run}-tree")}
        for d in ("stats", "single", "tree"):
            ans = res[d] if d == "stats" else res[d]["answer"]
            res[f"{d}_hit"] = hit(ans, it["root"], inc.services)
        return res

    with ThreadPoolExecutor(max_workers=5) as pool:
        done = list(pool.map(one, items))
    res = {"items": {it["id"]: {**it, **r} for it, r in zip(items, done)}}
    (config.RUNS / "results" / ("ch29_first.json" if first_only else "ch29.json")).write_text(
        json.dumps(res, indent=1, default=str), encoding="utf-8", newline="\n")
    return res
