"""Chapter 29's parts: the robust score and ranking, answer matching, and the hypothesis tree with a scripted model."""

import json

import pandas as pd

from agents30 import clients
from agents30.agents import a29_rca as ch
from agents30.clients import ClaudeClient
from tests.conftest import FakeSDK, claude_msg


def tiny_incident() -> ch.Incident:
    """Checkout slows down; the email service it calls looks loudest on its own latency."""
    t = list(range(0, 40))
    base = {"time": t, "checkoutservice_latency-90": [0.2 + 0.05 * (i % 3) for i in range(20)] + [4.0] * 20,
            "emailservice_latency-90": [0.005 + 0.0001 * (i % 3) for i in range(20)] + [0.22] * 20,
            "frontend_latency-90": [0.2] * 40}
    m = pd.DataFrame(base)
    logs = pd.DataFrame({"timestamp": [5, 25, 26], "service": ["checkoutservice"] * 3,
                         "message": ["ok", "rpc error: deadline exceeded", "rpc error: deadline exceeded"]})
    inc = object.__new__(ch.Incident)
    inc.t0, inc.before, inc.after = 20, m[m.time < 20], m[m.time >= 20]
    inc.logs_before, inc.logs_after = logs[logs.timestamp < 20], logs[logs.timestamp >= 20]
    inc.minutes, inc.services = (1, 1), ["checkoutservice", "emailservice", "frontend"]
    return inc


def test_the_statistical_ranking_follows_the_loudest_robust_change():
    inc = tiny_incident()
    assert ch.statistical_ranking(inc)[0] == "emailservice"           # the loudest change, not the cause
    assert ch.robust_z(pd.Series([1.0] * 20), pd.Series([2.0] * 20)) == 100.0     # flat before: 1% of the median
    assert ch.hit(["Checkout service (network delay)", "emailservice"], "checkoutservice",
                  inc.services) == (True, True)


def test_the_tree_checks_each_hypothesis_alone_and_follows_where_the_evidence_points():
    clients.set_spend_ok(True)
    inc = tiny_incident()
    script = [claude_msg(json.dumps({"hypotheses": [{"service": "emailservice", "failure": "slow responses"}]})),
              claude_msg(None, tool_uses=[("metric_changes", {"service": "emailservice"})], stop="tool_use"),
              claude_msg(None, tool_uses=[("verdict", {"status": "refuted", "evidence_for": "",
                                                       "evidence_against": "only its caller's calls slowed",
                                                       "next_to_check": ["checkoutservice"]})], stop="tool_use"),
              claude_msg(None, tool_uses=[("verdict", {"status": "supported", "evidence_for": "p90 0.2 to 4.0",
                                                       "evidence_against": "", "next_to_check": []})],
                         stop="tool_use"),
              claude_msg(json.dumps({"services": ["checkoutservice"], "reason": "its own latency"}))]
    sdk = FakeSDK(script)
    out = ch.tree(ClaudeClient("ch29", sdk=sdk), inc, "t")
    assert [(x["service"], x["status"]) for x in out["ledger"]] == [("emailservice", "refuted"),
                                                                     ("checkoutservice", "supported")]
    assert out["answer"] == ["checkoutservice"] and out["requests"] == 5
    assert "z" in out["ledger"][0]["calls"][0]["result"]                # the check saw the metric table
    assert len(sdk.messages.calls[3]["messages"]) == 1                 # the second check starts a fresh context
