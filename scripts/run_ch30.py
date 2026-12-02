"""Chapter 30: the scheduled watch agent on Managed Agents.

  smoke      one replayed run on its own state store (known before Nov 10, run at Nov 11 13:00 UTC)
  backtest   the 30 replayed runs of the window, in order, on the backtest state store
  deploy     freeze the live baseline and create the two scheduled deployments (once)
  status     what each state store holds now (free: reads only)
  crons      print the live schedule in cron form (free)
  collect    after Dec 14: runs, sessions, store history, releases, NVD gold, scores; then pause both deployments

Paid steps need AGENTS30_SPEND_OK=1. Every session is saved under runs/hosted/ch30/ and in the ledger.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents30 import config, fetch, hosted  # noqa: E402
from agents30.agents import a30_watch as ch  # noqa: E402
from agents30.store import Ledger  # noqa: E402

OUT = config.RUNS / "ch30"


def show(done: dict) -> None:
    calls = hosted.tool_calls(done)
    print(f"    stop {done['stop']}, ${done['cost']:.4f}, {len(calls)} tool calls: "
          f"{[c['name'] for c in calls]}")
    print(f"    last words: {hosted.final_text(done)[:300]}")


def state_summary(store_id: str) -> dict:
    mems = hosted.memories(store_id)
    alerts = sorted(m["path"] for m in mems if m["path"].startswith("/alerts/"))
    seen = next((m["content"] for m in mems if m["path"] == "/seen.txt"), "")
    log = next((m["content"] for m in mems if m["path"] == "/runs.log"), "")
    return {"alerts": alerts, "seen": len(seen.split()), "runs_log": log.strip().splitlines()}


def smoke() -> None:
    rel = fetch.load_json(ch.CHAPTER, "kev_releases.json")
    known_before = dt.datetime(2026, 11, 10, tzinfo=dt.timezone.utc)
    ids = ch.setup("smoke", ch.baseline_ids(rel, known_before))
    feed = next(r for r in rel["releases"] if r["version"] == "2026.11.10" and r["sha"])
    text = ch.run_message(ch.MIRROR_RAW.format(sha=feed["sha"]), ch.STATE_STORES["smoke"], "2026-11-11T13:00Z")
    print(f"  smoke run: {text}")
    done = hosted.run_session(ch.CHAPTER, "smoke", agent=ids["agent"], environment_id=ids["environment"],
                              resources=ids["resources"], text=text, budget_usd=ch.SESSION_BUDGET_USD,
                              title="kev-watch smoke")
    show(done)
    print(f"  state after: {json.dumps(state_summary(ids['state_store']), indent=1)}")


def backtest() -> None:
    rel = fetch.load_json(ch.CHAPTER, "kev_releases.json")
    ids = ch.setup("backtest", ch.baseline_ids(rel, ch.WINDOW_START))
    plan = ch.backtest_plan(rel)
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT / "backtest_runs.json"
    done_runs = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
    finished = {r["time"] for r in done_runs}
    for step in plan:
        if step["time"] in finished:
            continue
        text = ch.run_message(step["feed"], ch.STATE_STORES["backtest"], step["time"])
        print(f"  {step['time']}  release {step['release']}{'  (retry)' if step['retry'] else ''}", flush=True)
        done = hosted.run_session(ch.CHAPTER, "backtest", agent=ids["agent"], environment_id=ids["environment"],
                                  resources=ids["resources"], text=text, budget_usd=ch.SESSION_BUDGET_USD,
                                  title=f"kev-watch replay {step['time']}")
        show(done)
        done_runs.append({**step, "session": done["session"]["id"], "stop": done["stop"], "cost": done["cost"]})
        log_path.write_text(json.dumps(done_runs, indent=1), encoding="utf-8", newline="\n")
        if done["stop"] not in ("end_turn",):
            raise SystemExit(f"run stopped with {done['stop']}; read the saved session before going on")
    print(f"  backtest done: {len(done_runs)} runs, ${sum(r['cost'] for r in done_runs):.4f}; "
          f"chapter total ${Ledger.at().spent('claude', ch.CHAPTER):.4f}")


LIVE_START = dt.date(2026, 12, 1)
LIVE_DAYS = 14


def live_crons() -> dict:
    """The live schedule in cron form: a run each day at 13:00 UTC except the drawn skip day, and one retry two
    hours after the scheduled run on the drawn retry day."""
    d = ch.draw_disruptions(LIVE_DAYS, 1, 1)
    days = [LIVE_START + dt.timedelta(days=i) for i in range(LIVE_DAYS) if i not in d["skip"]]
    assert all(x.month == 12 for x in days)
    runs = []
    for x in days:   # collapse the day list into cron ranges
        if runs and x.day == runs[-1][1] + 1:
            runs[-1][1] = x.day
        else:
            runs.append([x.day, x.day])
    spans = ",".join(f"{a}" if a == b else f"{a}-{b}" for a, b in runs)
    retry = LIVE_START + dt.timedelta(days=d["retry"][0])
    return {"daily": f"0 {ch.RUN_HOUR} {spans} 12 *", "retry": f"0 {ch.RUN_HOUR + 2} {retry.day} 12 *",
            "disruptions": d}


def deploy() -> None:
    """Freeze the live baseline from CISA's current feed and create the two scheduled deployments."""
    import httpx

    path = OUT / "live.json"
    if path.exists():
        raise SystemExit(f"{path.name} exists: the live deployments were already created")
    feed = httpx.get(ch.FEED, headers=fetch.UA, timeout=120, follow_redirects=True).raise_for_status()
    data = feed.json()
    baseline = sorted(v["cveID"] for v in data["vulnerabilities"])
    ids = ch.setup("live", baseline)
    crons = live_crons()
    text = ch.run_message(ch.FEED, ch.STATE_STORES["live"], None)
    budget = {"type": "limit", "max_list_cost": {"amount": str(round(ch.SESSION_BUDGET_USD * 100)), "currency": "USD"}}
    made = {}
    for name in ("daily", "retry"):
        d = hosted.sdk().beta.deployments.create(
            name=f"kev-watch {name}", agent={"type": "agent", "id": ids["agent"][0], "version": ids["agent"][1]},
            environment_id=ids["environment"], resources=ids["resources"], budget=budget,
            initial_events=[{"type": "user.message", "content": [{"type": "text", "text": text}]}],
            schedule={"type": "cron", "expression": crons[name], "timezone": "UTC"})
        made[name] = d.model_dump(mode="json")
        print(f"  {name}: {d.id}, {crons[name]}, next {d.schedule.upcoming_runs_at[:3]}")
    path.write_text(json.dumps({"baseline_version": data["catalogVersion"], "baseline_released": data["dateReleased"],
                                "baseline_count": len(baseline), "crons": crons, "message": text, "ids": ids,
                                "deployments": made}, indent=1), encoding="utf-8", newline="\n")
    print(f"  baseline {data['catalogVersion']} ({len(baseline)} IDs) frozen; written to {path.name}")


def status() -> None:
    ids = json.loads(hosted.IDS.read_text(encoding="utf-8")) if hosted.IDS.exists() else {}
    for phase, name in ch.STATE_STORES.items():
        key = f"memory_store:{name}"
        if key in ids:
            print(f"  {phase}: {json.dumps(state_summary(ids[key]['id']), indent=1)}")


def collect() -> None:
    """After the live window (from Dec 15): every run and session, the store's history, the window's releases and
    their NVD gold, both designs scored on the real run times; then both deployments are paused."""
    live = json.loads((OUT / "live.json").read_text(encoding="utf-8"))
    runs, sessions = [], []
    for name, d in live["deployments"].items():
        for r in hosted.sdk().beta.deployment_runs.list(deployment_id=d["id"]):
            r = r.model_dump(mode="json")
            runs.append({"deployment": name, **r})
            if r.get("session_id") and not hosted.saved_path(ch.CHAPTER, r["session_id"]).exists():
                done = hosted.wait(r["session_id"], timeout_s=60)
                done["cost"] = hosted.record(ch.CHAPTER, "live", done)
                sessions.append(done)
    runs.sort(key=lambda r: r["created_at"])
    (OUT / "live_runs.json").write_text(json.dumps(runs, indent=1), encoding="utf-8", newline="\n")
    st = live["ids"]["state_store"]
    versions, mems = hosted.memory_versions(st), hosted.memories(st)
    (OUT / "live_versions.json").write_text(json.dumps(versions, indent=1), encoding="utf-8", newline="\n")
    (OUT / "live_memories.json").write_text(json.dumps(mems, indent=1), encoding="utf-8", newline="\n")
    rel = ch.fetch_releases()
    fetch.save_json(ch.CHAPTER, "kev_releases_live.json", rel, source=ch.MIRROR_ATOM + " and " + ch.FEED,
                    license="CC0 1.0", note="releases fetched after the live window")
    start = dt.datetime.fromisoformat(live["baseline_released"].replace("Z", "+00:00"))
    nvd = ch.fetch_nvd_kev(start.date(), dt.date.today())
    fetch.save_json(ch.CHAPTER, "nvd_kev_cves_live.json", nvd, source=ch.NVD, license="public domain; " + ch.NVD_NOTICE,
                    note="KEV CVEs added from the live baseline's release day on")
    data = fetch.load_json(ch.CHAPTER, "watch_data.json")
    wpairs = {tuple(x.split(":")) for w in data["watchlist"] for x in w["cpe"]}
    pairs = {c["id"]: ch.cpe_pairs(c) for c in nvd}
    window = []
    for r in rel["releases"]:
        if ch.release_time(r) > start:
            for cid in r["new"]:
                e = dict(rel["entries"][cid], released=r["dateReleased"], version=r["version"])
                e["gold"] = ch.family_match(pairs[cid], wpairs) if pairs.get(cid) else None
                window.append(e)
    ok = [r for r in runs if r.get("session_id")]
    times = [{"session": r["session_id"], "time": r["created_at"]} for r in ok]
    seen = next((m["content"] for m in mems if m["path"] == "/seen.txt"), "")
    score = ch.score_agent(window, rel["releases"], times, versions, seen)
    ts = [dt.datetime.fromisoformat(r["created_at"].replace("Z", "+00:00")) for r in ok]
    reach = ch.visible_at(rel["releases"], max(ts))
    win = [e for e in window if e["cveID"] in reach]
    gold = {e["cveID"] for e in win if e["gold"]}
    naive = {"all": ch.tally(ch.stateless(win, rel["releases"], ts)),
             "gold": ch.tally(ch.stateless(win, rel["releases"], ts), gold)}
    (OUT / "live_scores.json").write_text(json.dumps({"window": window, "agent": score, "stateless": naive,
                                                      "failed_runs": [r for r in runs if not r.get("session_id")]},
                                                     indent=1), encoding="utf-8", newline="\n")
    for d in live["deployments"].values():
        hosted.sdk().beta.deployments.pause(d["id"])
    print(f"  {len(runs)} runs ({len(ok)} with a session), {len(sessions)} new sessions recorded; agent: "
          f"{ {k: v for k, v in score.items() if k not in ('rows', 'run_times')} }; stateless: {naive}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("smoke", "backtest", "deploy", "status", "crons", "collect"))
    step = ap.parse_args().step
    if step == "crons":
        print(live_crons())
    else:
        {"smoke": smoke, "backtest": backtest, "deploy": deploy, "status": status, "collect": collect}[step]()
