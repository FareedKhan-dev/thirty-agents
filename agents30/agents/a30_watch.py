"""Chapter 30: a scheduled watch agent that keeps state across runs.

A team wants to hear, once, about every newly exploited vulnerability that touches a product it runs. CISA's Known
Exploited Vulnerabilities catalog (KEV, CC0) is the feed. A job wakes on a schedule, reads the feed, and alerts on new
entries that match the team's watchlist. Nobody asks it to run, so it must get two things right on its own: an entry
must never be missed, even when a run is skipped, and never alerted twice, even when a run is retried or drifts.

The naive job is stateless: each run alerts on entries added in the last 24 hours. The agent keeps state across runs
in a memory store: the IDs it has processed and one alert file per match. Matching an entry to the watchlist is a part,
done by the model; the headline is the state.

Stage 0 (free) builds the data and replays both designs over a month of the catalog's real release history:
- releases: every catalog release from the CISA mirror's commit feed, with CISA's own release time;
- watchlist: 40 products drawn with seed 0 from endoflife.date (MIT) whose CPE appeared in a KEV entry in the 12 months
  before the replay window, according to NVD;
- gold: a window entry matches when NVD's CPEs for that CVE share vendor and product with a watchlist product.
This product uses the NVD API but is not endorsed or certified by the NVD.
"""

from __future__ import annotations

import datetime as dt
import json
import random
import re
import time

import httpx

from .. import config, fetch

CHAPTER = "ch30"
FEED = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"
MIRROR_ATOM = "https://github.com/cisagov/kev-data/commits/develop.atom"
MIRROR_RAW = "https://raw.githubusercontent.com/cisagov/kev-data/{sha}/known_exploited_vulnerabilities.json"
EOL_FULL = "https://endoflife.date/api/v1/products/full"
NVD = "https://services.nvd.nist.gov/rest/json/cves/2.0"
NVD_NOTICE = "This product uses the NVD API but is not endorsed or certified by the NVD."

UTC = dt.timezone.utc
# the replay window: 30 days, one run a day; the watchlist may only use KEV entries added before it
WINDOW_START = dt.datetime(2026, 10, 31, tzinfo=UTC)
WINDOW_DAYS = 30
WATCH_FROM = dt.date(2025, 10, 31)     # the 12 months before the window, for drawing the watchlist
RUN_HOUR = 13                           # 13:00 UTC, before CISA's usual release hours; see the free check
WATCHLIST_SIZE = 40
FIELDS = ("cveID", "vendorProject", "product", "vulnerabilityName", "dateAdded")


def _client() -> httpx.Client:
    return httpx.Client(headers=fetch.UA, timeout=180, follow_redirects=True)


# ------------------------------------------------------------------------------------------ releases

def mirror_commits() -> list[dict]:
    """The mirror's recent commits (its public feed holds the last 20), newest first: sha, time, title."""
    text = _client().get(MIRROR_ATOM).raise_for_status().text
    out = []
    for e in re.findall(r"<entry>(.*?)</entry>", text, flags=re.S):
        sha = re.search(r"Commit/([0-9a-f]{40})", e)
        out.append({"sha": sha.group(1) if sha else None,
                    "committed": re.search(r"<updated>([^<]+)</updated>", e).group(1),
                    "title": " ".join(re.search(r"<title>\s*(.*?)\s*</title>", e, flags=re.S).group(1).split())})
    return out


def fetch_releases() -> dict:
    """Every distinct catalog release the mirror's feed reaches back to, plus CISA's current feed.

    Returns {"releases": [...oldest first...], "entries": {cveID: fields}}. Each release keeps CISA's own release
    time (`dateReleased` inside the file), its version, its count and the IDs new in it. The raw files are not kept;
    their sha256 values go into the manifest, so the same bytes can be fetched again from the mirror at that commit.
    """
    c = _client()
    commits = [x for x in mirror_commits() if x["sha"] and x["title"].startswith("Add Updated KEV Files")]
    snaps = []
    for x in reversed(commits):   # oldest first
        r = c.get(MIRROR_RAW.format(sha=x["sha"])).raise_for_status()
        snaps.append((x, r.content))
    cur = c.get(FEED).raise_for_status()
    snaps.append(({"sha": None, "committed": None, "title": "CISA feed"}, cur.content))
    releases, entries, seen = [], {}, set()
    man = fetch.manifest(CHAPTER)
    for meta, raw in snaps:
        data = json.loads(raw)
        ids = {v["cveID"] for v in data["vulnerabilities"]}
        if releases and data["dateReleased"] == releases[-1]["dateReleased"]:
            continue   # the same release committed twice
        for v in data["vulnerabilities"]:
            entries.setdefault(v["cveID"], {k: v[k] for k in FIELDS})
        new = sorted(ids - seen) if seen else []
        releases.append({"version": data["catalogVersion"], "dateReleased": data["dateReleased"],
                         "count": data["count"], "sha": meta["sha"], "committed": meta["committed"],
                         "new": new, "sha256": fetch.sha256_bytes(raw)})
        seen |= ids
        man.setdefault("snapshots", {})[data["catalogVersion"]] = {
            "url": MIRROR_RAW.format(sha=meta["sha"]) if meta["sha"] else FEED, "sha256": releases[-1]["sha256"],
            "bytes": len(raw), "license": "CC0 1.0"}
    fetch.save_manifest(CHAPTER, man)
    return {"releases": releases, "entries": entries}


def release_time(r: dict) -> dt.datetime:
    return dt.datetime.fromisoformat(r["dateReleased"].replace("Z", "+00:00"))


# ------------------------------------------------------------------------------------------ NVD and endoflife.date

def fetch_nvd_kev(start: dt.date, end: dt.date) -> list[dict]:
    """CVEs that CISA added to KEV between start and end (inclusive), with NVD's configurations. NVD allows at most
    120 days per query and asks clients without a key to wait about 6 seconds between requests."""
    c, out, day = _client(), [], start
    while day <= end:
        stop = min(day + dt.timedelta(days=119), end)
        params = {"hasKev": "", "kevStartDate": f"{day}T00:00:00.000Z", "kevEndDate": f"{stop}T23:59:59.999Z",
                  "resultsPerPage": 2000}
        for attempt in range(5):
            r = c.get(NVD, params=params)
            if r.status_code == 200:
                break
            time.sleep(10 * (attempt + 1))
        r.raise_for_status()
        out += [v["cve"] for v in r.json()["vulnerabilities"]]
        day = stop + dt.timedelta(days=1)
        time.sleep(6.5)
    return out


def cpe_pairs(cve: dict) -> set[tuple[str, str]]:
    """The (vendor, product) pairs NVD marks vulnerable in a CVE's configurations. A configuration also names the
    platforms a product runs on (an operating system, say) with vulnerable set to false; those are left out."""
    pairs = set()
    for conf in cve.get("configurations") or []:
        for node in conf.get("nodes") or []:
            for m in node.get("cpeMatch") or []:
                parts = m["criteria"].split(":")
                if m.get("vulnerable") and len(parts) > 4:
                    pairs.add((parts[3].lower(), parts[4].lower()))
    return pairs


def family_match(pairs: set[tuple[str, str]], watch: set[tuple[str, str]]) -> bool:
    """A CVE affects a watched product when the vendor is the same and NVD's product is the watched product, or one
    of its versions: NVD often puts the version in the product name (office_2021, office_2024 for office)."""
    return any(v == wv and (p == wp or p.startswith(wp + "_")) for v, p in pairs for wv, wp in watch)


def eol_pairs(product: dict) -> set[tuple[str, str]]:
    """The (vendor, product) pairs in an endoflife.date product's CPE identifiers (both CPE formats)."""
    pairs = set()
    for i in product.get("identifiers") or []:
        if i.get("type") != "cpe":
            continue
        cid = i["id"]
        parts = cid.split(":")
        if cid.startswith("cpe:2.3:") and len(parts) > 4:
            pairs.add((parts[3].lower(), parts[4].lower()))
        elif cid.startswith("cpe:/") and len(parts) > 3:
            pairs.add((parts[2].lower(), parts[3].lower()))
    return pairs


# ------------------------------------------------------------------------------------------ Stage 0 data

def build_data(force: bool = False) -> dict:
    """Fetch once and save: the releases, the products, NVD's KEV CVEs; then draw the watchlist and the gold."""
    if not force and (fetch.chapter_dir(CHAPTER) / "watch_data.json").exists():
        return fetch.load_json(CHAPTER, "watch_data.json")
    rel = fetch_releases()
    fetch.save_json(CHAPTER, "kev_releases.json", rel, source=MIRROR_ATOM + " and " + FEED, license="CC0 1.0",
                    note="every catalog release the mirror's commit feed reaches, with CISA's release time")
    eol_path = fetch.get_file(CHAPTER, EOL_FULL, "eol_products_full.json", license="MIT",
                              note="endoflife.date products with their identifiers; descriptions unused")
    products = json.loads(eol_path.read_text(encoding="utf-8"))["result"]
    last_day = (WINDOW_START + dt.timedelta(days=WINDOW_DAYS)).date()
    nvd = fetch_nvd_kev(WATCH_FROM, last_day)
    fetch.save_json(CHAPTER, "nvd_kev_cves.json", nvd, source=NVD, license="public domain (NVD); " + NVD_NOTICE,
                    note=f"KEV CVEs added {WATCH_FROM} to {last_day}, queried with hasKev and kevStartDate")
    data = draw(rel, products, nvd)
    fetch.save_json(CHAPTER, "watch_data.json", data, source="built from the three files above",
                    license="CC0 1.0 / MIT / public domain", note="watchlist, window entries and gold")
    return data


def redraw() -> dict:
    """Recompute the watchlist and the gold from the saved files, with no network call."""
    rel = fetch.load_json(CHAPTER, "kev_releases.json")
    products = fetch.load_json(CHAPTER, "eol_products_full.json")["result"]
    data = draw(rel, products, fetch.load_json(CHAPTER, "nvd_kev_cves.json"))
    fetch.save_json(CHAPTER, "watch_data.json", data, source="built from the three files above",
                    license="CC0 1.0 / MIT / public domain", note="watchlist, window entries and gold")
    return data


def draw(rel: dict, products: list[dict], nvd: list[dict], seed: int = config.SEED) -> dict:
    """The watchlist (from the 12 months before the window only) and the window's entries with their gold match."""
    added = {c["id"]: c.get("cisaExploitAdd") for c in nvd}
    pairs = {c["id"]: cpe_pairs(c) for c in nvd}
    before = set()
    for cid, day in added.items():
        if day and WATCH_FROM <= dt.date.fromisoformat(day) < WINDOW_START.date():
            before |= pairs[cid]
    eligible = sorted((p for p in products if eol_pairs(p) & before), key=lambda p: p["name"])
    rng = random.Random(seed)
    chosen = sorted(rng.sample(eligible, min(WATCHLIST_SIZE, len(eligible))), key=lambda p: p["name"])
    watch = [{"name": p["name"], "label": p.get("label") or p["name"], "cpe": sorted(f"{v}:{q}" for v, q in eol_pairs(p))}
             for p in chosen]
    wpairs = {tuple(x.split(":")) for w in watch for x in w["cpe"]}
    start, end = WINDOW_START, WINDOW_START + dt.timedelta(days=WINDOW_DAYS)
    base = [r for r in rel["releases"] if release_time(r) < start]
    window = []
    for r in rel["releases"]:
        t = release_time(r)
        if start <= t < end:
            for cid in r["new"]:
                e = dict(rel["entries"][cid], released=r["dateReleased"], version=r["version"])
                e["nvd_pairs"] = sorted(f"{v}:{q}" for v, q in pairs.get(cid, set()))
                e["gold"] = None if cid not in pairs or not pairs[cid] else family_match(pairs[cid], wpairs)
                e["gold_exact"] = None if e["gold"] is None else bool(pairs[cid] & wpairs)
                window.append(e)
    return {"window_start": start.isoformat(), "window_days": WINDOW_DAYS, "watch_from": str(WATCH_FROM),
            "eligible_products": len(eligible), "products_with_cpe": sum(bool(eol_pairs(p)) for p in products),
            "kev_cves_before": sum(1 for d in added.values() if d and WATCH_FROM <= dt.date.fromisoformat(d) <
                                   WINDOW_START.date()),
            "baseline_version": base[-1]["version"] if base else None, "watchlist": watch, "window": window}


# ------------------------------------------------------------------------------------------ the two designs, replayed

def visible_at(releases: list[dict], t: dt.datetime) -> set[str]:
    """Every entry ID in the catalog as CISA had released it by time t."""
    ids: set[str] = set()
    for r in releases:
        if release_time(r) <= t:
            ids |= set(r["new"])
    return ids


def run_times(days: int = WINDOW_DAYS, hour: float = RUN_HOUR, skip: tuple = (), extra: tuple = ()) -> list[dt.datetime]:
    """One run a day at `hour` UTC, minus the skipped day indexes, plus extra (day, hour) runs."""
    ts = [WINDOW_START + dt.timedelta(days=d, hours=hour) for d in range(days) if d not in skip]
    ts += [WINDOW_START + dt.timedelta(days=d, hours=h) for d, h in extra]
    return sorted(ts)


def stateless(window: list[dict], releases: list[dict], times: list[dt.datetime]) -> dict[str, int]:
    """The naive job: each run alerts on visible entries added in the last 24 hours (dateAdded is a date)."""
    ids = {e["cveID"]: e for e in window}
    count = dict.fromkeys(ids, 0)
    for t in times:
        since = (t - dt.timedelta(hours=24)).date()
        for cid in visible_at(releases, t) & set(ids):
            if dt.date.fromisoformat(ids[cid]["dateAdded"]) >= since:
                count[cid] += 1
    return count


def stateful(window: list[dict], releases: list[dict], times: list[dt.datetime]) -> dict[str, int]:
    """The agent's logic: each run alerts on visible entries it has not processed yet, then marks them processed."""
    ids = {e["cveID"] for e in window}
    count, seen = dict.fromkeys(ids, 0), set()
    for t in times:
        for cid in (visible_at(releases, t) & ids) - seen:
            count[cid] += 1
        seen |= visible_at(releases, t) & ids
    return count


def tally(count: dict[str, int], only: set[str] | None = None) -> dict:
    keys = [k for k in count if only is None or k in only]
    return {"entries": len(keys), "missed": sum(count[k] == 0 for k in keys),
            "duplicates": sum(max(0, count[k] - 1) for k in keys)}


def free_check(data: dict, releases: list[dict]) -> dict:
    """Plan v3, rule 7: replay both designs over every skip position and every run hour, for free. Each design is
    scored on all window entries (every one must be processed exactly once) and on the gold matches."""
    window = data["window"]
    gold = {e["cveID"] for e in window if e["gold"]}
    # the last run of the window sees releases until then; entries released after it are out of reach for both
    reach = visible_at(releases, run_times()[-1])
    window = [e for e in window if e["cveID"] in reach]
    out = {"window_entries": len(window), "gold_matches": len(gold & {e["cveID"] for e in window}),
           "gold_unknown": sum(e["gold"] is None for e in window), "by_hour": [], "by_skip": [], "retry": {}}
    for hour in range(24):
        ts = run_times(hour=hour)
        out["by_hour"].append({"hour": hour, "stateless": tally(stateless(window, releases, ts)),
                               "stateful": tally(stateful(window, releases, ts))})
    for d in range(WINDOW_DAYS):
        ts = run_times(skip=(d,))
        out["by_skip"].append({"skip_day": d, "stateless": tally(stateless(window, releases, ts)),
                               "stateless_gold": tally(stateless(window, releases, ts), gold),
                               "stateful": tally(stateful(window, releases, ts))})
    ts = run_times(extra=tuple((d, RUN_HOUR + 2) for d in range(WINDOW_DAYS)))   # every run retried two hours later
    out["retry"] = {"stateless": tally(stateless(window, releases, ts)), "stateful": tally(stateful(window, releases, ts))}
    return out


# ------------------------------------------------------------------------------------------ the hosted agent

ALLOWED_HOSTS = ["www.cisa.gov", "raw.githubusercontent.com"]   # the feed, and the mirror's past releases
CONFIG_STORE = "kev-watch-config"
STATE_STORES = {"smoke": "kev-watch-smoke", "backtest": "kev-watch-backtest", "live": "kev-watch-live"}
SESSION_BUDGET_USD = 0.05

# The helper the agent runs each time. Code does the set difference; the model only judges matches.
HELPER = '''"""List KEV catalog entries this watch has not processed yet.
usage: python3 kev_new.py FEED_URL SEEN_FILE"""
import json
import sys
import urllib.request

feed, seen_file = sys.argv[1], sys.argv[2]
req = urllib.request.Request(feed, headers={"User-Agent": "kev-watch/1.0"})
with urllib.request.urlopen(req, timeout=90) as r:
    data = json.load(r)
try:
    with open(seen_file, encoding="utf-8") as f:
        seen = set(f.read().split())
except FileNotFoundError:
    seen = set()
new = sorted((v for v in data["vulnerabilities"] if v["cveID"] not in seen),
             key=lambda v: (v["dateAdded"], v["cveID"]))
print(f"catalog {data['catalogVersion']} released {data['dateReleased']}: "
      f"{data['count']} entries, {len(new)} not processed yet")
for v in new[:200]:
    print(json.dumps({k: v[k] for k in ("cveID", "vendorProject", "product", "vulnerabilityName", "dateAdded")}))
if len(new) > 200:
    print(f"... and {len(new) - 200} more; process these 200, then run the helper again")
'''

SYSTEM = " ".join("""You keep watch on CISA's catalog of known exploited vulnerabilities (KEV) for one organization.
You run on a schedule and nobody reads your replies, so everything you do must be saved to files.""".split()) + """

Two memory stores are mounted under /mnt/memory/:
- kev-watch-config (read only): watchlist.md lists the products the organization runs, and kev_new.py lists the """ \
    """catalog entries not processed yet.
- a state store (read and write), named in the run's message as the state folder: seen.txt holds every catalog ID """ \
    """already processed, one per line; alerts/ holds one file per alert; runs.log holds one line per run.

Do these steps in order, every run:
1. Run: python3 /mnt/memory/kev-watch-config/kev_new.py FEED STATE/seen.txt, with the feed URL and the state """ \
    """folder from the run's message. It prints the catalog version and every entry not processed yet, however """ \
    """many runs were missed before this one.
2. Read /mnt/memory/kev-watch-config/watchlist.md. For each new entry, decide whether it affects a product on the """ \
    """watchlist: the product itself, a product shipped inside it, or the platform it belongs to. Judge by what the """ \
    """product is, not by similar words.
3. For each entry that affects a watchlist product, create STATE/alerts/<cveID>.md unless that file already """ \
    """exists. Never write an alert twice and never change an existing alert. An alert holds the cveID, the """ \
    """vulnerability name, the watchlist product it affects, the catalog's dateAdded, the run time, and one """ \
    """sentence on why it matches.
4. Only after step 3, append every cveID that step 1 printed, matched or not, to STATE/seen.txt, one per line.
5. Append one line to STATE/runs.log: the run time, the catalog version, the number of new entries and of """ \
    """alerts written.
If the helper fails, do not touch seen.txt: write the error to runs.log and stop.
Finish with one short sentence saying what you did."""

TOOLS = [{"type": "agent_toolset_20260401",
          # unattended runs: a call that paused for approval would wait forever, and the sandbox can reach only
          # the two hosts above, so the file and shell tools run without asking
          "default_config": {"enabled": True, "permission_policy": {"type": "always_allow"}},
          "configs": [{"name": "web_fetch", "enabled": False}, {"name": "web_search", "enabled": False}]}]
MODEL = {"id": config.HAIKU, "effort": "medium"}


def watchlist_md(watch: list[dict]) -> str:
    lines = ["# Products this organization runs", ""]
    lines += [f"- {w['label']}" for w in watch]
    return "\n".join(lines) + "\n"


def run_message(feed: str, state: str, run_time: str | None) -> str:
    when = (f"The run time is {run_time} (this is a replay of a past day, so do not use the clock)." if run_time
            else "Take the run time from `date -u`.")
    return f"Scheduled run. Feed: {feed}. State folder: /mnt/memory/{state}. {when}"


def baseline_ids(rel: dict, before: dt.datetime) -> list[str]:
    """Every catalog ID already released before `before`: what the watch knows when it starts."""
    later = {cid for r in rel["releases"] if release_time(r) >= before for cid in r["new"]}
    return sorted(set(rel["entries"]) - later)


def draw_disruptions(days: int, n_skip: int, n_retry: int, seed: int = config.SEED) -> dict:
    """Which scheduled runs to skip and which to retry two hours later, drawn before any run, never on the first
    or last day. Skips and retries fall on different days."""
    rng = random.Random(seed)
    picks = rng.sample(range(1, days - 1), n_skip + n_retry)
    return {"skip": sorted(picks[:n_skip]), "retry": sorted(picks[n_skip:])}


def backtest_plan(rel: dict) -> list[dict]:
    """The replayed runs: run time, the release CISA had out by then (from the mirror), and whether it is a retry."""
    d = draw_disruptions(WINDOW_DAYS, 2, 2)
    out = []
    for t in run_times(skip=tuple(d["skip"]), extra=tuple((x, RUN_HOUR + 2) for x in d["retry"])):
        out_rel = [r for r in rel["releases"] if release_time(r) <= t and r["sha"]]
        out.append({"time": t.isoformat().replace("+00:00", "Z"), "release": out_rel[-1]["version"],
                    "released": out_rel[-1]["dateReleased"], "feed": MIRROR_RAW.format(sha=out_rel[-1]["sha"]),
                    "retry": t.hour != RUN_HOUR})
    return out


_CVE = re.compile(r"(CVE-\d{4}-\d+)")


def score_agent(window: list[dict], releases: list[dict], runs: list[dict], versions: list[dict],
                seen_text: str) -> dict:
    """What the agent did, read from its memory store's version history (never from its own report).

    runs: [{"session", "time"}] for every run, with the time the run stood for. An alert is a created file under
    alerts/ named for a CVE; a second write to it, or a second file for the same CVE, is a duplicate. An entry
    released after the last run is out of reach and left out, as in the free check."""
    t_of = {r["session"]: dt.datetime.fromisoformat(r["time"].replace("Z", "+00:00")) for r in runs}
    reach = visible_at(releases, max(t_of.values()))
    writes: dict[str, list[dict]] = {}
    for v in versions:
        m = _CVE.search(v.get("path") or "")
        if (v.get("path") or "").startswith("/alerts/") and m and v["operation"] in ("created", "modified"):
            sess = (v.get("created_by") or {}).get("session_id")
            writes.setdefault(m.group(1), []).append({"op": v["operation"], "path": v["path"], "session": sess,
                                                      "time": t_of.get(sess)})
    seen = {}
    for cid in seen_text.split():
        seen[cid] = seen.get(cid, 0) + 1
    rows = []
    for e in window:
        if e["cveID"] not in reach:
            continue
        w = writes.get(e["cveID"], [])
        first = min((x["time"] for x in w if x["time"]), default=None)
        released = dt.datetime.fromisoformat(e["released"].replace("Z", "+00:00"))
        rows.append({"cveID": e["cveID"], "product": f"{e['vendorProject']} | {e['product']}", "gold": e["gold"],
                     "alerted": bool(w), "writes": len(w), "files": len({x["path"] for x in w}),
                     "processed": seen.get(e["cveID"], 0),
                     "hours_to_alert": round((first - released).total_seconds() / 3600, 1) if first else None})
    known = [r for r in rows if r["gold"] is not None]
    tp = sum(r["alerted"] and r["gold"] for r in known)
    fp = sum(r["alerted"] and not r["gold"] for r in known)
    fn = sum(not r["alerted"] and r["gold"] for r in known)
    hours = sorted(r["hours_to_alert"] for r in rows if r["alerted"] and r["gold"] and r["hours_to_alert"] is not None)
    return {"rows": rows, "entries": len(rows), "processed_once": sum(r["processed"] == 1 for r in rows),
            "not_processed": sum(r["processed"] == 0 for r in rows),
            "processed_twice": sum(r["processed"] > 1 for r in rows), "alerts": sum(r["alerted"] for r in rows),
            "duplicate_writes": sum(max(0, r["writes"] - 1) for r in rows), "gold": sum(r["gold"] is True for r in rows),
            "true_alerts": tp, "false_alerts": fp, "missed_alerts": fn,
            "unknown_gold_alerted": sum(r["alerted"] for r in rows if r["gold"] is None),
            "hours_to_alert": hours, "run_times": sorted(t.isoformat() for t in t_of.values())}


def setup(phase: str, baseline: list[str]) -> dict:
    """The environment, the read-only config store, a fresh state store for `phase`, and the agent."""
    from .. import hosted

    data = fetch.load_json(CHAPTER, "watch_data.json")
    env = hosted.ensure_environment("kev-watch", ALLOWED_HOSTS)
    cfg = hosted.ensure_memory_store(CONFIG_STORE, "The organization's product watchlist and the helper that lists "
                                                   "KEV catalog entries not processed yet. Read only.")
    hosted.put_memory(cfg, "/watchlist.md", watchlist_md(data["watchlist"]))
    hosted.put_memory(cfg, "/kev_new.py", HELPER)
    st = hosted.ensure_memory_store(STATE_STORES[phase], "This watch's state: seen.txt (catalog IDs already "
                                                         "processed), alerts/ (one file per alert), runs.log.")
    if not [m for m in hosted.memories(st, prefix="/") if m["path"] == "/seen.txt"]:
        hosted.put_memory(st, "/seen.txt", "\n".join(baseline) + "\n")
    agent = hosted.ensure_agent("kev-watch", model=MODEL, system=SYSTEM, tools=TOOLS)
    resources = [{"type": "memory_store", "memory_store_id": cfg, "access": "read_only"},
                 {"type": "memory_store", "memory_store_id": st, "access": "read_write"}]
    return {"environment": env, "config_store": cfg, "state_store": st, "agent": agent, "resources": resources}
