"""Chapter 30's pure parts on toy data: the two designs, the CPE readers, the drawn disruptions, the scorer."""

import datetime as dt

from agents30.agents import a30_watch as ch

UTC = dt.timezone.utc


def toy():
    """Two releases inside the window: entry A on day 2 at 18:00, entry B on day 5 at 18:00 (dates are UTC)."""
    start = ch.WINDOW_START
    rel = [{"dateReleased": (start - dt.timedelta(days=1)).isoformat().replace("+00:00", "Z"), "new": []},
           {"dateReleased": (start + dt.timedelta(days=2, hours=18)).isoformat().replace("+00:00", "Z"), "new": ["A"]},
           {"dateReleased": (start + dt.timedelta(days=5, hours=18)).isoformat().replace("+00:00", "Z"), "new": ["B"]}]
    window = [{"cveID": "A", "dateAdded": str((start + dt.timedelta(days=2)).date())},
              {"cveID": "B", "dateAdded": str((start + dt.timedelta(days=5)).date())}]
    return window, rel


def test_both_designs_are_exact_on_a_clean_morning_schedule():
    window, rel = toy()
    ts = ch.run_times(days=10, hour=13)
    assert ch.tally(ch.stateless(window, rel, ts)) == {"entries": 2, "missed": 0, "duplicates": 0}
    assert ch.tally(ch.stateful(window, rel, ts)) == {"entries": 2, "missed": 0, "duplicates": 0}


def test_a_skipped_run_loses_an_entry_only_for_the_stateless_job():
    window, rel = toy()
    ts = ch.run_times(days=10, hour=13, skip=(3,))   # the run that would have caught A
    assert ch.stateless(window, rel, ts)["A"] == 0
    assert ch.stateful(window, rel, ts)["A"] == 1


def test_a_retry_or_an_evening_schedule_repeats_alerts_only_for_the_stateless_job():
    window, rel = toy()
    retry = ch.run_times(days=10, hour=13, extra=((3, 15),))
    assert ch.stateless(window, rel, retry)["A"] == 2 and ch.stateful(window, rel, retry)["A"] == 1
    evening = ch.run_times(days=10, hour=20)
    assert ch.tally(ch.stateless(window, rel, evening))["duplicates"] == 2
    assert ch.tally(ch.stateful(window, rel, evening))["duplicates"] == 0


def test_cpe_pairs_keep_only_vulnerable_products():
    cve = {"configurations": [{"nodes": [{"cpeMatch": [
        {"criteria": "cpe:2.3:a:ibm:aspera_faspex:*:*:*:*:*:*:*:*", "vulnerable": True},
        {"criteria": "cpe:2.3:o:linux:linux_kernel:-:*:*:*:*:*:*:*", "vulnerable": False}]}]}]}
    assert ch.cpe_pairs(cve) == {("ibm", "aspera_faspex")}


def test_eol_pairs_read_both_cpe_formats():
    p = {"identifiers": [{"type": "cpe", "id": "cpe:/a:akeneo:product_information_management"},
                         {"type": "cpe", "id": "cpe:2.3:a:Akeneo:pim"}, {"type": "purl", "id": "pkg:x/y"}]}
    assert ch.eol_pairs(p) == {("akeneo", "product_information_management"), ("akeneo", "pim")}


def test_family_match_takes_versions_in_the_name_and_nothing_looser():
    watch = {("microsoft", "office")}
    assert ch.family_match({("microsoft", "office_2021")}, watch)
    assert ch.family_match({("microsoft", "office")}, watch)
    assert not ch.family_match({("microsoft", "officejet")}, watch)
    assert not ch.family_match({("libreoffice", "office_2021")}, watch)


def test_disruptions_are_fixed_and_never_on_the_edges():
    d = ch.draw_disruptions(14, 1, 1)
    assert d == ch.draw_disruptions(14, 1, 1)
    assert not set(d["skip"]) & set(d["retry"])
    assert all(0 < x < 13 for x in d["skip"] + d["retry"])


def test_score_agent_counts_writes_and_processing_from_the_store_history():
    window, rel = toy()
    for e in window:
        e.update(vendorProject="v", product="p", released=next(r["dateReleased"] for r in rel if e["cveID"] in r["new"]))
    window[0]["gold"], window[1]["gold"] = True, False
    runs = [{"session": "s1", "time": (ch.WINDOW_START + dt.timedelta(days=3, hours=13)).isoformat()},
            {"session": "s2", "time": (ch.WINDOW_START + dt.timedelta(days=6, hours=13)).isoformat()}]
    versions = [{"path": "/alerts/A.md", "operation": "created", "created_by": {"session_id": "s1"}},
                {"path": "/seen.txt", "operation": "modified", "created_by": {"session_id": "s1"}}]
    window[0]["cveID"], window[1]["cveID"] = "CVE-2026-1", "CVE-2026-2"
    rel[1]["new"], rel[2]["new"] = ["CVE-2026-1"], ["CVE-2026-2"]
    versions[0]["path"] = "/alerts/CVE-2026-1.md"
    versions.append({"path": "/alerts/CVE-2026-1.md", "operation": "modified", "created_by": {"session_id": "s2"}})
    s = ch.score_agent(window, rel, runs, versions, "CVE-2026-1\nCVE-2026-2\nCVE-2026-2\n")
    assert s["true_alerts"] == 1 and s["false_alerts"] == 0 and s["missed_alerts"] == 0
    assert s["duplicate_writes"] == 1 and s["processed_twice"] == 1 and s["processed_once"] == 1
    assert s["hours_to_alert"] == [19.0]
