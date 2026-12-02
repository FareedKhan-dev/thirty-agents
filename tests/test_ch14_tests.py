"""Chapter 14's parts: the mutator, finding the human tests, counting checks, the filters and the score, and the
container runner itself, run here on a small package of our own (no boltons code runs on this machine)."""

import json
import subprocess
import sys

from agents30.agents import a14_tests as ch

FAKE = '''

def clip(x, low=0, high=10):
    """Clip x into [low, high]."""
    if x < low:
        return low
    if x > high and high >= low:
        return high
    return x + 0
'''

FAKE_TESTS = '''from boltons.fake import clip


def test_clip_inside():
    assert clip(5) == 5


class TestEdges:
    def test_low(self):
        assert clip(-3) == 0

    def test_unrelated(self):
        assert 1 + 1 == 2
'''


def test_mutants_change_one_thing_each():
    target = {"id": "fake.clip", "path": "boltons/fake.py", "start": 3, "end": 9}
    ms = ch.mutants(target, {"boltons/fake.py": FAKE})
    assert len({m["func"] for m in ms}) == len(ms) >= 8
    assert all("def clip" in m["func"] for m in ms)
    sets = [m["set"] for m in ms]
    assert sets.count("filter") - sets.count("held_out") in (0, 1)
    changes = {m["change"] for m in ms}
    assert {"Lt to GtE", "and to or", "return None", "condition negated", "0 to 1"} <= changes
    assert all(3 <= m["line"] <= 9 for m in ms)
    assert ch.mutate("def f(x):\n    'doc'\n    return x\n", 1) is None      # the docstring is never changed


def test_human_tests_and_candidates(monkeypatch):
    fs = {"boltons/fake.py": FAKE, "tests/test_fake.py": FAKE_TESTS}
    assert ch.human_tests(FAKE_TESTS, "tests/test_fake.py", "clip") == [
        "tests/test_fake.py::test_clip_inside", "tests/test_fake.py::TestEdges::test_low"]
    monkeypatch.setattr(ch, "MIN_STATEMENTS", 3)
    (c,) = ch.candidates(fs)
    assert (c["id"], c["start"], c["end"], c["body"]) == ("fake.clip", 3, 9, [4, 9])
    assert c["nondeterminism"] == []


def test_checks_counts_assertions():
    assert ch.checks("def test_a():\n    assert 1\n    assert 2\n") == 2
    assert ch.checks("import pytest\ndef test_b():\n    with pytest.raises(ValueError):\n        int('x')\n") == 1
    assert ch.checks("def test_c():\n    print(1)\n") == 0
    assert ch.checks("def test_d(:\n") == 0


def test_filters_keep_only_what_adds():
    ms = [{"id": "m1", "set": "filter"}, {"id": "m2", "set": "filter"}, {"id": "m3", "set": "held_out"},
          {"id": "m4", "set": "held_out"}]
    ok = "def test():\n    assert True\n"
    tests = [{"file": f"gen/t{k}.py", "intent": "", "code": ok} for k in range(1, 7)]
    tests[4]["code"] = "def test():\n    pass\n"
    ev = {"candidates": {"gen/t1.py": {"runs": ["passed"] * 5, "lines": [4, 5]},
                         "gen/t2.py": {"runs": ["passed"] * 5, "lines": [4, 5]},       # same lines, kills m2
                         "gen/t3.py": {"runs": ["passed"] * 5, "lines": [4]},          # adds nothing
                         "gen/t4.py": {"runs": ["passed", "failed", "passed", "passed", "passed"], "lines": [6]},
                         "gen/t5.py": {"runs": ["passed"] * 5, "lines": [6]},          # checks nothing
                         "gen/t6.py": {"runs": ["error"] * 5, "lines": []}},
          "killed": {"m1": ["gen/t1.py::test"], "m2": ["gen/t2.py::test"], "m3": ["gen/t3.py::test"],
                     "m4": ["gen/t5.py::test"]}}
    got = [v["verdict"] for v in ch.assure(tests, ev, ms)]
    assert got == ["kept", "kept", "adds nothing", "flaky", "checks nothing", "does not run"]
    every = [4, 5, 6, 7]
    v = ch.assure(tests, ev, ms)
    naive, checked, kept = (ch.score(v, ms, every, d) for d in ch.DESIGNS)
    assert (naive["tests"], checked["tests"], kept["tests"]) == (6, 3, 2)
    assert (naive["killed"], checked["killed"], kept["killed"]) == (2, 1, 0)   # m3 by t3, m4 by the empty t5
    assert (naive["lines"], checked["lines"]) == (3, 2)
    assert naive["flaky"] == 1 and naive["does not run"] == 1 and kept["flaky"] == 0


def test_the_runner_on_a_package_of_our_own(tmp_path):
    inputs, work = tmp_path / "input", tmp_path / "work"
    (inputs / "f1").mkdir(parents=True)
    (inputs / "f1" / "runner14.py").write_text(ch.RUNNER, encoding="utf-8")
    fs = {"boltons/__init__.py": "", "boltons/fake.py": FAKE, "tests/__init__.py": "",
          "tests/test_fake.py": FAKE_TESTS}
    (inputs / "f1" / "boltons_bundle.json").write_bytes(ch.bundle(fs))
    target = {"id": "fake.clip", "module": "fake", "path": "boltons/fake.py", "start": 3, "end": 9, "body": [4, 9],
              "human": ["tests/test_fake.py::test_clip_inside", "tests/test_fake.py::TestEdges::test_low"]}
    cands = {"gen/test_clip_1.py": "from boltons.fake import clip\n\ndef test_high():\n    assert clip(99) == 10\n",
             "gen/test_clip_2.py": "from boltons.fake import clip\n\ndef test_wrong():\n    assert clip(5) == 6\n",
             "gen/test_clip_3.py": ("import os\n\ndef test_once():\n    first = not os.path.exists('marker.txt')\n"
                                    "    open('marker.txt', 'w').close()\n    assert first\n"),
             "gen/test_clip_4.py": "def test_broken(:\n    pass\n"}
    ms = ch.mutants(target, fs)

    def run(spec):
        (inputs / "f1" / "job.json").write_text(json.dumps(spec), encoding="utf-8")
        p = subprocess.run([sys.executable, str(inputs / "f1" / "runner14.py"), "job.json"], capture_output=True,
                           text=True, timeout=600, env={**__import__("os").environ, "CH14_INPUT": str(inputs),
                                                        "CH14_WORK": str(work)})
        assert p.returncode == 0, p.stderr[-2000:]
        return [json.loads(line) for line in p.stdout.splitlines() if line.startswith("{")]

    got = run(ch.job(target, "original", "t1", human=target["human"], candidates=cands))
    human = next(g for g in got if g["kind"] == "human")
    assert set(human["outcomes"].values()) == {"passed"} and len(human["outcomes"]) == 2
    assert human["every"] == [5, 6, 7, 8, 9] and set(human["lines"]) == {5, 6, 7, 9}
    runs = {g["file"]: g["runs"] for g in got if g["kind"] == "candidate"}
    assert runs["gen/test_clip_1.py"] == ["passed"] * 5
    assert runs["gen/test_clip_2.py"] == ["failed"] * 5
    assert runs["gen/test_clip_3.py"] == ["passed"] + ["failed"] * 4
    assert runs["gen/test_clip_4.py"] == ["error"] * 5
    one = next(g for g in got if g.get("file") == "gen/test_clip_1.py")
    assert set(one["lines"]) == {5, 7, 8}
    kills = run(ch.job(target, "mutants", "t1-m", tests=["gen/test_clip_1.py"],
                       candidates={"gen/test_clip_1.py": cands["gen/test_clip_1.py"]}, mutants=ch._sent(target, ms)))
    assert [k["id"] for k in kills] == [m["id"] for m in ms]
    assert any(k["failed"] for k in kills) and any(not k["failed"] for k in kills)
    assert (work / "boltons" / "fake.py").read_text(encoding="utf-8") == FAKE        # the original is put back

    (inputs / "f1" / "diag14.py").write_text(ch.DIAGNOSE, encoding="utf-8")
    (inputs / "f1" / "diag.json").write_text(json.dumps({"candidates": {"gen/test_clip_2.py": cands["gen/test_clip_2.py"]}}),
                                             encoding="utf-8")
    p = subprocess.run([sys.executable, str(inputs / "f1" / "diag14.py"), "diag.json"], capture_output=True, text=True,
                       timeout=300, env={**__import__("os").environ, "CH14_INPUT": str(inputs), "CH14_WORK": str(work)})
    (why,) = [json.loads(line) for line in p.stdout.splitlines() if line.startswith("{")]
    assert why["file"] == "gen/test_clip_2.py" and "assert 5 == 6" in why["output"]
