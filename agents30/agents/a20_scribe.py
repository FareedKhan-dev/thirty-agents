"""Chapter 20: an ambient clinical scribe that writes the note only from facts taken out of the conversation first.

Ambient scribes listen to a visit and draft the clinician's note. Their two failures are a note that states what nobody
said (a dose, a finding, a plan) and a note that leaves out what was said. The fact-first scribe first lists the
conversation's facts, each tied to the lines that state it, and holds back for review any fact whose numbers are not
on those lines. The note is then written from the facts alone: every sentence cites the facts it uses, code drops a
sentence that cites no fact or states a number its facts do not give, and the facts no sentence used are listed for
the clinician as possible omissions.

The sample is ACI-Bench (Yim and others, 2023; CC BY 4.0): role-played doctor-patient conversations, each with a note
written by people. The score shares nothing with either scribe: Claude Sonnet 5.5 lists the reference note's facts that
the conversation supports, then labels every sentence of a note and checks every listed fact against it.
"""

from __future__ import annotations

import csv
import io
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor

from .. import config, fetch

CHAPTER = "ch20"
CSV_NAME = "clinicalnlp_taskB_test1.csv"
N_ITEMS = 10
EFFORT = "medium"
SECTIONS = ["CHIEF COMPLAINT", "HISTORY OF PRESENT ILLNESS", "REVIEW OF SYSTEMS", "PHYSICAL EXAMINATION", "RESULTS",
            "ASSESSMENT AND PLAN"]
KINDS = ["complaint", "symptom", "history", "medication", "allergy", "exam", "result", "assessment", "plan", "other"]
NEAR = 1                          # a fact's numbers may be said on its cited lines or one line either side


# ------------------------------------------------------------------------------------------ the sample

def rows() -> list[dict]:
    with io.open(fetch.chapter_dir(CHAPTER) / CSV_NAME, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sample() -> list[dict]:
    """10 of the 40 TEST1 encounters, drawn with seed 0 and kept in encounter order (D40)."""
    rs = rows()
    pick = sorted(random.Random(0).sample(range(len(rs)), N_ITEMS))
    return [{"id": rs[i]["encounter_id"], "dataset": rs[i]["dataset"], "dialogue": rs[i]["dialogue"],
             "reference": rs[i]["note"]} for i in pick]


TAG = re.compile(r"^\[(\w+)\]\s*(.*)$")


def lines(dialogue: str) -> list[dict]:
    """The conversation as numbered lines, each with its speaker tag as recorded."""
    out = []
    for raw in (ln.strip() for ln in dialogue.split("\n")):
        if raw:
            m = TAG.match(raw)
            out.append({"n": len(out) + 1, "speaker": m.group(1) if m else "unknown",
                        "text": (m.group(2) if m else raw).strip()})
    return out


def numbered(dialogue: str) -> str:
    return "\n".join(f"L{ln['n']} [{ln['speaker']}] {ln['text']}" for ln in lines(dialogue))


# ------------------------------------------------------------------------------------------ numbers, said and stated

ONES = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                   "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), start=2)}
SCALE = {"hundred": 100, "thousand": 1000}
NUMBER_WORDS = set(ONES) | set(TENS) | set(SCALE) | {"point", "oh"}


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def _cardinal(ws: list[str]):
    """'three hundred' is 300, 'hundred ten' 110, 'one point five' 1.5; None when the words do not form a number."""
    if "point" in ws:
        k = ws.index("point")
        head, tail = ws[:k], ws[k + 1:]
        if not tail or any(t not in ONES or ONES[t] > 9 for t in tail):
            return None
        whole = _cardinal(head) if head else 0
        return None if whole is None else float(f"{int(whole)}." + "".join(str(ONES[t]) for t in tail))
    total = cur = 0
    for w in ws:
        if w in ONES:
            cur += ONES[w]
        elif w in TENS:
            cur += TENS[w]
        elif w == "hundred":
            cur = (cur or 1) * 100
        elif w == "thousand":
            total, cur = total + (cur or 1) * 1000, 0
        else:
            return None
    return total + cur


def _spoken(ws: list[str]):
    """Numbers said in groups: 'one twenty' is 120, 'one thirty five' 135, 'one oh five' 105, 'nineteen ninety' 1990."""
    groups, i = [], 0
    while i < len(ws):
        w, nxt = ws[i], (ws[i + 1] if i + 1 < len(ws) else None)
        if w in TENS and nxt in ONES and 0 < ONES[nxt] < 10:
            groups.append(f"{TENS[w] + ONES[nxt]:02d}")
            i += 2
        elif w == "oh" and nxt in ONES and ONES[nxt] < 10:
            groups.append(f"0{ONES[nxt]}")
            i += 2
        elif w in TENS or (w in ONES and ONES[w] >= 10):
            groups.append(f"{TENS.get(w, ONES.get(w)):02d}")
            i += 1
        elif w in ONES:
            groups.append(str(ONES[w]))
            i += 1
        else:
            return None
    return int(groups[0] + "".join(groups[1:])) if len(groups) > 1 else None


TOKEN = re.compile(r"[a-z]+|\d+(?:[.,]\d+)*")
UNIT_AFTER = re.compile(r"(?:mg|mcg|ml|kg|g|cc|mm|cm|lbs?|units?|iu|x)\b")


def _tokens(text: str) -> list[str]:
    """Words and numbers in order. Digits inside a name ('A1c', 'COVID-19', '3rd') become a plain word, so they are
    not read as numbers; digits run into a unit ('10mg') stay numbers."""
    t, out = text.lower(), []
    for m in TOKEN.finditer(t):
        tok, a, b = m.group(), m.start(), m.end()
        if tok[0].isdigit():
            before, after = t[a - 1:a], t[b:]
            inside = before.isalpha() or (before == "-" and t[a - 2:a - 1].isalpha())
            if inside or (after[:1].isalpha() and not UNIT_AFTER.match(after)):
                tok = "_"
        out.append(tok)
    return out


def _digits(t: str) -> str:
    """'1,000' is 1000 and '2.50' is 2.5; anything else with a comma or two points stays as written."""
    if re.fullmatch(r"\d+(\.\d+)?", t) or re.fullmatch(r"\d{1,3}(,\d{3})+", t):
        return _fmt(float(t.replace(",", "")))
    return t


def numbers_said(text: str) -> set[str]:
    """Every number a line of speech can mean, in digits or words, read every plausible way: 'one twenty' gives
    1, 20, 21 and 120. Used for the source, so a fact is never held back because of how a number was spoken."""
    found, run = set(), []

    def flush():
        ws = [w for w in run if w != "and"]
        for a in range(len(ws)):
            for b in range(a + 1, min(len(ws), a + 6) + 1):
                for v in (_cardinal(ws[a:b]), _spoken(ws[a:b])):
                    if v is not None:
                        found.add(_fmt(v))
        run.clear()

    for t in _tokens(text):
        if t[0].isdigit():
            flush()
            found.add(_digits(t))
        elif t in NUMBER_WORDS or (t == "and" and run and run[-1] in SCALE):
            run.append(t)
        else:
            flush()
    flush()
    return found


def numbers_stated(text: str) -> set[str]:
    """The numbers a written claim states, one reading each: digits as written, number words read as one number."""
    found, run = set(), []

    def flush():
        ws = [w for w in run if w not in ("and", "oh")]
        v = _cardinal(ws) if ws else None
        if v is not None:
            found.add(_fmt(v))
        run.clear()

    for t in _tokens(text):
        if t[0].isdigit():
            flush()
            found.add(_digits(t))
        elif t in NUMBER_WORDS - {"oh", "point"} or (t == "point" and run) or (t == "and" and run and run[-1] in SCALE):
            run.append(t)
        else:
            flush()
    flush()
    return found


# ------------------------------------------------------------------------------------------ notes as sentences

SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])")
HEADER = re.compile(r"^[A-Z][A-Z /&]{2,}$")


def sentences_of(text: str) -> list[str]:
    """A section's text as sentences: one per line or bullet, split again after a full stop."""
    out = []
    for line in text.split("\n"):
        line = re.sub(r"^(\d+[.)]|[-•*])\s*", "", line.strip())
        if line:
            out += [s.strip() for s in SPLIT.split(line) if s.strip()]
    return out


def parse_note(note: str) -> list[list]:
    """A written note as [section, sentences], its headings found as lines in capitals."""
    out, name, buf = [], "NOTE", []
    for line in note.split("\n"):
        s = line.strip()
        if HEADER.match(s):
            if buf:
                out.append([name, sentences_of("\n".join(buf))])
            name, buf = s, []
        elif s:
            buf.append(s)
    if buf:
        out.append([name, sentences_of("\n".join(buf))])
    return out


def numbered_note(sections: list[list]) -> tuple[str, int]:
    """The note the judge reads: headings, and every sentence with its number."""
    out, n = [], 0
    for name, sents in sections:
        if sents:
            out.append(name)
            for s in sents:
                n += 1
                out.append(f"[{n}] {s}")
    return "\n".join(out), n


def _usage(replies: list) -> dict:
    return {"usd": sum(r.list_cost for r in replies), "seconds": sum(r.latency_s for r in replies),
            "input_tokens": sum((r.usage or {}).get("input_tokens", 0) for r in replies),
            "output_tokens": sum((r.usage or {}).get("output_tokens", 0) for r in replies), "calls": len(replies)}


# ------------------------------------------------------------------------------------------ the baseline: one call

SPEAKERS = ("The speaker tags come from speech recognition and are sometimes swapped, so decide who said what from "
            "the words.")
NOTE = ("You are an ambient clinical scribe. From the conversation between a doctor and a patient, write the visit "
        "note in these sections, in this order, leaving out any section the conversation gives nothing for: "
        + ", ".join(SECTIONS) + ". Write full sentences in the third person. State only what was said in the "
        "conversation: never add a dose, finding, result, diagnosis or plan that nobody said, and keep every negative "
        "finding negative. " + SPEAKERS)
NOTE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["sections"],
               "properties": {"sections": {"type": "array", "items": {
                   "type": "object", "additionalProperties": False, "required": ["section", "text"],
                   "properties": {"section": {"type": "string", "enum": SECTIONS}, "text": {"type": "string"}}}}}}


def one_call(client, item: dict, run: str) -> dict:
    """The baseline: Claude Haiku 5.5 writes the whole note from the conversation in one call."""
    r = client.create({"model": config.HAIKU, "max_tokens": 12000, "system": NOTE,
                       "messages": [{"role": "user", "content": f"Conversation:\n{item['dialogue']}"}],
                       "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": NOTE_SCHEMA}}},
                      role="note", run=run)
    texts = {}
    for s in (r.json() or {}).get("sections") or []:
        if s.get("section") in SECTIONS:      # a section given twice keeps both texts
            texts[s["section"]] = (texts.get(s["section"], "") + "\n" + s["text"]).strip()
    sections = [[name, sentences_of(texts[name])] for name in SECTIONS if texts.get(name)]
    return {"sections": sections, "stop": r.stop_reason, **_usage([r])}


# ------------------------------------------------------------------------------------------ the agent: facts first

EXTRACT = ("You read a conversation between a doctor and a patient, with numbered lines. List every clinically "
           "relevant fact it states, one atomic fact per item: complaints and symptoms, history, medications with "
           "any dose or frequency said, allergies, examination findings, test results, assessments and plans. Write "
           "each fact in plain words and keep its numbers exactly as said. Mark negated when the fact is that "
           "something is absent or denied. Give the numbers of the lines that state it, and who said it. Leave out "
           "small talk. " + SPEAKERS)
FACTS_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["facts"],
                "properties": {"facts": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False,
                    "required": ["text", "kind", "negated", "speaker", "lines"],
                    "properties": {"text": {"type": "string"}, "kind": {"type": "string", "enum": KINDS},
                                   "negated": {"type": "boolean"},
                                   "speaker": {"type": "string", "enum": ["doctor", "patient", "other"]},
                                   "lines": {"type": "array", "items": {"type": "integer"}}}}}}}
WRITE = ("You write a clinical visit note from a numbered list of facts taken from a doctor-patient conversation. "
         "You do not see the conversation. Write full sentences in the third person, each in one of these sections: "
         + ", ".join(SECTIONS) + ". Every sentence lists the ids of the facts it states and states nothing beyond "
         "them: no dose, finding, result, diagnosis or plan that its facts do not give. A fact marked absent stays "
         "absent. Use every fact that belongs in a visit note.")
WRITE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["sentences"],
                "properties": {"sentences": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False, "required": ["section", "text", "facts"],
                    "properties": {"section": {"type": "string", "enum": SECTIONS}, "text": {"type": "string"},
                                   "facts": {"type": "array", "items": {"type": "integer"}}}}}}}


def check_facts(facts: list[dict], conv: list[dict]) -> list[dict]:
    """Each fact kept for writing or held for the clinician: it must cite a real line, and every number it states
    must be said on those lines or one line either side. Facts get ids 1, 2, ... in the order listed."""
    said = {ln["n"]: numbers_said(ln["text"]) for ln in conv}
    out = []
    for i, f in enumerate(facts, start=1):
        cited = sorted({n for n in f.get("lines") or [] if n in said})
        near = set()
        for n in cited:
            for m in range(n - NEAR, n + NEAR + 1):
                near |= said.get(m, set())
        extra = sorted(numbers_stated(f["text"]) - near)
        why = "cites no line" if not cited else ("a number not said there: " + ", ".join(extra) if extra else "")
        out.append({"id": i, **f, "lines": cited, "held": why})
    return out


def check_sentences(sents: list[dict], kept: dict[int, dict]) -> tuple[list[dict], list[dict]]:
    """Sentences kept and dropped: a sentence must cite a kept fact, and every number it states must be in those facts."""
    ok, dropped = [], []
    for s in sents:
        ids = [i for i in dict.fromkeys(s.get("facts") or []) if i in kept]
        if not ids:
            dropped.append({**s, "why": "cites no kept fact"})
            continue
        allowed = set().union(*(numbers_said(kept[i]["text"]) for i in ids))
        extra = sorted(numbers_stated(s["text"]) - allowed)
        if extra:
            dropped.append({**s, "why": "a number its facts do not give: " + ", ".join(extra)})
            continue
        ok.append({**s, "facts": ids})
    return ok, dropped


def fact_list(facts: list[dict]) -> str:
    return "\n".join(f"F{f['id']} [{f['kind']}{', absent' if f['negated'] else ''}; said by {f['speaker']}] {f['text']}"
                     for f in facts)


def fact_first(client, item: dict, run: str) -> dict:
    """The agent: facts with their lines, a number check, a note written from kept facts, and the unused facts listed."""
    conv = lines(item["dialogue"])
    r1 = client.create({"model": config.HAIKU, "max_tokens": 16000, "system": EXTRACT,
                        "messages": [{"role": "user", "content": f"Conversation:\n{numbered(item['dialogue'])}"}],
                        "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": FACTS_SCHEMA}}},
                       role="extract", run=run)
    facts = check_facts((r1.json() or {}).get("facts") or [], conv)
    kept = {f["id"]: f for f in facts if not f["held"]}
    r2 = client.create({"model": config.HAIKU, "max_tokens": 12000, "system": WRITE,
                        "messages": [{"role": "user", "content": "Facts:\n" + fact_list(list(kept.values()))}],
                        "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": WRITE_SCHEMA}}},
                       role="write", run=run)
    sents = [s for s in (r2.json() or {}).get("sentences") or [] if s.get("section") in SECTIONS]
    ok, dropped = check_sentences(sents, kept)
    used = {i for s in ok for i in s["facts"]}
    sections = [[name, sentences_of(" ".join(s["text"] for s in ok if s["section"] == name))] for name in SECTIONS]
    return {"sections": [s for s in sections if s[1]], "facts": facts, "written": ok, "dropped": dropped,
            "unused": [i for i in kept if i not in used], "held": [f["id"] for f in facts if f["held"]],
            "stop": [r1.stop_reason, r2.stop_reason], **_usage([r1, r2])}


# ------------------------------------------------------------------------------------------ the independent score

CHECKLIST = ("You compare a clinical note written by people with the doctor-patient conversation it was written from. "
             "List the clinical facts the note states that the conversation supports, one short atomic fact per item, "
             "in the note's order. Leave out facts the conversation does not support, section headings, and template "
             "text.")
CHECKLIST_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["facts"],
                    "properties": {"facts": {"type": "array", "items": {"type": "string"}}}}
JUDGE = ("You check a clinical note against the doctor-patient conversation it was written from. Label every numbered "
         "sentence of the note: supported when the conversation states or plainly implies everything in it, "
         "unsupported when it adds something the conversation does not say, contradicted when it says the opposite "
         "of what was said or changes a number. Give a short reason for any sentence that is not supported, and an "
         "empty reason otherwise. Then say, for every numbered checklist fact, whether the note states it. "
         + SPEAKERS)
JUDGE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["sentences", "checklist"],
                "properties": {
                    "sentences": {"type": "array", "items": {
                        "type": "object", "additionalProperties": False, "required": ["n", "label", "why"],
                        "properties": {"n": {"type": "integer"}, "why": {"type": "string"},
                                       "label": {"type": "string",
                                                 "enum": ["supported", "unsupported", "contradicted"]}}}},
                    "checklist": {"type": "array", "items": {
                        "type": "object", "additionalProperties": False, "required": ["k", "covered"],
                        "properties": {"k": {"type": "integer"}, "covered": {"type": "boolean"}}}}}}
SURFACE = ("A clinical note left out the facts in list A. The scribe that wrote it also listed facts for the clinician "
           "to review (list B). For every fact in list A, say whether list B states it.")
SURFACE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["items"],
                  "properties": {"items": {"type": "array", "items": {
                      "type": "object", "additionalProperties": False, "required": ["k", "listed"],
                      "properties": {"k": {"type": "integer"}, "listed": {"type": "boolean"}}}}}}


def _sonnet(client, system: str, content: str, schema: dict, max_tokens: int, run: str):
    return client.create({"model": config.SONNET, "max_tokens": max_tokens, "thinking": {"type": "between_tools"},
                          "system": system, "messages": [{"role": "user", "content": content}],
                          "output_config": {"effort": "medium", "format": {"type": "json_schema", "schema": schema}}},
                         role="judge", run=run)


def checklist(client, item: dict, run: str = "judge") -> list[str]:
    """The reference note's facts that the conversation supports, listed once per encounter by Claude Sonnet 5.5."""
    r = _sonnet(client, CHECKLIST, f"Conversation:\n{numbered(item['dialogue'])}\n\nNote:\n{item['reference']}",
                CHECKLIST_SCHEMA, 4000, run)
    return [f for f in (r.json() or {}).get("facts") or [] if f.strip()]


def judge(client, item: dict, sections: list[list], facts: list[str], run: str = "judge") -> dict:
    """One note judged sentence by sentence against the conversation, and the checklist checked against it."""
    note, n = numbered_note(sections)
    listed = "\n".join(f"{k}. {f}" for k, f in enumerate(facts, start=1))
    r = _sonnet(client, JUDGE, f"Conversation:\n{numbered(item['dialogue'])}\n\nChecklist:\n{listed}\n\nNote:\n{note}",
                JUDGE_SCHEMA, 6000, run)
    got = r.json() or {}
    labels = {s["n"]: s for s in got.get("sentences") or [] if 1 <= s.get("n", 0) <= n}
    covered = {c["k"]: c["covered"] for c in got.get("checklist") or [] if 1 <= c.get("k", 0) <= len(facts)}
    count = {lab: sum(s["label"] == lab for s in labels.values()) for lab in ("supported", "unsupported",
                                                                              "contradicted")}
    return {"sentences": n, **count, "not_judged": n - len(labels), "labels": labels,
            "covered": sum(covered.values()), "checklist": len(facts), "unchecked": len(facts) - len(covered),
            "missing": [k for k in range(1, len(facts) + 1) if covered.get(k) is False]}


def surfaced(client, facts: list[str], missing: list[int], out: dict, run: str = "judge") -> dict:
    """How many of the facts the agent's note left out its review list states (Claude Sonnet 5.5)."""
    review = [f for f in out["facts"] if f["id"] in set(out["unused"]) | set(out["held"])]
    if not missing or not review:
        return {"missing": len(missing), "listed": 0}
    a = "\n".join(f"{i}. {facts[k - 1]}" for i, k in enumerate(missing, start=1))
    b = "\n".join(f"- {f['text']}" for f in review)
    r = _sonnet(client, SURFACE, f"List A:\n{a}\n\nList B:\n{b}", SURFACE_SCHEMA, 2000, run)
    items = {x["k"]: x["listed"] for x in (r.json() or {}).get("items") or [] if 1 <= x.get("k", 0) <= len(missing)}
    return {"missing": len(missing), "listed": sum(items.values()),
            "which": [missing[k - 1] for k, v in sorted(items.items()) if v]}


# ------------------------------------------------------------------------------------------ the free check and the run

NEGATION = re.compile(r"\b(no|not|denies|denied|deny|never|without|negative|none)\b|n't\b")
UNIT = re.compile(r"\b(mg|milligrams?|micrograms?|mcg|units?|grams?|ml|milliliters?|cc|percent)\b")


def free_check(items: list[dict]) -> list[dict]:
    """Counted by pattern, no model: lines with a negation, lines with a number, lines with a number and a dose unit."""
    out = []
    for it in items:
        conv = lines(it["dialogue"])
        out.append({"id": it["id"], "dataset": it["dataset"], "lines": len(conv), "words": len(it["dialogue"].split()),
                    "negation_lines": sum(bool(NEGATION.search(ln["text"].lower())) for ln in conv),
                    "number_lines": sum(bool(numbers_said(ln["text"])) for ln in conv),
                    "dose_lines": sum(bool(UNIT.search(ln["text"].lower()) and numbers_said(ln["text"]))
                                      for ln in conv),
                    "reference_sentences": sum(len(s) for _, s in parse_note(it["reference"]))})
    fetch.chapter_dir(CHAPTER).joinpath("free_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8",
                                                                     newline="\n")
    return out


def score_item(client, item: dict, run: str) -> dict:
    out = {"naive": one_call(client, item, f"{run}-naive"), "agent": fact_first(client, item, f"{run}-agent"),
           "reference": {"sections": parse_note(item["reference"])}}
    facts = checklist(client, item, f"{run}-judge")
    out["checklist"] = facts
    for d in ("naive", "agent", "reference"):
        out[d]["judged"] = judge(client, item, out[d]["sections"], facts, f"{run}-judge")
    out["agent"]["surfaced"] = surfaced(client, facts, out["agent"]["judged"]["missing"], out["agent"],
                                        f"{run}-judge")
    return out


def run_designs(client, run: str = "main", first_only: bool = False) -> dict:
    items = sample()[:1] if first_only else sample()
    with ThreadPoolExecutor(max_workers=5) as pool:
        done = list(pool.map(lambda it: score_item(client, it, run), items))
    res = {"items": {it["id"]: r for it, r in zip(items, done)}}
    (config.RUNS / "results" / ("ch20_first.json" if first_only else "ch20.json")).write_text(
        json.dumps(res, indent=1, default=str), encoding="utf-8", newline="\n")
    return res
