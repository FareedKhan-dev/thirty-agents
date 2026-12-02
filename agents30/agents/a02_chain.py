"""Chapter 2: a prompt chain with gates, for receipts whose totals must add up.

A receipt goes into the books as a record: its lines, subtotal, tax, service charge, discount and total. An extraction
that misreads one amount or skips one line still looks plausible, and nobody checks it until the books do not
balance. The chain splits the job into fixed steps written by the developer, and code checks the arithmetic between
them: the lines must add up to the subtotal, and the subtotal with its charges and discount to the total. Only the
fields that fail are read again, and a record that still fails goes to a person instead of the books.

The sample is CORD v2 (Park and others, 2019, CC BY 4.0): Indonesian shop and restaurant receipts with their parsed
ground truth. Every amount below is kept in hundredths of the currency unit, as an integer.
"""

from __future__ import annotations

import json
import random
import re
import statistics

from .. import config, fetch

CHAPTER = "ch02"
DATASET = "naver-clova-ix/cord-v2"
LICENSE = "CC BY 4.0"
SPLITS = ("validation", "test")
MIN_LINES = 3      # plan v3 asked for 5 and a discount or multi-quantity line; D14 records why it is 3


# ------------------------------------------------------------------------------------------ amounts and records

def money(s) -> int | None:
    """An amount as printed ("45,500", "45.500", "Rp.9.999", "99,999.99", "-5,000") in hundredths, or None.
    A separator followed by exactly two final digits marks decimals; every other separator groups thousands."""
    if isinstance(s, list):
        s = s[0] if s else None
    if s is None or isinstance(s, (int, float)):
        return None if s is None else round(float(s) * 100)
    neg = "-" in s or "(" in s
    t = re.sub(r"[^0-9.,]", "", s)
    if not re.search(r"\d", t):
        return None
    m = re.search(r"[.,](\d{2})$", t)
    if m:
        v = int(re.sub(r"[.,]", "", t[:m.start()]) or "0") * 100 + int(m.group(1))
    else:
        v = int(re.sub(r"[.,]", "", t)) * 100
    return -v if neg else v


def count(s) -> int:
    m = re.search(r"\d+", s if isinstance(s, str) else str(s or ""))
    return int(m.group()) if m else 1


def record_of(gt_parse: dict) -> dict:
    """The fields the books need, from CORD's parse: priced lines, subtotal, tax, service, discount, total."""
    menu = gt_parse.get("menu") or []
    menu = [menu] if isinstance(menu, dict) else menu
    st = gt_parse.get("sub_total") or {}
    tt = gt_parse.get("total") or {}
    st = st if isinstance(st, dict) else {}
    tt = tt if isinstance(tt, dict) else {}
    lines = [{"name": it.get("nm") if isinstance(it.get("nm"), str) else " ".join(it.get("nm") or []),
              "count": count(it.get("cnt")), "price": money(it.get("price"))}
             for it in menu if money(it.get("price")) is not None]
    disc = money(st.get("discount_price"))
    return {"lines": lines, "subtotal": money(st.get("subtotal_price")), "tax": money(st.get("tax_price")),
            "service": money(st.get("service_price")), "discount": abs(disc) if disc is not None else None,
            "total": money(tt.get("total_price"))}


def gates(rec: dict) -> list[str]:
    """The arithmetic a correct record must satisfy. Each name returned is a gate that failed."""
    failed = []
    if rec.get("subtotal") is None or sum((x.get("price") or 0) for x in rec["lines"]) != rec["subtotal"]:
        failed.append("lines")
    parts = [rec.get(k) or 0 for k in ("tax", "service")]
    if None in (rec.get("subtotal"), rec.get("total")) or rec["subtotal"] + sum(parts) - (rec.get("discount") or 0) != rec["total"]:
        failed.append("total")
    return failed


def qualifies(rec: dict) -> bool:
    """D14: at least 3 priced lines, a tax or service line, and ground truth that passes both gates."""
    return len(rec["lines"]) >= MIN_LINES and (rec["tax"] is not None or rec["service"] is not None) and not gates(rec)


# ------------------------------------------------------------------------------------------ Stage 0 data

def fetch_ground_truth() -> list[dict]:
    """Every validation and test receipt's ground truth and image size (the rows API, ten rows at a time)."""
    out = []
    for split in SPLITS:
        for off in range(0, fetch.hf_size(DATASET, "default", split), 10):
            for j, r in enumerate(fetch.hf_rows(DATASET, "default", split, off, 10)):
                gt = json.loads(r["ground_truth"])
                out.append({"split": split, "idx": off + j, "gt_parse": gt["gt_parse"],
                            "valid_line": gt.get("valid_line"), "width": int(r["image"]["width"]),
                            "height": int(r["image"]["height"])})
    return out


def build_data() -> dict:
    p = fetch.chapter_dir(CHAPTER) / "cord_gt.json"
    if p.exists():
        return {"receipts": fetch.load_json(CHAPTER, "cord_gt.json")}
    rows = fetch_ground_truth()
    fetch.save_json(CHAPTER, "cord_gt.json", rows, source=f"https://huggingface.co/datasets/{DATASET}",
                    license=LICENSE, note="ground truth of all 200 validation and test receipts; images fetched apart")
    return {"receipts": rows}


def key(r: dict) -> str:
    return f"{r['split']}_{r['idx']:03d}"


def draw_sample(receipts: list[dict], n: int = 25, seed: int = config.SEED) -> list[dict]:
    eligible = sorted((r for r in receipts if qualifies(record_of(r["gt_parse"]))), key=key)
    return sorted(random.Random(seed).sample(eligible, n), key=key)


def fetch_images(sample: list[dict]) -> dict[str, str]:
    """Download each sampled receipt's image now: the rows API's image links expire."""
    out = {}
    for r in sample:
        name = f"img/{key(r)}.jpg"
        if not (fetch.chapter_dir(CHAPTER) / name).exists():
            row = fetch.hf_rows(DATASET, "default", r["split"], r["idx"], 1)[0]
            fetch.get_file(CHAPTER, row["image"]["src"], name, license=LICENSE,
                           note=f"CORD v2 {r['split']} receipt {r['idx']}")
        out[key(r)] = name
    return out


# ------------------------------------------------------------------------------------------ the free check

def text_height(r: dict) -> float | None:
    """The median height in pixels of the receipt's words, from CORD's word boxes."""
    hs = []
    for line in r.get("valid_line") or []:
        for w in line.get("words") or []:
            q = w.get("quad") or {}
            if all(k in q for k in ("y1", "y2", "y3", "y4")):
                hs.append((q["y3"] + q["y4"] - q["y1"] - q["y2"]) / 2)
    return statistics.median(hs) if hs else None


def perturb(rec: dict, kind: str, rng: random.Random) -> dict:
    """One plausible extraction error: a digit changed in one line's price, or one line dropped."""
    out = json.loads(json.dumps(rec))
    if kind == "drop":
        out["lines"].pop(rng.randrange(len(out["lines"])))
    else:   # a digit of a whole-unit amount: a line priced 10 or more, never a free line
        i = rng.choice([j for j, x in enumerate(out["lines"]) if x["price"] >= 1000])
        p = out["lines"][i]["price"]
        k = rng.randrange(len(str(p)) - 2)
        d = str(p)[k]
        out["lines"][i]["price"] = int(str(p)[:k] + str((int(d) + rng.randint(1, 9)) % 10) + str(p)[k + 1:])
    return out


def resize_scale(client, sample: list[dict]) -> dict[str, float]:
    """How much the model's image limit shrinks each receipt, measured for free with the token counter: an image
    costs about width x height / 750 tokens after resizing."""
    base = client.count_tokens({"model": config.HAIKU, "messages": [{"role": "user", "content": "x"}]})
    out = {}
    for r in sample:
        n = client.count_tokens({"model": config.HAIKU, "messages": [{"role": "user", "content": [
            image_block(key(r)), {"type": "text", "text": "x"}]}]}) - base
        out[key(r)] = min(1.0, (n * 750 / (r["width"] * r["height"])) ** 0.5)
    return out


def free_check(receipts: list[dict], sample: list[dict], scale: dict[str, float] | None = None) -> dict:
    """Plan v3, rule 7, for free: how many receipts qualify; gold passes both gates; every perturbed record fails one;
    and how tall the text is once the model's image limit has shrunk the image (scale per receipt)."""
    rng = random.Random(config.SEED)
    recs = {key(r): record_of(r["gt_parse"]) for r in sample}
    caught = {"digit": 0, "drop": 0}
    for k in recs:
        for kind in caught:
            caught[kind] += bool(gates(perturb(recs[k], kind, rng)))
    heights = {key(r): text_height(r) for r in sample}
    out = {"receipts": len(receipts), "qualify": sum(qualifies(record_of(r["gt_parse"])) for r in receipts),
           "sample": len(sample), "gold_pass": sum(not gates(v) for v in recs.values()),
           "perturbed_caught": caught, "text_height_px": heights}
    if scale:
        out["text_height_after_resize_px"] = {k: round(h * scale[k], 1) for k, h in heights.items() if h}
    return out


# ------------------------------------------------------------------------------------------ the model calls

def image_block(k: str) -> dict:
    import base64

    data = (fetch.chapter_dir(CHAPTER) / f"img/{k}.jpg").read_bytes()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.b64encode(data).decode()}}


AMOUNT = {"type": "string", "description": "exactly as printed, with its separators; empty when the receipt has none"}
SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["lines", "subtotal", "tax", "service", "discount", "total"],
          "properties": {"lines": {"type": "array", "items": {
              "type": "object", "additionalProperties": False, "required": ["name", "count", "price"],
              "properties": {"name": {"type": "string"}, "count": {"type": "string"}, "price": AMOUNT}}},
              "subtotal": AMOUNT, "tax": AMOUNT, "service": AMOUNT, "discount": AMOUNT, "total": AMOUNT}}

FIELDS_GUIDE = ("'lines' are the items bought, each with its name, its count (1 when none is printed) and its line "
                "price, the amount printed on that item's line. subtotal, tax, service, discount and total are the "
                "receipt's own summary amounts; leave a field empty when the receipt prints none. Payment lines such as "
                "cash, card, coupon, voucher and change are not part of the record. Copy every amount exactly as "
                "printed, with its separators, and do not compute anything.")
ONE_CALL = "You turn a photographed receipt into a bookkeeping record. " + FIELDS_GUIDE
REREAD = ("A record taken from this receipt failed an arithmetic check. Look at the receipt image again, read the "
          "amounts named in the check carefully, and return the whole record with any amount you misread corrected. "
          "Change only what the image shows to be wrong. " + FIELDS_GUIDE)


def _params(system: str, content, max_tokens: int = 3000, schema: bool = True) -> dict:
    p = {"model": config.HAIKU, "max_tokens": max_tokens, "system": system,
         "messages": [{"role": "user", "content": content}], "thinking": {"type": "disabled"},
         "output_config": {"effort": "low"}}
    if schema:
        p["output_config"]["format"] = {"type": "json_schema", "schema": SCHEMA}
    return p


def parsed(raw: dict) -> dict:
    """The model's record (amounts as printed) parsed by code into hundredths."""
    def amount(k):
        return money(raw.get(k) or None)

    disc = amount("discount")
    return {"lines": [{"name": x["name"], "count": count(x["count"]), "price": money(x["price"])}
                      for x in raw["lines"] if money(x["price"]) is not None],
            "subtotal": amount("subtotal"), "tax": amount("tax"), "service": amount("service"),
            "discount": abs(disc) if disc is not None else None, "total": amount("total")}


def one_call(client, k: str, run: str) -> dict:
    """The naive way: one call reads the image and fills the record, which goes straight into the books."""
    r = client.create(_params(ONE_CALL, [image_block(k), {"type": "text", "text": "Fill the record."}]),
                      role="one-call", run=run)
    return {"record": parsed(r.json()) if r.ok else None, "raw": r.json() if r.ok else None, "calls": 1,
            "cost": r.list_cost}


def describe(rec: dict, failed: list[str]) -> str:
    """The failed checks in words, with the numbers, for the re-read."""
    def amt(v):
        return "missing" if v is None else f"{v / 100:,.2f}"
    out = []
    if "lines" in failed:
        out.append(f"The line prices add up to {amt(sum(x['price'] for x in rec['lines']))}, but the subtotal reads "
                   f"{amt(rec.get('subtotal'))}.")
    if "total" in failed:
        out.append(f"Subtotal {amt(rec.get('subtotal'))} + tax {amt(rec.get('tax') or 0)} + service "
                   f"{amt(rec.get('service') or 0)} - discount {amt(rec.get('discount') or 0)} does not equal the total "
                   f"{amt(rec.get('total'))}.")
    return " ".join(out)


def chain(client, k: str, run: str, first: dict | None = None, max_rereads: int = 2) -> dict:
    """The chain: the same first read as the one call, then the gates; a failed gate sends the image back with the
    failed sum named, at most twice, and a record that still fails goes to a person instead of the books.

    D16: the pilot began with a transcription step, which added misreads of its own; the first step is now the
    one call itself, so the chain's first answer is the naive answer and the comparison isolates the checks."""
    first = first or one_call(client, k, run)
    calls, cost, steps = 1, first["cost"], []
    raw = first["raw"]
    if raw is None:
        return {"record": None, "raw": None, "steps": [], "status": "review", "calls": calls, "cost": cost}
    rec = parsed(raw)
    failed = gates(rec)
    steps.append({"step": "first read", "failed": failed})
    for i in range(max_rereads):
        if not failed:
            break
        msg = (f"The record:\n{json.dumps(raw, ensure_ascii=False)}\n\nThe check that failed: {describe(rec, failed)}")
        r = client.create(_params(REREAD, [image_block(k), {"type": "text", "text": msg}]), role="reread", run=run)
        calls, cost = calls + 1, cost + r.list_cost
        raw = r.json()
        rec = parsed(raw)
        failed = gates(rec)
        steps.append({"step": f"reread {i + 1}", "failed": failed})
    status = "passed" if len(steps) == 1 and not failed else ("fixed" if not failed else "review")
    return {"record": rec, "raw": raw, "steps": steps, "status": status, "calls": calls,
            "cost": cost}


# ------------------------------------------------------------------------------------------ scoring

def compare(pred: dict | None, gold: dict) -> dict:
    """Line prices as a multiset (names vary in spelling), and the five summary amounts exactly."""
    if pred is None:
        return {"right": False, "line_f1": 0.0, "lines_right": False, "summary_right": False, "wrong_fields": ["all"]}
    from collections import Counter

    p, g = Counter(x["price"] for x in pred["lines"]), Counter(x["price"] for x in gold["lines"])
    hit = sum((p & g).values())
    prec = hit / max(1, sum(p.values()))
    rec_ = hit / max(1, sum(g.values()))
    f1 = 0.0 if hit == 0 else 2 * prec * rec_ / (prec + rec_)
    wrong = [k for k in ("subtotal", "tax", "service", "discount", "total") if (pred.get(k) or None) != (gold.get(k) or None)]
    return {"right": p == g and not wrong, "line_f1": round(f1, 3), "lines_right": p == g,
            "summary_right": not wrong, "wrong_fields": wrong + ([] if p == g else ["lines"])}


def run_item(client, r: dict, run: str) -> dict:
    k = key(r)
    gold = record_of(r["gt_parse"])
    naive = one_call(client, k, run)
    ch = chain(client, k, run, first=naive)
    nv = compare(naive["record"], gold)
    cv = compare(ch["record"], gold)
    return {"id": k, "gold_lines": len(gold["lines"]),
            "naive": {**nv, "gates_failed": gates(naive["record"]) if naive["record"] else ["no record"],
                      "calls": naive["calls"], "cost": naive["cost"]},
            "chain": {**cv, "status": ch["status"], "steps": ch["steps"], "calls": ch["calls"], "cost": ch["cost"]}}


def score(rows: list[dict]) -> dict:
    """Right records, and where the wrong ones went: into the books unnoticed, or to a person."""
    n = len(rows)
    nv = {"right": sum(x["naive"]["right"] for x in rows),
          "wrong_a_gate_would_catch": sum(not x["naive"]["right"] and bool(x["naive"]["gates_failed"]) for x in rows),
          "wrong_that_pass_the_gates": sum(not x["naive"]["right"] and not x["naive"]["gates_failed"] for x in rows),
          "line_f1": round(sum(x["naive"]["line_f1"] for x in rows) / n, 3),
          "cost": sum(x["naive"]["cost"] for x in rows), "calls": sum(x["naive"]["calls"] for x in rows)}
    ch = {"right": sum(x["chain"]["right"] for x in rows),
          "status": {s: sum(x["chain"]["status"] == s for x in rows) for s in ("passed", "fixed", "review")},
          "wrong_into_the_books": sum(not x["chain"]["right"] and x["chain"]["status"] != "review" for x in rows),
          "right_sent_to_review": sum(x["chain"]["right"] and x["chain"]["status"] == "review" for x in rows),
          "wrong_sent_to_review": sum(not x["chain"]["right"] and x["chain"]["status"] == "review" for x in rows),
          "line_f1": round(sum(x["chain"]["line_f1"] for x in rows) / n, 3),
          "cost": sum(x["chain"]["cost"] for x in rows), "calls": sum(x["chain"]["calls"] for x in rows)}
    return {"n": n, "naive": nv, "chain": ch}
