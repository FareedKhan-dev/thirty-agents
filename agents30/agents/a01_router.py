"""Chapter 1: an intent router with a cascade.

A cheap classifier trained on past queries routes the requests it is sure about. Only the uncertain ones
reach the LLM, which chooses among the classifier's top five intents or says it is unsure. An unsure answer
becomes one clarifying question, and a request that fits no intent goes to a person. Personal numbers are
masked before any text reaches a model.
"""

from __future__ import annotations

import csv
import random
import re
import time
from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .. import config, fetch, sanitize
from ..clients import ClaudeClient

CHAPTER = "ch01"
SOURCE = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"
LICENSE = "CC BY 4.0 (PolyAI-LDN/task-specific-datasets LICENSE)"

# One line per intent, in our own words, so the LLM knows what each label means.
MEANING = {
    "activate_my_card": "how to activate a card that has arrived",
    "age_limit": "the minimum age to open or use an account",
    "apple_pay_or_google_pay": "adding the card to Apple Pay or Google Pay",
    "atm_support": "which ATMs the card works at",
    "automatic_top_up": "setting up or changing automatic top-ups",
    "balance_not_updated_after_bank_transfer": "a bank transfer in has not reached the balance",
    "balance_not_updated_after_cheque_or_cash_deposit": "a cheque or cash deposit has not reached the balance",
    "beneficiary_not_allowed": "cannot add or pay a beneficiary",
    "cancel_transfer": "stopping a transfer already sent",
    "card_about_to_expire": "a card that expires soon, and its replacement",
    "card_acceptance": "where the card is accepted for payment",
    "card_arrival": "an ordered card has not arrived yet",
    "card_delivery_estimate": "how long card delivery takes",
    "card_linking": "linking an existing card to the account or app",
    "card_not_working": "the card has stopped working",
    "card_payment_fee_charged": "a fee was charged on a card payment",
    "card_payment_not_recognised": "a card payment the customer did not make",
    "card_payment_wrong_exchange_rate": "a card payment used the wrong exchange rate",
    "card_swallowed": "an ATM kept the card",
    "cash_withdrawal_charge": "a fee was charged on a cash withdrawal",
    "cash_withdrawal_not_recognised": "a cash withdrawal the customer did not make",
    "change_pin": "how to change the card PIN",
    "compromised_card": "the card details may have been stolen or misused",
    "contactless_not_working": "contactless payments fail",
    "country_support": "which countries the service supports",
    "declined_card_payment": "a card payment was declined",
    "declined_cash_withdrawal": "an ATM withdrawal was declined",
    "declined_transfer": "an outgoing transfer was declined",
    "direct_debit_payment_not_recognised": "a direct debit the customer did not set up",
    "disposable_card_limits": "limits on disposable virtual cards",
    "edit_personal_details": "changing name, address or other personal details",
    "exchange_charge": "fees for exchanging currencies",
    "exchange_rate": "which exchange rate is used",
    "exchange_via_app": "how to exchange currency in the app",
    "extra_charge_on_statement": "an unexplained extra charge on the statement",
    "failed_transfer": "a transfer failed",
    "fiat_currency_support": "which currencies can be held or used",
    "get_disposable_virtual_card": "how to get a disposable virtual card",
    "get_physical_card": "how to get a physical card",
    "getting_spare_card": "getting an extra card for the same account",
    "getting_virtual_card": "how to get a virtual card",
    "lost_or_stolen_card": "the card was lost or stolen",
    "lost_or_stolen_phone": "the phone with the app was lost or stolen",
    "order_physical_card": "ordering a physical card",
    "passcode_forgotten": "the app passcode is forgotten",
    "pending_card_payment": "a card payment still shows as pending",
    "pending_cash_withdrawal": "a cash withdrawal still shows as pending",
    "pending_top_up": "a top-up still shows as pending",
    "pending_transfer": "a transfer still shows as pending",
    "pin_blocked": "the PIN is blocked after wrong attempts",
    "receiving_money": "how to receive money into the account",
    "Refund_not_showing_up": "a merchant refund has not appeared",
    "request_refund": "how to ask a merchant for a refund",
    "reverted_card_payment?": "a card payment was reversed or cancelled",
    "supported_cards_and_currencies": "which cards and currencies can be used to top up",
    "terminate_account": "closing the account",
    "top_up_by_bank_transfer_charge": "fees for topping up by bank transfer",
    "top_up_by_card_charge": "fees for topping up by card",
    "top_up_by_cash_or_cheque": "topping up with cash or a cheque",
    "top_up_failed": "a top-up did not go through",
    "top_up_limits": "limits on how much can be topped up",
    "top_up_reverted": "a top-up was reversed after going through",
    "topping_up_by_card": "how to top up with a card",
    "transaction_charged_twice": "the same payment was taken twice",
    "transfer_fee_charged": "a fee was charged on a transfer",
    "transfer_into_account": "how to transfer money into the account",
    "transfer_not_received_by_recipient": "the recipient has not received a transfer",
    "transfer_timing": "how long a transfer takes",
    "unable_to_verify_identity": "identity verification keeps failing",
    "verify_my_identity": "how to verify identity",
    "verify_source_of_funds": "proving where money came from",
    "verify_top_up": "verifying a top-up made with a card",
    "virtual_card_not_working": "the virtual card is not working",
    "visa_or_mastercard": "whether the card is Visa or Mastercard",
    "why_verify_identity": "why identity verification is needed",
    "wrong_amount_of_cash_received": "an ATM gave the wrong amount of cash",
    "wrong_exchange_rate_for_cash_withdrawal": "a cash withdrawal used the wrong exchange rate",
}

# A query we wrote ourselves to show masking: the number is a well-known test card number, not a real one.
PLANTED = ("There is a payment on my card 4539 1488 0343 6467 that I never made, can you help?",
           "card_payment_not_recognised")


def fetch_data() -> None:
    for name in ("train.csv", "test.csv", "categories.json"):
        fetch.get_file(CHAPTER, SOURCE + name, name, license=LICENSE, note="BANKING77, Casanueva et al. 2020")


def load(split: str) -> list[tuple[str, str]]:
    path = fetch.chapter_dir(CHAPTER) / f"{split}.csv"
    with open(path, encoding="utf-8") as f:
        return [(sanitize.clean(r["text"]), r["category"]) for r in csv.DictReader(f)]


def confusable_pairs(clf: "IntentClassifier", held: list[tuple[str, str]], k: int = 5) -> list[tuple[str, str, int]]:
    """The k disjoint intent pairs the classifier mixes up most often on its held-out training slice
    (confusions counted both ways). Free, fixed before any paid call, and blind to the test set. Ties go to
    the alphabetically first pair, so the rule always gives the same answer (decision D6)."""
    pred = [clf.labels[i] for i in clf.proba([t for t, _ in held]).argmax(axis=1)]
    counts: dict[tuple[str, str], int] = {}
    for p, (_, g) in zip(pred, held):
        if p != g:
            pair = tuple(sorted((p, g)))
            counts[pair] = counts.get(pair, 0) + 1
    used, out = set(), []
    for (a, b), n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if a in used or b in used:
            continue
        out.append((a, b, n))
        used.update((a, b))
        if len(out) == k:
            break
    return out


def draw_samples(test: list[tuple[str, str]], pairs: list[tuple[str, str, int]], seed: int = config.SEED) -> dict:
    """30 test queries drawn uniformly, and 30 from the confusable pairs (3 per intent) as a stress test."""
    rng = random.Random(seed)
    idx = list(range(len(test)))
    rng.shuffle(idx)
    uniform = [{"id": f"u{i:02d}", "row": j, "text": test[j][0], "gold": test[j][1]} for i, j in enumerate(idx[:30])]
    stress, rng2 = [], random.Random(seed + 1)
    for a, b, _ in pairs:
        for intent in (a, b):
            rows = [j for j, (_, lab) in enumerate(test) if lab == intent]
            for j in sorted(rng2.sample(rows, 3)):
                stress.append({"id": f"s{len(stress):02d}", "row": j, "text": test[j][0], "gold": intent})
    planted = {"id": "p00", "row": -1, "text": PLANTED[0], "gold": PLANTED[1], "constructed": True}
    return {"uniform": uniform, "stress": stress, "planted": [planted], "pairs": pairs}


# ------------------------------------------------------------------------------------------ the classifier

class IntentClassifier:
    """TF-IDF over words and word pairs, then logistic regression: trained in seconds on a laptop."""

    def __init__(self):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, lowercase=True)
        self.lr = LogisticRegression(C=20.0, max_iter=3000)

    def fit(self, texts: list[str], labels: list[str]) -> "IntentClassifier":
        self.lr.fit(self.vec.fit_transform(texts), labels)
        self.labels = list(self.lr.classes_)
        return self

    def proba(self, texts: list[str]) -> np.ndarray:
        return self.lr.predict_proba(self.vec.transform(texts))

    def top(self, text: str, k: int = 5) -> list[tuple[str, float]]:
        p = self.proba([text])[0]
        order = np.argsort(-p)[:k]
        return [(self.labels[i], float(p[i])) for i in order]


def split_train(train: list[tuple[str, str]], seed: int = config.SEED) -> tuple[list, list]:
    """90% to train the classifier, 10% held out to set its confidence threshold."""
    rng = random.Random(seed)
    idx = list(range(len(train)))
    rng.shuffle(idx)
    cut = int(len(idx) * 0.9)
    return [train[i] for i in idx[:cut]], [train[i] for i in idx[cut:]]


def calibrate(clf: IntentClassifier, held: list[tuple[str, str]], target: float = 0.95) -> float:
    """The lowest confidence threshold at which the queries routed without the LLM are still right at
    least `target` of the time, on queries the classifier never trained on."""
    probs = clf.proba([t for t, _ in held])
    conf = probs.max(axis=1)
    pred = [clf.labels[i] for i in probs.argmax(axis=1)]
    right = np.array([p == g for p, (_, g) in zip(pred, held)])
    best = 1.0
    for t in sorted(set(conf.tolist()), reverse=True):    # exact values, so no mask is ever empty
        mask = conf >= t
        if right[mask].mean() >= target:
            best = float(t)
        else:
            break
    return best


# ------------------------------------------------------------------------------------------ the LLM tier

SYSTEM_RESOLVE = ("You route customer messages for a bank's support team. You get one message and a short list "
                  "of candidate intents. Choose the intent that matches what the customer wants. If two candidates "
                  "fit equally well, answer unsure. If none of them fits, answer none.")

SYSTEM_ALL = ("You route customer messages for a bank's support team. Choose the one intent from the catalog that "
              "matches what the customer wants.")


def catalog_text(intents) -> str:
    return "\n".join(f"- {i}: {MEANING[i]}" for i in intents)


def llm_params(system, user: str, labels: list[str], effort: str = "low", think: bool = False) -> dict:
    """One structured-output request. Classification runs at effort low with thinking off (rule 10); the
    reference arm turns thinking on at effort medium to show the naive way is not held back by settings."""
    schema = {"type": "object", "additionalProperties": False, "required": ["intent", "reason"],
              "properties": {"intent": {"type": "string", "enum": labels}, "reason": {"type": "string"}}}
    params = {"model": config.HAIKU, "max_tokens": 300 if not think else 4000, "system": system,
              "messages": [{"role": "user", "content": user}],
              "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": schema}}}
    if not think:
        params["thinking"] = {"type": "disabled"}
    return params


def llm_label_all(client: ClaudeClient, text: str, run: str, effort: str = "low",
                  think: bool = False) -> tuple[str, object]:
    """The naive way: the LLM reads the whole catalog of 77 intents for every query."""
    system = [{"type": "text", "text": SYSTEM_ALL + "\n\nCatalog:\n" + catalog_text(sorted(MEANING)),
               "cache_control": {"type": "ephemeral"}}]
    r = client.create(llm_params(system, f"Message: {text}", sorted(MEANING), effort, think),
                      role="label-all-thinking" if think else "label-all", run=run)
    return (r.json()["intent"] if r.ok else "error"), r


def llm_resolve(client: ClaudeClient, text: str, top: list[tuple[str, float]], run: str) -> tuple[str, object]:
    cands = [i for i, _ in top]
    user = f"Message: {text}\n\nCandidates:\n{catalog_text(cands)}"
    r = client.create(llm_params(SYSTEM_RESOLVE, user, cands + ["unsure", "none"]), role="resolve", run=run)
    return (r.json()["intent"] if r.ok else "error"), r


@dataclass
class Decision:
    tier: str                 # classifier, llm, clarify, human
    intent: str | None        # None when the query was escalated (clarify or human)
    confidence: float
    top: list = field(default_factory=list)
    masked: dict = field(default_factory=dict)
    sent_text: str = ""       # what reached the LLM, if anything did
    cost: float = 0.0
    latency_s: float = 0.0
    question: str = ""


def route(text: str, clf: IntentClassifier, threshold: float, client: ClaudeClient, run: str) -> Decision:
    t0 = time.perf_counter()
    masked, counts = sanitize.redact(text)
    top = clf.top(masked, 5)
    if top[0][1] >= threshold:
        return Decision("classifier", top[0][0], top[0][1], top, counts, "", 0.0, time.perf_counter() - t0)
    intent, r = llm_resolve(client, masked, top, run)
    lat = (time.perf_counter() - t0) if not r.cached else r.latency_s
    if intent in MEANING:
        return Decision("llm", intent, top[0][1], top, counts, masked, r.list_cost, lat)
    if intent == "unsure":
        a, b = top[0][0], top[1][0]
        q = f"Just to be sure: is this about {MEANING[a]}, or {MEANING[b]}?"
        return Decision("clarify", None, top[0][1], top, counts, masked, r.list_cost, lat, q)
    return Decision("human", None, top[0][1], top, counts, masked, r.list_cost, lat)


# ------------------------------------------------------------------------------------------ the experiment

def purpose_check(clf: IntentClassifier, threshold: float, test: list[tuple[str, str]]) -> dict:
    """Free check (plan v3, rule 7): the cascade pays only if the classifier settles a large share of real
    queries alone, at the precision we asked for, and still leaves some it is unsure about."""
    probs = clf.proba([t for t, _ in test])
    conf = probs.max(axis=1)
    right = np.array([clf.labels[i] == g for i, (_, g) in zip(probs.argmax(axis=1), test)])
    auto = conf >= threshold
    return {"n": len(test), "threshold": round(threshold, 4), "auto_share": round(float(auto.mean()), 4),
            "auto_precision": round(float(right[auto].mean()), 4), "unsure_share": round(float(1 - auto.mean()), 4),
            "classifier_alone_accuracy": round(float(right.mean()), 4),
            "passes": bool(auto.mean() >= 0.5 and (1 - auto.mean()) > 0)}


def setup(seed: int = config.SEED) -> dict:
    """Everything free: the data, the classifier, its threshold, the purpose check and the samples."""
    fetch_data()
    train, test = load("train"), load("test")
    fit_rows, held = split_train(train, seed)
    clf = IntentClassifier().fit([t for t, _ in fit_rows], [lab for _, lab in fit_rows])
    threshold = calibrate(clf, held)
    pairs = confusable_pairs(clf, held)
    return {"n_train": len(fit_rows), "n_held": len(held), "n_test": len(test), "clf": clf, "threshold": threshold,
            "check": purpose_check(clf, threshold, test), "pairs": pairs,
            "samples": draw_samples(test, pairs, seed)}


def run_item(item: dict, clf: IntentClassifier, threshold: float, client: ClaudeClient, run: str,
             thinking_ref: bool = False) -> dict:
    naive, rn = llm_label_all(client, item["text"], run)
    d = route(item["text"], clf, threshold, client, run)
    row = {"id": item["id"], "gold": item["gold"], "text": item["text"],
           "naive": naive, "naive_cost": rn.list_cost, "naive_latency_s": round(rn.latency_s, 3),
           "naive_saw_card_digits": bool(re.search(r"\d{4} \d{4}", item["text"])),
           "tier": d.tier, "agent": d.intent, "agent_cost": d.cost, "agent_latency_s": round(d.latency_s, 4),
           "confidence": round(d.confidence, 4), "top": [(i, round(p, 4)) for i, p in d.top],
           "masked": d.masked, "question": d.question}
    if thinking_ref:   # the naive way again, thinking at effort medium: a reference line, not a third design
        ref, rr = llm_label_all(client, item["text"], run, effort="medium", think=True)
        row.update({"naive_thinking": ref, "naive_thinking_cost": rr.list_cost,
                    "naive_thinking_latency_s": round(rr.latency_s, 3),
                    "naive_thinking_output_tokens": (rr.usage or {}).get("output_tokens", 0)})
    return row


def score(rows: list[dict]) -> dict:
    n = len(rows)
    out = {"n": n}
    out["naive"] = {"right": sum(r["naive"] == r["gold"] for r in rows),
                    "wrong": sum(r["naive"] != r["gold"] for r in rows), "escalated": 0,
                    "llm_calls": n, "cost": sum(r["naive_cost"] for r in rows),
                    "mean_latency_s": sum(r["naive_latency_s"] for r in rows) / n}
    routed = [r for r in rows if r["agent"] is not None]
    out["agent"] = {"right": sum(r["agent"] == r["gold"] for r in routed),
                    "wrong": sum(r["agent"] != r["gold"] for r in routed),
                    "escalated": n - len(routed),
                    "llm_calls": sum(r["tier"] != "classifier" for r in rows),
                    "cost": sum(r["agent_cost"] for r in rows),
                    "mean_latency_s": sum(r["agent_latency_s"] for r in rows) / n,
                    "tiers": {t: sum(r["tier"] == t for r in rows) for t in ("classifier", "llm", "clarify", "human")}}
    for arm in ("naive", "agent"):
        out[arm]["usd_per_1000"] = out[arm]["cost"] / n * 1000 if n else 0.0
    # the classifier alone, always taking its top intent: free, and the cascade must beat it too
    out["classifier_alone"] = {"right": sum(r["top"][0][0] == r["gold"] for r in rows),
                               "wrong": sum(r["top"][0][0] != r["gold"] for r in rows), "escalated": 0,
                               "llm_calls": 0, "cost": 0.0, "usd_per_1000": 0.0}
    if rows and "naive_thinking" in rows[0]:
        cost = sum(r["naive_thinking_cost"] for r in rows)
        out["naive_thinking"] = {"right": sum(r["naive_thinking"] == r["gold"] for r in rows),
                                 "wrong": sum(r["naive_thinking"] != r["gold"] for r in rows), "escalated": 0,
                                 "llm_calls": n, "cost": cost, "usd_per_1000": cost / n * 1000,
                                 "mean_latency_s": sum(r["naive_thinking_latency_s"] for r in rows) / n,
                                 "mean_output_tokens": sum(r["naive_thinking_output_tokens"] for r in rows) / n}
    return out


def exhibit(rows: list[dict]) -> str | None:
    """The plan's exhibit rule: the first item, in sample order, that the naive way got wrong and the
    cascade got right."""
    for r in rows:
        if r["naive"] != r["gold"] and r["agent"] == r["gold"]:
            return r["id"]
    return None
