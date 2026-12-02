"""Scoring and statistics shared by every chapter: answer matching, intervals and paired tests."""

from __future__ import annotations

import math
import random
import re
import string
from collections import Counter


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for k successes in n trials; honest at small n and at 0 or n."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p for paired pass/fail outcomes: b items only the new arm got right, c items
    only the old arm got right. With no real difference each discordant item is a fair coin."""
    m = b + c
    if m == 0:
        return 1.0
    tail = sum(math.comb(m, i) for i in range(0, min(b, c) + 1)) / 2 ** m
    return min(1.0, 2 * tail)


def paired_bootstrap(a: list[float], b: list[float], n: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of (b - a) over paired items, with a 95% percentile interval from resampling the items."""
    if len(a) != len(b) or not a:
        raise ValueError("paired_bootstrap needs two equal, non-empty lists")
    diffs = [y - x for x, y in zip(a, b)]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n))
    return (sum(diffs) / len(diffs), means[int(0.025 * n)], means[int(0.975 * n) - 1])


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Chance that k tries drawn from n, of which c passed, all pass (the unbiased pass^k estimator)."""
    if k > n:
        raise ValueError(f"k={k} is more than the {n} trials run")
    return math.comb(c, k) / math.comb(n, k)


def normalize_answer(s: str) -> str:
    """Lowercase, drop punctuation and articles, squeeze spaces: the usual short-answer normalization."""
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, golds) -> float:
    golds = [golds] if isinstance(golds, str) else list(golds)
    return float(any(normalize_answer(pred) == normalize_answer(g) for g in golds))


def token_f1(pred: str, golds) -> float:
    golds = [golds] if isinstance(golds, str) else list(golds)
    best = 0.0
    p = normalize_answer(pred).split()
    for g in golds:
        t = normalize_answer(g).split()
        common = Counter(p) & Counter(t)
        same = sum(common.values())
        if not p or not t:
            f = float(p == t)
        elif same == 0:
            f = 0.0
        else:
            prec, rec = same / len(p), same / len(t)
            f = 2 * prec * rec / (prec + rec)
        best = max(best, f)
    return best


def set_f1(pred, gold) -> tuple[float, float, float]:
    """Precision, recall and F1 of two sets (codes, labels, passage ids). Two empty sets score 1."""
    p, g = set(pred), set(gold)
    if not p and not g:
        return (1.0, 1.0, 1.0)
    tp = len(p & g)
    prec = tp / len(p) if p else 0.0
    rec = tp / len(g) if g else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return (prec, rec, f1)


def rate_line(name: str, k: int, n: int, width: int = 34) -> str:
    """One aligned line: name, k of n, the rate and its Wilson interval."""
    lo, hi = wilson(k, n)
    rate = k / n if n else 0.0
    return f"  {name:<{width}s} {k:>4d} / {n:<4d} {rate:6.3f}   [{lo:.3f}, {hi:.3f}]"
