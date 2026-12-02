"""BM25, the keyword ranking most search engines start from, small enough to read in one sitting.

A document scores high for a query when it contains the query's rare words, and each extra repeat of a word adds less
than the one before. Long documents are scaled down so they do not win on length alone.
"""

from __future__ import annotations

import math
import re
from collections import Counter

STOP = frozenset("a an and are as at be by for from has have how in is it its of on or that the this to was were what "
                 "when where which who whose with".split())


def tokens(text: str) -> list[str]:
    """Lower-case words, with names like link_to_member or heroName split into their parts."""
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text or "")
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.2, b: float = 0.75):
        self.docs = [Counter(tokens(d)) for d in docs]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lens) / max(1, len(self.lens))
        df = Counter(w for d in self.docs for w in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query: str) -> list[float]:
        q = tokens(query)
        out = []
        for d, n in zip(self.docs, self.lens):
            s = 0.0
            for w in q:
                tf = d.get(w, 0)
                if tf:
                    s += self.idf[w] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * n / self.avg))
            out.append(s)
        return out

    def top(self, query: str, k: int) -> list[int]:
        """The indexes of the k best documents, best first (ties keep the documents' order)."""
        s = self.scores(query)
        return sorted(range(len(s)), key=lambda i: (-s[i], i))[:k]
