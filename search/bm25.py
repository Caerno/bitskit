"""Okapi BM25 over word forms plus 5-character prefixes (cheap stemming for Russian inflection).
Incremental: add / remove keep document frequencies; idf is computed per query term with the same formula, so scores equal
a fresh build over the same documents."""
import math, re
from collections import Counter
import numpy as np

WORD = re.compile(r"\w+", re.U)


def tokens(s):
    w = WORD.findall(s.lower())
    return w + [x[:5] for x in w if len(x) > 5]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        """docs: list of token lists"""
        self.k1, self.b = k1, b
        self.tf, self.len, self.df = [], [], Counter()
        self.add(docs)

    def add(self, docs):
        for d in docs:
            t = Counter(d); self.tf.append(t); self.len.append(len(d)); self.df.update(t.keys())
        self._stats()

    def remove(self, idx):
        """drop documents by position"""
        drop = set(idx)
        for i in drop: self.df.subtract(self.tf[i].keys())
        self.df = +self.df  # forget terms no document has any more
        self.tf = [t for i, t in enumerate(self.tf) if i not in drop]; self.len = [x for i, x in enumerate(self.len) if i not in drop]
        self._stats()

    def _stats(self):
        self.avg = sum(self.len) / max(len(self.tf), 1); self._idf = {}

    def idf(self, w):
        v = self._idf.get(w)
        if v is None:
            n, f = len(self.tf), self.df[w]; v = self._idf[w] = math.log(1 + (n - f + 0.5) / (f + 0.5))
        return v

    def scores(self, q):
        s = np.zeros(len(self.tf), dtype=np.float32)
        idf = {w: self.idf(w) for w in set(q) if w in self.df}
        q = [w for w in q if w in idf]  # words no document has add nothing; dropping them keeps every sum as it was
        if not q: return s
        for i, t in enumerate(self.tf):
            for w in q:
                f = t.get(w)
                if f:
                    s[i] += idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return s
