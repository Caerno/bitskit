"""Поиск по документам без scipy: BM25 по основам + TF-IDF символьных 3–5-грамм (опечатки), слияние RRF.
Документ — dict с полями; веса полей задаёт вызывающий. Строится при загрузке (сотни–тысячи документов — доли секунды)."""
import collections
import math

from .text import STEM, STOP, words


def field_text(doc, f):
    v = doc.get(f) or ""
    return " ; ".join(map(str, v)) if isinstance(v, (list, tuple)) else str(v)


def analyze(text, glossary=None):
    ws = [w for w in words(text) if w not in STOP]
    if glossary:
        ws = [y for w in ws for y in glossary.get(w, [w])]
    return STEM(ws)


class BM25:
    def __init__(self, docs, fields, glossary=None, k1=1.2, b=0.75):
        self.gl = glossary
        df = collections.Counter()
        self.tf, lens = [], []
        for d in docs:
            c = collections.Counter()
            for f, wgt in fields.items():
                for w in analyze(field_text(d, f), glossary):
                    c[w] += wgt
            self.tf.append(dict(c))
            df.update(c.keys())
            lens.append(sum(c.values()) or 1)
        n = max(len(docs), 1)
        self.avg = sum(lens) / n if lens else 1
        self.lens, self.k1, self.b = lens, k1, b
        self.idf = {w: math.log(1 + (n - m + 0.5) / (m + 0.5)) for w, m in df.items()}
        self.post = collections.defaultdict(list)
        for i, c in enumerate(self.tf):
            for w, f in c.items():
                self.post[w].append((i, f))

    def search(self, qstems, k=10):
        sc = collections.defaultdict(float)
        for w in set(qstems):
            idf = self.idf.get(w)
            if idf is None:
                continue
            for i, f in self.post[w]:
                sc[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg))
        return sorted(sc.items(), key=lambda x: -x[1])[:k]


def grams(ws, lo=3, hi=5):
    c = collections.Counter()
    for t in ws:
        s = "<" + t + ">"
        for m in range(lo, hi + 1):
            for i in range(len(s) - m + 1):
                c[s[i:i + m]] += 1
    return c


class CharNgrams:
    def __init__(self, docs, fields):
        rows = [grams([w for f in fields for w in words(field_text(d, f)) if w not in STOP]) for d in docs]
        df = collections.Counter(g for r in rows for g in r)
        n = max(len(rows), 1)
        self.idf = {g: math.log(n / c) + 1 for g, c in df.items()}
        self.post = collections.defaultdict(list)
        for i, r in enumerate(rows):
            v = {g: f * self.idf[g] for g, f in r.items()}
            nrm = math.sqrt(sum(x * x for x in v.values())) or 1
            for g, x in v.items():
                self.post[g].append((i, x / nrm))

    def search(self, text, k=10):
        q = grams([w for w in words(text) if w not in STOP])
        v = {g: f * self.idf[g] for g, f in q.items() if g in self.idf}
        nrm = math.sqrt(sum(x * x for x in v.values())) or 1
        sc = collections.defaultdict(float)
        for g, x in v.items():
            for i, y in self.post[g]:
                sc[i] += x / nrm * y
        return sorted(sc.items(), key=lambda x: -x[1])[:k]


def rrf(lists, k=10, c=60):
    sc = collections.defaultdict(float)
    for lst in lists:
        for r, (i, _) in enumerate(lst):
            sc[i] += 1 / (c + r + 1)
    return sorted(sc.items(), key=lambda x: -x[1])[:k]


class Index:
    """Два поисковика + покрытие: какая доля основ запроса есть в документе (признак уверенности, не зависящий от
    размера корпуса)."""

    def __init__(self, docs, fields, char_fields=None, glossary=None):
        self.docs = docs
        self.gl = {k: words(v) for k, v in (glossary or {}).items()}
        self.bm = BM25(docs, fields, self.gl)
        self.ch = CharNgrams(docs, char_fields or list(fields))
        self.doc_stems = [set(tf) for tf in self.bm.tf]

    def query(self, text, k=5):
        q = analyze(text, self.gl)
        a, b = self.bm.search(q, k * 2), self.ch.search(text, k * 2)
        fused = rrf([a, b], k)
        top_bm = a[0][0] if a else None
        top_ch = b[0][0] if b else None
        out = []
        qs = set(q)
        for i, _ in fused:
            cover = len(qs & self.doc_stems[i]) / len(qs) if qs else 0.0
            out.append({"i": i, "cover": cover, "agree": i == top_bm == top_ch,
                        "ch": dict(b).get(i, 0.0)})
        return q, out
