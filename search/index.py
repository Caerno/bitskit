"""Hybrid search over agent-memory records. Ranking unit = the record: dense (encoder on the record without its '> …' metadata header)
+ BM25 on the whole record, each min-max normalised over its top-100, 0.4 dense + 0.6 BM25. Shown text: a record of <= 1500 chars and
<= 25 non-empty lines whole; a longer one — its best chunk (same fusion on chunk level) with the record title. Paging: one ranking of
10 per query, page 1 = places 1–5, page 2 = 6–10, no repeats. Every call can append one JSON line to a usage log.
"Don't know": `abstain` is True when the raw cosine of the best record is below `abstain_below` (per model: meta.json "abstain_below",
or the argument). Results are still returned with their raw scores; the caller decides what to show. Raw cosine, not the fused score:
min-max stretches any query's best candidate to ~1, and raw BM25 depends on corpus statistics. `dense_top1` is the best raw cosine over
all records (what the threshold was calibrated on), not the cosine of the first place. A threshold is tied to the model file:
meta.json "abstain_file" names it, and a different loaded file switches "don't know" off with a warning.
All the numbers above are constructor parameters; the defaults are the measured ones."""
import hashlib, json, threading, time, warnings
from collections import OrderedDict
import numpy as np
from .bm25 import BM25, tokens
from .chunk import chunk
from .encoder import Encoder
from .._sink import emit

W_DENSE, TOP_NORM, DEPTH, PAGE = 0.4, 100, 10, 5
CACHE = 512  # rankings kept for page 2
WHOLE_CHARS, WHOLE_LINES = 1500, 25


def strip_header(text):
    """drop leading metadata lines ('> author, dates, watchers'); keep the text if the body is too short"""
    lines = text.splitlines(); i = 0
    while i < len(lines) and (lines[i].startswith(">") or not lines[i].strip()): i += 1
    body = "\n".join(lines[i:]).strip()
    return body if len(body) >= 40 else text


def mm(s, k=TOP_NORM):  # min-max over the top k
    if s.size == 0: return s
    o = np.argsort(-s)[:k]; v = np.zeros_like(s); x = s[o]; v[o] = (x - x.min()) / (x.max() - x.min() + 1e-9); return v


def fuse(dense, bm, w=W_DENSE, k=TOP_NORM):
    return w * mm(dense, k) + (1 - w) * mm(bm, k)


class Index:
    def __init__(self, records, model_dir=None, encoder=None, log=None, abstain_below=None, *, w_dense=W_DENSE, top_norm=TOP_NORM,
                 depth=DEPTH, page_size=PAGE, whole_chars=WHOLE_CHARS, whole_lines=WHOLE_LINES, dense_text=strip_header, threads=2,
                 log_query_text=True):
        """records: list of {"id": str, "text": str, "meta": dict (optional, returned by get)}; give model_dir or a ready Encoder.
        log: a JSONL path or a callable taking one dict. log_query_text=False keeps the query text out of the log (personal data).
        dense_text(text) -> what the encoder sees (default: without leading '> ' metadata lines)."""
        if encoder is None and model_dir is None:
            raise ValueError("give model_dir (bitskitten.search.fetch_model() downloads the default one) or encoder")
        self.enc = encoder or Encoder(model_dir, threads=threads)
        self.w, self.k, self.depth, self.page_size, self.whole = w_dense, top_norm, depth, page_size, (whole_chars, whole_lines)
        self.dense_text, self.log, self.log_query_text = dense_text, log, log_query_text
        self.abstain_below = abstain_below
        if abstain_below is None:
            self.abstain_below = self.enc.meta.get("abstain_below")
            f = self.enc.meta.get("abstain_file")
            if self.abstain_below is not None and f and f != self.enc.file:
                warnings.warn(f"abstain_below was calibrated on {f}, loaded {self.enc.file}: \"don't know\" is off"); self.abstain_below = None
        self.lock = threading.RLock()
        self.ntoks = []
        self.ids, self.text, self.meta, self.title, self.ch = [], [], [], [], []
        self.own = np.zeros(0, np.int64); self.D = self.C = None
        self.bm, self.bmc = BM25([]), BM25([])
        self.add(records)

    def _parts(self, records, base):
        body = [self.dense_text(r["text"]) for r in records]
        title = [b.strip().splitlines()[0].strip()[:160] if b.strip() else "" for b in body]
        ch, own = [], []
        limit = self.enc.maxlen - 2 - (self.enc.ntok(self.enc.dp) if self.enc.dp else 0)  # window minus [CLS]/[SEP] and the prefix
        for i, b in enumerate(body):
            for c in chunk(b, self.enc.ntok, limit) or [b]:
                ch.append(c); own.append(base + i)
        return body, title, ch, np.array(own, dtype=np.int64)

    def add(self, records):
        """add records, searchable at once; a record whose id is already present replaces it; a record with empty text is skipped
        (its vector would match every query). Returns the ids added."""
        return self.insert(self.encode(records))

    def encode(self, records):
        """the slow part of add (the encoder), without touching the index: -> a dict for insert(). Records with empty text are
        dropped; within the batch the last record of an id wins. A store keeps this dict to reopen without re-encoding."""
        recs = list({r["id"]: r for r in records if (r.get("text") or "").strip()}.values())
        body, title, ch, own = self._parts(recs, 0)
        D, C = self.enc(body, self.enc.dp), self.enc(ch, self.enc.dp)  # outside the lock: searches go on meanwhile
        return {"records": recs, "title": title, "chunks": ch, "own": own, "D": D, "C": C,
                "ntoks": [self.enc.ntok(r["text"]) for r in recs]}

    def insert(self, e):
        """put encode()'s output into the index (fast, under the lock). Returns the ids added."""
        recs, title, ch, D, C, nt = e["records"], e["title"], e["chunks"], e["D"], e["C"], e["ntoks"]
        own = np.asarray(e["own"], dtype=np.int64)
        with self.lock:
            old = {r["id"] for r in recs} & set(self.ids)
            if old: self.remove(old)
            own = own + len(self.ids)
            self.D = D if self.D is None or not len(self.ids) else np.vstack([self.D, D])
            self.C = C if self.C is None or not len(self.ch) else np.vstack([self.C, C])
            self.ids += [r["id"] for r in recs]; self.text += [r["text"] for r in recs]
            self.meta += [dict(r.get("meta") or {}) for r in recs]; self.title += title; self.ch += ch; self.ntoks += nt
            self.own = np.concatenate([self.own, own])
            self.bm.add([tokens(r["text"]) for r in recs]); self.bmc.add([tokens(c) for c in ch]); self._reindex()
        return [r["id"] for r in recs]

    def remove(self, ids):
        """drop records by id (unknown ids ignored). Returns the ids removed."""
        with self.lock:
            ids = set(ids); drop = {i for i, x in enumerate(self.ids) if x in ids}
            if not drop: return []
            gone = [self.ids[i] for i in sorted(drop)]
            keep = [i for i in range(len(self.ids)) if i not in drop]
            new_of = {o: n for n, o in enumerate(keep)}
            kc = [j for j, o in enumerate(self.own) if int(o) not in drop]
            self.bm.remove(drop); self.bmc.remove(set(range(len(self.ch))) - set(kc))
            self.D = self.D[keep]; self.C = self.C[kc]
            self.ch = [self.ch[j] for j in kc]; self.own = np.array([new_of[int(self.own[j])] for j in kc], dtype=np.int64)
            for a in ("ids", "text", "meta", "title", "ntoks"): setattr(self, a, [getattr(self, a)[i] for i in keep])
            self._reindex()
            return gone

    def _reindex(self):
        """id positions; drops cached rankings (BM25 is kept incrementally, with the statistics of a fresh build)"""
        self.pos = {x: i for i, x in enumerate(self.ids)}; self.cache = OrderedDict()

    def get(self, id):
        """full record by id: {"id", "text", "meta", "chunks"} or None"""
        with self.lock:
            i = self.pos.get(id)
            if i is None: return None
            return {"id": id, "text": self.text[i], "meta": dict(self.meta[i]), "chunks": int((self.own == i).sum())}

    def __len__(self):
        return len(self.ids)

    def _rank(self, query, allow=None):
        q = self.enc([query], self.enc.qp, bs=1)[0]; bt = tokens(query)
        sd = self.D @ q; sb = self.bm.scores(bt) if bt else np.zeros(len(self.ids), np.float32)
        cd = self.C @ q
        if allow is None:
            S = fuse(sd, sb, self.w, self.k) if bt else sd  # no words for BM25 (only symbols): dense alone
            top = [int(x) for x in np.argsort(-S)[:self.depth]]
            cs = fuse(cd, self.bmc.scores(bt), self.w, self.k) if bt else cd
            d1, b1 = float(sd.max()), float(sb.max())
        else:  # only the allowed records take part: normalisation, top and "don't know" over them (BM25 idf stays corpus-wide)
            idx = np.array([i for i, x in enumerate(self.ids) if x in allow], dtype=np.int64)
            S = fuse(sd[idx], sb[idx], self.w, self.k) if bt else sd[idx]
            top = [int(idx[x]) for x in np.argsort(-S)[:self.depth]]
            jc = np.where(np.isin(self.own, idx))[0]
            cs = np.zeros_like(cd)
            cs[jc] = fuse(cd[jc], self.bmc.scores(bt)[jc], self.w, self.k) if bt else cd[jc]
            d1, b1 = float(sd[idx].max()), float(sb[idx].max())

        def pick(r):  # best chunk of record r; all its chunks outside the chunk top-100 (fused 0) -> by raw cosine
            j = np.where(self.own == r)[0]; v = cs[j]
            return int(j[np.argmax(v)]) if v.max() > 0 else int(j[np.argmax(cd[j])])
        best = {r: pick(r) for r in top}
        raw = {r: (float(sd[r]), float(sb[r])) for r in top}
        return top, best, raw, d1, b1

    def search(self, query, page=1, query_id=None, session=None, allow=None):
        """allow: ids that may be found (a filter before ranking); None = all"""
        with self.lock:
            return self._search(query, page, query_id, session, None if allow is None else frozenset(allow))

    def _search(self, query, page, query_id, session, allow=None):
        t0 = time.time(); query = (query or "").strip()
        pages = -(-self.depth // self.page_size)
        if isinstance(page, bool) or not isinstance(page, (int, np.integer)) or not 1 <= page <= pages:
            raise ValueError(f"page must be an int 1..{pages}, got {page!r}")
        if not query or not self.ids or (allow is not None and not any(x in allow for x in self.ids)):
            out = {"query_id": None, "results": [], "page": page, "has_more": False, "abstain": True, "dense_top1": None, "bm25_top1": None}
            self._log(query, out, t0, session); return out
        qid = query_id or hashlib.sha1(query.encode()).hexdigest()[:12]
        hit = self.cache.get(qid)
        if hit is None or hit[0] != query or hit[1] != allow:  # another query or filter under this id: rank anew
            hit = self.cache[qid] = (query, allow, self._rank(query, allow))
            while len(self.cache) > CACHE: self.cache.popitem(last=False)
        self.cache.move_to_end(qid)
        top, best, raw, d1, b1 = hit[2]
        res = []
        P = self.page_size
        for pos, r in enumerate(top[(page - 1) * P: page * P], start=(page - 1) * P + 1):
            t = self.text[r]; n = int((self.own == r).sum())
            if n == 1 or (len(t) <= self.whole[0] and sum(1 for x in t.splitlines() if x.strip()) <= self.whole[1]):
                shown = t
            else:
                c = self.ch[best[r]]; shown = c if c.startswith(self.title[r]) else f"{self.title[r]}\n{c}"
            res.append({"pos": pos, "id": self.ids[r], "text": shown, "partial": shown != t, "chunks_in_record": n, "whole_tokens": self.ntoks[r],
                        "dense": round(raw[r][0], 4), "bm25": round(raw[r][1], 3)})
        out = {"query_id": qid, "results": res, "page": page, "has_more": page * P < len(top),
               "abstain": self.abstain_below is not None and d1 < self.abstain_below, "dense_top1": round(d1, 4), "bm25_top1": round(b1, 3)}
        self._log(query, out, t0, session); return out

    def _log(self, query, out, t0, session):
        if not self.log: return
        rec = {"type": "search", "session": session,
               "query": query if self.log_query_text else None, "query_id": out["query_id"], "page": out["page"],
               "results": [[r["pos"], r["id"]] for r in out["results"]], "tokens_returned": sum(self.enc.ntok(r["text"]) for r in out["results"]),
               "ms": round(1000 * (time.time() - t0), 1),
               "abstain": out["abstain"], "dense_top1": out["dense_top1"], "bm25_top1": out["bm25_top1"],
               "used_ids": None, "task_ok": None}  # filled later by the client / reviewer: which ids the agent used, did the task succeed
        self.log_event(rec)

    def log_event(self, rec):
        """append one record (dict with "type") to the usage log; adds a UTC "ts". Never raises: a failing log is a warning."""
        emit(self.log, rec)
