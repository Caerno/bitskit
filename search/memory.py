"""A knowledge store on SQLite over the ranking of `Index`: records with kind, scope, status, keys, source and times; exact keys
first, then the hybrid search; filters before ranking; vectors kept with the model, so reopening does not re-encode.
The record model and its life cycle: README, section "Memory store".

    mem = Memory("memory.db", model_dir=fetch_model())
    mem.add([{"text": "Deploys run on Tuesday and Friday", "kind": "procedure", "scope": "ops", "keys": ["DEPLOY"]}])
    mem.search("when do we deploy", where={"scope": "ops"})
    mem.add([{"text": "Deploys run on Wednesday", "supersedes": old_id}])    # the old one leaves the search, get() still has it
    mem.forget([id])                                                         # gone from records, vectors, keys and the store's log

Same search interface as Index: `MemoryTools(mem)` works as is. One process writes a file: a second `Memory` on the same
file does not see the first one's writes in its ranking."""
import hashlib, json, os, re, sqlite3, threading, time, unicodedata, uuid, warnings
from collections import OrderedDict
import numpy as np
from .bm25 import WORD, tokens
from .encoder import Encoder
from .index import Index, CACHE
from .._sink import LOG_VERSION, emit

SCHEMA = 1
CHUNKER = 1  # bump when chunk() changes what it cuts: stored vectors of chunks then need rebuild=True
STATUSES = ("active", "check", "superseded", "archived")
SEARCHED = ("active", "check")
COLUMNS = ("kind", "scope", "status", "source", "author", "supersedes", "superseded_by", "happened_at")
TABLES = {"meta", "records", "keys", "vectors", "log", "log_ids", "sqlite_sequence"}
DDL = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS records(id TEXT PRIMARY KEY, seq INTEGER NOT NULL, text TEXT NOT NULL, kind TEXT, scope TEXT,
    status TEXT NOT NULL, supersedes TEXT, superseded_by TEXT, source TEXT, author TEXT, happened_at TEXT, recorded_at TEXT,
    hash TEXT, meta TEXT);
CREATE INDEX IF NOT EXISTS records_hash ON records(hash);
CREATE TABLE IF NOT EXISTS keys(key TEXT NOT NULL, record_id TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS keys_key ON keys(key);
CREATE INDEX IF NOT EXISTS keys_record ON keys(record_id);
CREATE TABLE IF NOT EXISTS vectors(record_id TEXT PRIMARY KEY, dim INTEGER, d BLOB, c BLOB, chunks TEXT, title TEXT, ntok INTEGER);
CREATE TABLE IF NOT EXISTS log(n INTEGER PRIMARY KEY AUTOINCREMENT, line TEXT);
CREATE TABLE IF NOT EXISTS log_ids(n INTEGER NOT NULL, record_id TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS log_ids_record ON log_ids(record_id);
"""


def norm_key(k):
    """keys and queries alike: Unicode NFC, spaces collapsed, case folded"""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(k))).strip().casefold()


def text_hash(text):
    return hashlib.sha256(re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip().casefold().encode("utf-8")).hexdigest()


def _word(c):
    return c.isalnum() or c == "_"


def _file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""): h.update(block)
    return h.hexdigest()


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _fname(f):
    return f"{getattr(f, '__module__', '')}.{getattr(f, '__qualname__', repr(f))}"


_SAME = str.maketrans({"ё": "е", "«": '"', "»": '"', "“": '"', "”": '"', "„": '"', "’": "'", "—": "-", "–": "-"})


def _plain(text):
    """what two copies of one text share: case, spaces, ё, the style of quotes and dashes and the final full stop aside"""
    return " ".join(unicodedata.normalize("NFC", text).lower().translate(_SAME).split()).rstrip(" .…")


class Memory:
    def __init__(self, path, model_dir=None, encoder=None, model_id=None, log=None, keep_log=True, rebuild=False, **index_kw):
        """path: the SQLite file (created if missing). model_dir or encoder (+ model_id: what the vectors are tied to; with
        model_dir it is the sha256 of the ONNX file). log: a JSONL path or a callable, as in Index; keep_log: also keep the
        log lines inside the store (forget() deletes the lines that showed a forgotten record). rebuild=True re-encodes all
        records when the file was built with another model, dimension, dense_text or chunker. index_kw: ranking parameters
        of Index."""
        if encoder is None and model_dir is None:
            raise ValueError("give model_dir (bitskitten.search.fetch_model() downloads the default one) or encoder")
        enc = encoder or Encoder(model_dir, threads=index_kw.pop("threads", 2))
        self.model_id = model_id or (f"sha256:{_file_sha(os.path.join(model_dir, enc.file))}" if model_dir else getattr(enc, "model_id", None))
        if not self.model_id: raise ValueError("a ready encoder needs model_id= (what its vectors are tied to)")
        self.ix = Index([], encoder=enc, **index_kw)
        self.log, self.keep_log, self.log_query_text = log, keep_log, self.ix.log_query_text
        self.lock = threading.RLock()    # every use of the connection and the in-memory index
        self.wlock = threading.Lock()    # one writer at a time; searches go on while a writer encodes
        self.cache = OrderedDict()
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        try:
            self._open(path, rebuild)
        except BaseException:
            self.db.close(); raise

    # storage ------------------------------------------------------------------------------------------------------------------
    def _open(self, path, rebuild):
        tables = {n for (n,) in self.db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if tables and not ({"meta", "records"} <= tables and tables <= TABLES):
            raise ValueError(f"{path} is not a bitskitten Memory file (tables: {', '.join(sorted(tables))})")
        m = dict(self.db.execute("SELECT key, value FROM meta")) if tables else {}
        if m.get("schema") not in (None, str(SCHEMA)):
            raise ValueError(f"{path}: store schema v{m['schema']}, this bitskitten reads v{SCHEMA}")
        self.db.execute("PRAGMA secure_delete = ON")  # deleted content is overwritten in the file, not left in free pages
        self.db.executescript(DDL)
        self.profile = {"model": self.model_id, "dim": str(self.ix.enc([" "], "")[0].shape[0]),
                        "dense_text": _fname(self.ix.dense_text), "chunker": f"{CHUNKER}:{self.ix.enc.maxlen}"}
        n = self.db.execute("SELECT count(*) FROM records").fetchone()[0]
        diff = [f"{k} {m[k]} -> {v}" for k, v in self.profile.items() if m.get(k) not in (None, v)]
        if diff and n:
            if not rebuild:
                raise ValueError(f"{path} was built with another {'; '.join(diff)}: open it with the same settings, "
                                 f"or pass rebuild=True to re-encode its {n} records")
            self._reencode()
        else:
            with self._tx(): self._write_meta()
        self._load()

    def _write_meta(self):
        for k, v in [("schema", str(SCHEMA))] + list(self.profile.items()):
            self.db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (k, v))

    def _tx(self):
        db = self.db

        class Tx:
            def __enter__(s): db.execute("BEGIN IMMEDIATE")

            def __exit__(s, et, ev, tb):
                if et is None:
                    try:
                        db.execute("COMMIT"); return False
                    except BaseException:
                        if db.in_transaction: db.execute("ROLLBACK")
                        raise
                if db.in_transaction: db.execute("ROLLBACK")
                return False
        return Tx()

    def _rows(self, sql, args=()):
        with self.lock:
            cur = self.db.execute(sql, args); names = [d[0] for d in cur.description]
            return [dict(zip(names, r)) for r in cur.fetchall()]

    def _load(self):
        rows = self._rows("SELECT r.id, r.text, r.meta, v.dim, v.d, v.c, v.chunks, v.title, v.ntok FROM records r "
                          "JOIN vectors v ON v.record_id = r.id ORDER BY r.seq")
        if not rows: return
        dim = rows[0]["dim"]; chunks, own, C = [], [], []
        for i, r in enumerate(rows):
            ch = json.loads(r["chunks"]); chunks += ch; own += [i] * len(ch)
            C.append(np.frombuffer(r["c"], dtype=np.float32).reshape(len(ch), dim))
        self.ix.insert({"records": [{"id": r["id"], "text": r["text"], "meta": json.loads(r["meta"] or "{}")} for r in rows],
                        "title": [r["title"] for r in rows], "chunks": chunks, "own": np.array(own, dtype=np.int64),
                        "D": np.stack([np.frombuffer(r["d"], dtype=np.float32) for r in rows]), "C": np.vstack(C),
                        "ntoks": [r["ntok"] for r in rows]})

    def _vectors(self, e):
        """split Index.encode() output per record -> {id: (dim, d, c, chunks, title, ntok)}"""
        out = {}
        for i, r in enumerate(e["records"]):
            j = np.where(np.asarray(e["own"]) == i)[0]
            out[r["id"]] = (int(e["D"].shape[1]), np.ascontiguousarray(e["D"][i], dtype=np.float32).tobytes(),
                            np.ascontiguousarray(e["C"][j], dtype=np.float32).tobytes(),
                            json.dumps([e["chunks"][k] for k in j], ensure_ascii=False), e["title"][i], int(e["ntoks"][i]))
        return out

    def _reencode(self):
        """new vectors and the new profile in one transaction: a crash leaves the old pair, never a mix"""
        rows = self._rows("SELECT id, text, meta FROM records ORDER BY seq")
        e = self.ix.encode([{"id": r["id"], "text": r["text"], "meta": json.loads(r["meta"] or "{}")} for r in rows])
        with self.lock, self._tx():
            self.db.execute("DELETE FROM vectors")
            for rid, v in self._vectors(e).items():
                self.db.execute("INSERT INTO vectors VALUES (?, ?, ?, ?, ?, ?, ?)", (rid,) + v)
            self._write_meta()

    # writing ------------------------------------------------------------------------------------------------------------------
    def _check(self, r, rid):
        text = str(r.get("text") or "").strip()
        if not text: raise ValueError(f"record {rid!r}: empty text")
        status = r.get("status") or "active"
        if status not in STATUSES: raise ValueError(f"record {rid!r}: status {status!r}, one of {', '.join(STATUSES)}")
        kind = r.get("kind") or "note"
        if status == "check" and kind != "state": raise ValueError(f"record {rid!r}: status 'check' is for kind 'state'")
        meta = dict(r.get("meta") or {})
        json.dumps(meta)  # not JSON -> TypeError here, not half-written
        for f in ("scope", "source", "author", "happened_at"):
            if r.get(f) is not None and not isinstance(r[f], (str, int, float)):
                raise ValueError(f"record {rid!r}: {f} must be a string")
        sup = None if r.get("supersedes") in (None, "") else str(r["supersedes"])
        if sup == rid: raise ValueError(f"record {rid!r} supersedes itself")
        keys = r.get("keys") or []
        if isinstance(keys, str): keys = [keys]
        return {"id": rid, "text": text, "kind": kind, "scope": r.get("scope"), "status": status, "status_given": r.get("status") is not None,
                "supersedes": sup, "source": r.get("source"), "author": r.get("author"), "happened_at": r.get("happened_at"),
                "hash": text_hash(text), "meta": meta, "keys": sorted({norm_key(k) for k in keys if norm_key(k)}), "superseded_by": None}

    def _plan(self, records):
        """-> (ids to return in input order, rows to write, {existing id: keys to add}). Rules: within the batch the last
        record of an id wins; the same id replaces the stored record and keeps its status unless the record sets one;
        a new id without supersedes whose text (case and spaces aside) equals an active record in its scope adds nothing:
        that record's id is returned and it gets the new keys. Records superseded in this batch do not count as active."""
        rows_in = []
        for r in records:
            rid = r.get("id")
            rows_in.append(self._check(r, uuid.uuid4().hex if rid is None or rid == "" else str(rid)))
        last = {r["id"]: i for i, r in enumerate(rows_in)}
        batch = [rows_in[i] for i in sorted(last.values())]
        ids = {r["id"] for r in batch}
        q = lambda xs: ",".join("?" * len(xs))
        stored = {r["id"]: r for r in self._rows(f"SELECT id, status, superseded_by FROM records WHERE id IN ({q(ids)})", list(ids))}
        sups = {r["supersedes"] for r in batch if r["supersedes"]}
        missing = sups - ids - {r["id"] for r in self._rows(f"SELECT id FROM records WHERE id IN ({q(sups)})", list(sups))} if sups else set()
        if missing: raise ValueError(f"supersedes {', '.join(sorted(missing))}: not in the store")
        for r in batch:
            old = stored.get(r["id"])
            if old and not r["status_given"]: r["status"], r["superseded_by"] = old["status"], old["superseded_by"]
            elif old and r["status"] == "superseded": r["superseded_by"] = old["superseded_by"]
        resolved, new, merge, active = {}, [], {}, {}
        for r in batch:
            key = (r["hash"], r["scope"])
            if r["id"] not in stored and not r["supersedes"]:
                dup = active.get(key)
                if dup is None:
                    cand = [x["id"] for x in self._rows("SELECT id FROM records WHERE hash = ? AND scope IS ? AND status = 'active'", key)
                            if x["id"] not in ids and x["id"] not in sups]
                    dup = cand[0] if cand else None
                if dup is not None:
                    resolved[r["id"]] = dup
                    target = next((x for x in new if x["id"] == dup), None)
                    if target is not None: target["keys"] = sorted(set(target["keys"]) | set(r["keys"]))
                    elif r["keys"]: merge.setdefault(dup, set()).update(r["keys"])
                    continue
            new.append(r)
            if r["status"] == "active" and r["id"] not in sups: active.setdefault(key, r["id"])
        return [resolved.get(r["id"], r["id"]) for r in rows_in], new, merge

    def add(self, records):
        """add or replace records ({text, id?, kind?, scope?, status?, supersedes?, keys?, source?, author?, happened_at?, meta?}).
        Accepted = committed and searchable at once; any error raises and writes nothing. Returns the ids, in input order
        (for an exact duplicate: the id of the record it duplicates). Rules: _plan()."""
        records = list(records)
        with self.wlock:
            with self.lock:
                out, new, merge = self._plan(records)
            if not new and not merge: return out
            e = self.ix.encode([{"id": r["id"], "text": r["text"], "meta": r["meta"]} for r in new])  # slow; searches go on
            vec = self._vectors(e)
            with self.lock:
                with self._tx():
                    seq = self.db.execute("SELECT coalesce(max(seq), 0) FROM records").fetchone()[0]
                    for r in new:
                        seq += 1
                        self.db.execute("DELETE FROM keys WHERE record_id = ?", (r["id"],))
                        self.db.execute("INSERT OR REPLACE INTO records VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                        (r["id"], seq, r["text"], r["kind"], r["scope"], r["status"], r["supersedes"], r["superseded_by"],
                                         r["source"], r["author"], r["happened_at"], _now(), r["hash"], json.dumps(r["meta"], ensure_ascii=False)))
                        self.db.executemany("INSERT INTO keys VALUES (?, ?)", [(k, r["id"]) for k in r["keys"]])
                        self.db.execute("INSERT OR REPLACE INTO vectors VALUES (?, ?, ?, ?, ?, ?, ?)", (r["id"],) + vec[r["id"]])
                    for rid, ks in merge.items():
                        have = {k for (k,) in self.db.execute("SELECT key FROM keys WHERE record_id = ?", (rid,))}
                        self.db.executemany("INSERT INTO keys VALUES (?, ?)", [(k, rid) for k in sorted(ks - have)])
                    for r in new:  # after all rows exist, whatever their order in the batch
                        if r["supersedes"]:
                            self.db.execute("UPDATE records SET status = 'superseded', superseded_by = ? WHERE id = ?", (r["id"], r["supersedes"]))
                if new: self.ix.insert(e)
                self.cache.clear()
        return out

    def set_status(self, id, status):
        """active / check (kind 'state' only) / superseded / archived"""
        if status not in STATUSES: raise ValueError(f"status {status!r}, one of {', '.join(STATUSES)}")
        with self.wlock, self.lock:
            r = self.get(id)
            if r is None: raise KeyError(id)
            if status == "check" and r["kind"] != "state": raise ValueError("status 'check' is for kind 'state'")
            with self._tx(): self.db.execute("UPDATE records SET status = ? WHERE id = ?", (status, str(id)))
            self.cache.clear()

    def forget(self, ids=None, where=None):
        """delete for good: the records, their vectors, chunks and keys, links of other records to them, and the store's own
        log lines that showed them; the file overwrites what it deleted (secure_delete). Not reached: a JSONL log at a path
        or a log callable you gave, backups and copies of the file. ids: one id or a list; where: as in search, any status.
        Returns the ids deleted."""
        if isinstance(ids, (str, bytes, int)): ids = [ids]
        with self.wlock, self.lock:
            want = {i.decode() if isinstance(i, bytes) else str(i) for i in (ids or [])}
            if where: want |= set(self._filter(where, None))
            q = lambda xs: ",".join("?" * len(xs))
            ids = sorted(r["id"] for r in self._rows(f"SELECT id FROM records WHERE id IN ({q(want)})", list(want))) if want else []
            if not ids: return []
            with self._tx():
                for t, col in (("records", "id"), ("vectors", "record_id"), ("keys", "record_id")):
                    self.db.execute(f"DELETE FROM {t} WHERE {col} IN ({q(ids)})", ids)
                self.db.execute(f"UPDATE records SET supersedes = NULL WHERE supersedes IN ({q(ids)})", ids)
                self.db.execute(f"UPDATE records SET superseded_by = NULL WHERE superseded_by IN ({q(ids)})", ids)
                self.db.execute(f"DELETE FROM log WHERE n IN (SELECT n FROM log_ids WHERE record_id IN ({q(ids)}))", ids)
                self.db.execute("DELETE FROM log_ids WHERE n NOT IN (SELECT n FROM log)")
            self.ix.remove(ids); self.cache.clear()
            return ids

    remove = forget

    # reading ------------------------------------------------------------------------------------------------------------------
    def get(self, id):
        """the full record with its model fields, or None (superseded and archived ones too)"""
        with self.lock:
            rows = self._rows("SELECT * FROM records WHERE id = ?", (str(id),))
            if not rows: return None
            r = rows[0]; r.pop("seq"); r["meta"] = json.loads(r["meta"] or "{}")
            r["keys"] = [k for (k,) in self.db.execute("SELECT key FROM keys WHERE record_id = ? ORDER BY key", (r["id"],))]
            return r

    def __len__(self):
        with self.lock:
            return self.db.execute("SELECT count(*) FROM records").fetchone()[0]

    def records(self, where=None, status=SEARCHED, limit=None):
        """records without a query, newest first (by happened_at, else recorded_at): "the last N of this scope".
        where= and status as in search. -> full records, as get()"""
        with self.lock:
            allowed = set(self._filter(where, status))
            rows = self._rows("SELECT id FROM records ORDER BY coalesce(happened_at, recorded_at) DESC, seq DESC")
            return [self.get(i) for i in [r["id"] for r in rows if r["id"] in allowed][:limit]]

    def count(self, by=None, where=None, status=SEARCHED):
        """how many records pass where= and status; by="scope" (a field or a meta key) -> {value: n},
        by=("scope", "kind") -> {(scope, kind): n}"""
        with self.lock:
            allowed = set(self._filter(where, status))
            if by is None: return len(allowed)
            names, out = (by,) if isinstance(by, str) else tuple(by), {}
            for r in self._rows(f"SELECT id, meta, recorded_at, {', '.join(COLUMNS)} FROM records"):
                if r["id"] not in allowed: continue
                meta = json.loads(r["meta"] or "{}")
                v = (r[k] if k in r else meta.get(k) for k in names)
                v = tuple(json.dumps(x, ensure_ascii=False, sort_keys=True) if isinstance(x, (list, dict)) else x for x in v)
                v = v[0] if isinstance(by, str) else v
                out[v] = out.get(v, 0) + 1
            return out

    def similar(self, text, where=None, status=SEARCHED, top=5):
        """records closest to `text`, for "is this already known?": [{"id", "copy", "overlap", "similarity", "text"}], copies
        first, then by similarity. copy: the whole record is this text (case, spaces, ё, the style of quotes and dashes and the
        final full stop aside). overlap: the words in common, as a share of the longer side. similarity: the cosine every chunk
        of `text` reaches in the record. Only copy says that nothing differs: the other two stay high when one number or one
        decisive word changes."""
        words = set(WORD.findall((text or "").lower()))
        if not words: return []
        e = self.ix.encode([{"id": "", "text": text}])  # outside the lock, like add
        with self.lock:
            ix = self.ix
            allowed = set(self._filter(where, status))
            idx = np.array([i for i, x in enumerate(ix.ids) if x in allowed], dtype=np.int64)
            if not len(idx): return []
            starts = np.searchsorted(ix.own, np.arange(len(ix.ids)))  # chunks of a record are contiguous, in record order
            sim = np.maximum.reduceat(ix.C @ e["C"].T, starts, axis=0).min(axis=1)
            by_words = ix.bm.scores(list(dict.fromkeys(tokens(text))))
            near = {int(i) for score in (sim, by_words) for i in idx[np.argsort(-score[idx])[:50]]}
            out, plain = [], _plain(text)
            for i in near:
                have = set(WORD.findall(ix.text[i].lower()))
                out.append({"id": ix.ids[i], "copy": _plain(ix.text[i]) == plain, "similarity": round(float(sim[i]), 4),
                            "overlap": round(len(words & have) / max(len(words), len(have), 1), 4), "text": ix.text[i]})
            return sorted(out, key=lambda r: (not r["copy"], -r["similarity"], -r["overlap"], r["id"]))[:top]

    def _filter(self, where, status):
        """ids allowed by where= (record fields and top-level meta keys, equality; a meta key the record lacks never
        matches, not even None) and status"""
        where = dict(where or {}); sql, args = [], []
        if status is not None:
            st = (status,) if isinstance(status, str) else tuple(status)
            sql.append(f"status IN ({','.join('?' * len(st))})"); args += st
        for k in [k for k in where if k in COLUMNS or k == "id"]:
            v = where.pop(k); sql.append(f"{k} IS ?"); args.append(str(v) if k == "id" and v is not None else v)
        rows = self._rows("SELECT id, meta FROM records" + (" WHERE " + " AND ".join(sql) if sql else ""), args)
        if where:
            def ok(meta):
                meta = json.loads(meta or "{}")
                return all(k in meta and meta[k] == v for k, v in where.items())
            rows = [r for r in rows if ok(r["meta"])]
        return [r["id"] for r in rows]

    def _key_hits(self, query, allowed):
        """keys found in the query on word boundaries (letters, digits and _ are word characters), newest record first"""
        qn = norm_key(query)
        hits = {}
        for x in self._rows("SELECT key, record_id FROM keys WHERE instr(?, key) > 0", (qn,)):
            key, rid = x["key"], x["record_id"]
            if rid not in allowed or rid in hits: continue
            start = qn.find(key)
            while start >= 0:
                a, b = start, start + len(key)
                if (a == 0 or not _word(qn[a - 1])) and (b == len(qn) or not _word(qn[b])):
                    hits[rid] = key; break
                start = qn.find(key, start + 1)
        if not hits: return []
        seq = {r["id"]: r["seq"] for r in self._rows(f"SELECT id, seq FROM records WHERE id IN ({','.join('?' * len(hits))})", list(hits))}
        return sorted(hits.items(), key=lambda kv: -seq[kv[0]])

    def _shown(self, rid):
        ix = self.ix; r = ix.pos[rid]; t = ix.text[r]; n = int((ix.own == r).sum())
        if n == 1 or (len(t) <= ix.whole[0] and sum(1 for x in t.splitlines() if x.strip()) <= ix.whole[1]):
            shown = t
        else:
            c = ix.ch[int(np.where(ix.own == r)[0][0])]; shown = c if c.startswith(ix.title[r]) else f"{ix.title[r]}\n{c}"
        return {"id": rid, "text": shown, "partial": shown != t, "chunks_in_record": n, "whole_tokens": ix.ntoks[r], "dense": None, "bm25": None}

    def search(self, query, page=1, query_id=None, session=None, where=None, status=SEARCHED):
        """exact keys first (newest first), then the hybrid ranking of Index over the records that pass where= and status;
        one ranking of `depth` per (query, filter), paged. Results carry kind, status, recorded_at, superseded_by
        (and "key" for a key match). A key match means not "don't know"."""
        t0 = time.time(); query = (query or "").strip()
        pages = -(-self.ix.depth // self.ix.page_size)
        if isinstance(page, bool) or not isinstance(page, (int, np.integer)) or not 1 <= page <= pages:
            raise ValueError(f"page must be an int 1..{pages}, got {page!r}")
        with self.lock:
            fkey = json.dumps([sorted((where or {}).items(), key=str), status], sort_keys=True, default=str)
            qid = query_id or hashlib.sha1((query + "\0" + fkey).encode()).hexdigest()[:12]
            hit = self.cache.get(qid)
            if hit is None or hit[0] != (query, fkey):
                hit = self.cache[qid] = ((query, fkey), self._merged(query, where, status))
                while len(self.cache) > CACHE: self.cache.popitem(last=False)
            self.cache.move_to_end(qid)
            merged, abstain, d1, b1 = hit[1]
            P = self.ix.page_size
            res = [dict(r, pos=pos) for pos, r in enumerate(merged[(page - 1) * P: page * P], start=(page - 1) * P + 1)]
            out = {"query_id": qid, "results": res, "page": page, "has_more": page * P < len(merged), "abstain": abstain,
                   "dense_top1": d1, "bm25_top1": b1}
            self.log_event({"type": "search", "engine": "memory", "session": session,
                            "query": query if self.log_query_text else None, "query_id": qid, "page": page,
                            "results": [[r["pos"], r["id"]] for r in res], "tokens_returned": sum(self.ix.enc.ntok(r["text"]) for r in res),
                            "ms": round(1000 * (time.time() - t0), 1), "abstain": abstain, "dense_top1": d1, "bm25_top1": b1,
                            "used_ids": None, "task_ok": None})
            return out

    def _merged(self, query, where, status):
        allowed = set(self._filter(where, status)) & set(self.ix.pos)  # a record another process wrote is not in this index
        if not query or not allowed: return [], True, None, None
        keys = self._key_hits(query, allowed)
        ranked, first = [], None
        for p in range(1, -(-self.ix.depth // self.ix.page_size) + 1):
            r = self.ix.search(query, page=p, allow=allowed)  # page 2 reuses the ranking of page 1 (Index cache)
            first = first or r; ranked += r["results"]
            if not r["has_more"]: break
        by_id = {r["id"]: r for r in ranked}
        merged = [dict(by_id.get(rid) or self._shown(rid), key=k) for rid, k in keys]
        merged += [r for r in ranked if r["id"] not in dict(keys)]
        merged = merged[:self.ix.depth]
        info = {r["id"]: r for r in self._rows(f"SELECT id, kind, status, recorded_at, superseded_by FROM records WHERE id IN "
                                               f"({','.join('?' * len(merged))})", [r["id"] for r in merged])} if merged else {}
        for r in merged:
            r.pop("pos", None); i = info[r["id"]]
            r.update(kind=i["kind"], status=i["status"], recorded_at=i["recorded_at"], superseded_by=i["superseded_by"])
        return merged, (False if keys else first["abstain"]), first["dense_top1"], first["bm25_top1"]

    # log ----------------------------------------------------------------------------------------------------------------------
    def log_event(self, rec):
        """a usage-log line: to `log` (path or callable) and, with keep_log, into the store with the record ids it shows.
        Never raises: a line that cannot be written is a warning."""
        emit(self.log, rec)
        if not self.keep_log: return
        ids = {str(x[1]) for x in rec.get("results") or [] if isinstance(x, (list, tuple)) and len(x) > 1}
        ids |= {str(x) for x in rec.get("cited") or []}
        try:
            with self.lock, self._tx():
                line = json.dumps({"ts": _now(), "v": LOG_VERSION, **rec}, ensure_ascii=False, default=str)
                n = self.db.execute("INSERT INTO log(line) VALUES (?)", (line,)).lastrowid
                self.db.executemany("INSERT INTO log_ids VALUES (?, ?)", [(n, i) for i in ids])
        except Exception as e:
            warnings.warn(f"bitskitten Memory: log line not stored: {e}")

    def log_lines(self):
        with self.lock:
            return [json.loads(x) for (x,) in self.db.execute("SELECT line FROM log ORDER BY n")]

    def close(self):
        with self.lock:
            self.db.close()

    def __enter__(self): return self

    def __exit__(self, *a): self.close()
