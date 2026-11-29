"""A knowledge store on SQLite over the ranking of `Index`: records with kind, scope, status, keys, source and times; exact keys
first, then the hybrid search; filters before ranking; vectors kept with the model, so reopening does not re-encode.
The record model and its life cycle: README, section "Memory store".

    mem = Memory("memory.db", model_dir=fetch_model())
    mem.add([{"text": "Deploys run on Tuesday and Friday", "kind": "procedure", "scope": "ops", "keys": ["DEPLOY"]}])
    mem.search("when do we deploy", where={"scope": "ops"})
    mem.add([{"text": "Deploys run on Wednesday", "supersedes": old_id}])    # the old one leaves the search, get() still has it
    mem.forget([id])                                                         # gone from records, vectors, keys and the store's log

Same search interface as Index: `MemoryTools(mem)` works as is."""
import hashlib, json, os, re, sqlite3, threading, time, uuid
from collections import OrderedDict
import numpy as np
from .encoder import Encoder
from .index import Index, CACHE
from .._sink import emit

SCHEMA = 1
STATUSES = ("active", "check", "superseded", "archived")
SEARCHED = ("active", "check")
COLUMNS = ("kind", "scope", "status", "source", "author", "supersedes", "superseded_by", "happened_at")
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
    return re.sub(r"\s+", " ", str(k)).strip().casefold()


def text_hash(text):
    return hashlib.sha256(re.sub(r"\s+", " ", text).strip().casefold().encode("utf-8")).hexdigest()


def _file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""): h.update(block)
    return h.hexdigest()


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Memory:
    def __init__(self, path, model_dir=None, encoder=None, model_id=None, log=None, keep_log=True, rebuild=False, **index_kw):
        """path: the SQLite file (created if missing). model_dir or encoder (+ model_id: what the vectors are tied to; with
        model_dir it is the sha256 of the ONNX file). log: a JSONL path or a callable, as in Index; keep_log: also keep the
        log lines inside the store (forget() deletes the lines that showed a forgotten record). rebuild=True re-encodes all
        records when the store was built with another model. index_kw: ranking parameters of Index."""
        if encoder is None and model_dir is None:
            raise ValueError("give model_dir (bitskitten.search.fetch_model() downloads the default one) or encoder")
        enc = encoder or Encoder(model_dir, threads=index_kw.pop("threads", 2))
        self.model_id = model_id or (f"sha256:{_file_sha(os.path.join(model_dir, enc.file))}" if model_dir else getattr(enc, "model_id", None))
        if not self.model_id: raise ValueError("a ready encoder needs model_id= (what its vectors are tied to)")
        self.ix = Index([], encoder=enc, **index_kw)
        self.log, self.keep_log, self.log_query_text = log, keep_log, self.ix.log_query_text
        self.lock = threading.RLock(); self.cache = OrderedDict()
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA secure_delete = ON")  # deleted content is overwritten in the file, not left in free pages
        self.db.executescript(DDL)
        m = dict(self.db.execute("SELECT key, value FROM meta"))
        if m and int(m.get("schema", 0)) != SCHEMA:
            raise ValueError(f"{path}: store schema v{m.get('schema')}, this bitskitten reads v{SCHEMA}")
        n = self.db.execute("SELECT count(*) FROM records").fetchone()[0]
        if m.get("model") not in (None, self.model_id) and n:
            if not rebuild:
                raise ValueError(f"{path} was built with model {m['model']}, this one is {self.model_id}: open it with that model, "
                                 f"or pass rebuild=True to re-encode its {n} records")
            self._reencode()
        self._set_meta()
        self._load()

    # storage ------------------------------------------------------------------------------------------------------------------
    def _set_meta(self):
        with self._tx():
            for k, v in (("schema", SCHEMA), ("model", self.model_id), ("dim", self.ix.enc([" "], "")[0].shape[0])):
                self.db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (k, str(v)))

    def _tx(self):
        db = self.db

        class Tx:
            def __enter__(s): db.execute("BEGIN IMMEDIATE")
            def __exit__(s, et, ev, tb): db.execute("COMMIT" if et is None else "ROLLBACK")
        return Tx()

    def _rows(self, sql, args=()):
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
        rows = self._rows("SELECT id, text, meta FROM records ORDER BY seq")
        e = self.ix.encode([{"id": r["id"], "text": r["text"], "meta": json.loads(r["meta"] or "{}")} for r in rows])
        with self._tx():
            self.db.execute("DELETE FROM vectors")
            for rid, v in self._vectors(e).items():
                self.db.execute("INSERT INTO vectors VALUES (?, ?, ?, ?, ?, ?, ?)", (rid,) + v)

    # writing ------------------------------------------------------------------------------------------------------------------
    def _check(self, r, batch_ids):
        text = str(r.get("text") or "").strip()
        if not text: raise ValueError(f"record {r.get('id')!r}: empty text")
        status = r.get("status") or "active"
        if status not in STATUSES: raise ValueError(f"record {r.get('id')!r}: status {status!r}, one of {', '.join(STATUSES)}")
        kind = r.get("kind") or "note"
        if status == "check" and kind != "state": raise ValueError(f"record {r.get('id')!r}: status 'check' is for kind 'state'")
        meta = dict(r.get("meta") or {})
        json.dumps(meta)  # not JSON -> TypeError here, not half-written
        sup = r.get("supersedes")
        if sup is not None and sup not in batch_ids and self.db.execute("SELECT 1 FROM records WHERE id = ?", (sup,)).fetchone() is None:
            raise ValueError(f"record {r.get('id')!r} supersedes {sup!r}, which is not in the store")
        keys = r.get("keys") or []
        if isinstance(keys, str): keys = [keys]
        return {"id": str(r.get("id") or uuid.uuid4().hex), "text": text, "kind": kind, "scope": r.get("scope"), "status": status,
                "supersedes": sup, "source": r.get("source"), "author": r.get("author"), "happened_at": r.get("happened_at"),
                "hash": text_hash(text), "meta": meta, "keys": sorted({norm_key(k) for k in keys if norm_key(k)})}

    def add(self, records):
        """add or replace records ({text, id?, kind?, scope?, status?, supersedes?, keys?, source?, author?, happened_at?, meta?}).
        Accepted = committed and searchable at once. The same text (case and spaces aside) in the same scope as an active record
        adds nothing: its id is returned instead. The same id replaces that record. Returns the ids, in order."""
        records = list(records)
        batch_ids = {str(r["id"]) for r in records if r.get("id")}
        rows = [self._check(r, batch_ids) for r in records]
        out, new, seen = [], [], {}
        with self.lock:
            for r in rows:
                dup = seen.get((r["hash"], r["scope"]))
                if dup is None:
                    q = self.db.execute("SELECT id FROM records WHERE hash = ? AND scope IS ? AND status = 'active' AND id != ?",
                                        (r["hash"], r["scope"], r["id"])).fetchone()
                    dup = q[0] if q else None
                if dup is not None and dup != r["id"]:
                    out.append(dup); continue
                seen[(r["hash"], r["scope"])] = r["id"]; new.append(r); out.append(r["id"])
        if not new: return out
        e = self.ix.encode([{"id": r["id"], "text": r["text"], "meta": r["meta"]} for r in new])  # slow, outside the lock
        vec = self._vectors(e)
        with self.lock:
            with self._tx():
                seq = self.db.execute("SELECT coalesce(max(seq), 0) FROM records").fetchone()[0]
                for r in new:
                    seq += 1
                    self.db.execute("DELETE FROM keys WHERE record_id = ?", (r["id"],))
                    old = self.db.execute("SELECT recorded_at, superseded_by FROM records WHERE id = ?", (r["id"],)).fetchone()
                    self.db.execute("INSERT OR REPLACE INTO records VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                    (r["id"], seq, r["text"], r["kind"], r["scope"], r["status"], r["supersedes"], old[1] if old else None,
                                     r["source"], r["author"], r["happened_at"], _now(), r["hash"], json.dumps(r["meta"], ensure_ascii=False)))
                    self.db.executemany("INSERT INTO keys VALUES (?, ?)", [(k, r["id"]) for k in r["keys"]])
                    self.db.execute("INSERT OR REPLACE INTO vectors VALUES (?, ?, ?, ?, ?, ?, ?)", (r["id"],) + vec[r["id"]])
                    if r["supersedes"]:
                        self.db.execute("UPDATE records SET status = 'superseded', superseded_by = ? WHERE id = ?", (r["id"], r["supersedes"]))
            self.ix.insert(e); self.cache.clear()
        return out

    def set_status(self, id, status):
        """active / check (kind 'state' only) / superseded / archived"""
        if status not in STATUSES: raise ValueError(f"status {status!r}, one of {', '.join(STATUSES)}")
        with self.lock:
            r = self.get(id)
            if r is None: raise KeyError(id)
            if status == "check" and r["kind"] != "state": raise ValueError("status 'check' is for kind 'state'")
            with self._tx(): self.db.execute("UPDATE records SET status = ? WHERE id = ?", (status, id))
            self.cache.clear()

    def forget(self, ids=None, where=None):
        """delete for good: the records, their vectors, chunks and keys, links of other records to them, and the store's own
        log lines that showed them; the file overwrites what it deleted (secure_delete). Not reached: a JSONL log at a path
        or a log callable you gave, backups and copies of the file. Returns the ids deleted."""
        with self.lock:
            ids = set(ids or []) | (set(self._filter(where, None)) if where else set())
            ids = [i for i in ids if self.db.execute("SELECT 1 FROM records WHERE id = ?", (i,)).fetchone()]
            if not ids: return []
            q = ",".join("?" * len(ids))
            with self._tx():
                for t, col in (("records", "id"), ("vectors", "record_id"), ("keys", "record_id")):
                    self.db.execute(f"DELETE FROM {t} WHERE {col} IN ({q})", ids)
                self.db.execute(f"UPDATE records SET supersedes = NULL WHERE supersedes IN ({q})", ids)
                self.db.execute(f"UPDATE records SET superseded_by = NULL WHERE superseded_by IN ({q})", ids)
                self.db.execute(f"DELETE FROM log WHERE n IN (SELECT n FROM log_ids WHERE record_id IN ({q}))", ids)
                self.db.execute(f"DELETE FROM log_ids WHERE n NOT IN (SELECT n FROM log)")
            self.ix.remove(ids); self.cache.clear()
            return sorted(ids)

    remove = forget

    # reading ------------------------------------------------------------------------------------------------------------------
    def get(self, id):
        """the full record with its model fields, or None (superseded and archived ones too)"""
        rows = self._rows("SELECT * FROM records WHERE id = ?", (str(id),))
        if not rows: return None
        r = rows[0]; r.pop("seq"); r["meta"] = json.loads(r["meta"] or "{}")
        r["keys"] = [k for (k,) in self.db.execute("SELECT key FROM keys WHERE record_id = ? ORDER BY key", (r["id"],))]
        return r

    def __len__(self):
        return self.db.execute("SELECT count(*) FROM records").fetchone()[0]

    def _filter(self, where, status):
        """ids allowed by where= (record fields and top-level meta keys, equality) and status"""
        where = dict(where or {}); sql, args = [], []
        if status is not None:
            st = (status,) if isinstance(status, str) else tuple(status)
            sql.append(f"status IN ({','.join('?' * len(st))})"); args += st
        for k in [k for k in where if k in COLUMNS or k == "id"]:
            sql.append(f"{k} IS ?"); args.append(where.pop(k))
        rows = self._rows("SELECT id, meta FROM records" + (" WHERE " + " AND ".join(sql) if sql else ""), args)
        if where:
            rows = [r for r in rows if all(json.loads(r["meta"] or "{}").get(k) == v for k, v in where.items())]
        return [r["id"] for r in rows]

    def _key_hits(self, query, allowed):
        qn = norm_key(query)
        hits = {}
        for key, rid in self.db.execute("SELECT key, record_id FROM keys WHERE instr(?, key) > 0", (qn,)):
            if rid not in allowed: continue
            for m in re.finditer(re.escape(key), qn):
                a, b = m.start(), m.end()
                if (a == 0 or not qn[a - 1].isalnum()) and (b == len(qn) or not qn[b].isalnum()):
                    hits.setdefault(rid, key); break
        if not hits: return []
        seq = dict(self.db.execute(f"SELECT id, seq FROM records WHERE id IN ({','.join('?' * len(hits))})", list(hits)))
        return sorted(hits.items(), key=lambda kv: -seq[kv[0]])  # newest first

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
                            "results": [[r["pos"], r["id"]] for r in res], "ms": round(1000 * (time.time() - t0), 1),
                            "abstain": abstain, "dense_top1": d1, "bm25_top1": b1, "used_ids": None, "task_ok": None})
            return out

    def _merged(self, query, where, status):
        allowed = set(self._filter(where, status))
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
        """a usage-log line: to `log` (path or callable) and, with keep_log, into the store with the record ids it shows"""
        emit(self.log, rec)
        if not self.keep_log: return
        ids = {x[1] for x in rec.get("results") or [] if isinstance(x, (list, tuple)) and len(x) > 1}
        ids |= {str(x) for x in rec.get("cited") or []}
        with self.lock:
            with self._tx():
                n = self.db.execute("INSERT INTO log(line) VALUES (?)", (json.dumps({"ts": _now(), "v": 1, **rec}, ensure_ascii=False, default=str),)).lastrowid
                self.db.executemany("INSERT INTO log_ids VALUES (?, ?)", [(n, i) for i in ids])

    def log_lines(self):
        return [json.loads(x) for (x,) in self.db.execute("SELECT line FROM log ORDER BY n")]

    def close(self):
        self.db.close()

    def __enter__(self): return self

    def __exit__(self, *a): self.close()
