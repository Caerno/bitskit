"""Facts with a time window: subject - predicate - object, true from valid_from to valid_to. A fact that stops being true is not
deleted: invalidate() closes it, and query(as_of=) still sees it in the past.

    facts = Facts("facts.db")
    facts.add("billing", "runs on", "postgres 14", valid_from="2025-01-10")
    facts.invalidate("billing", "runs on", "postgres 14", ended="2026-03-01")
    facts.add("billing", "runs on", "postgres 16", valid_from="2026-03-01")
    facts.query("billing")                       # both; "current" says which one holds
    facts.query("billing", as_of="2025-06-01")   # only what held then

Names match without case, a space and "_" are the same, apostrophes are ignored. Dates are ISO (2026, 2026-03 or 2026-03-01,
a time may follow) and are compared as strings, so give full ones; both ends of a window count, so on the day of a change as_of sees both facts.
"current" means that no end is recorded.
Next to `bitskitten.search.Memory`, in a file of its own. Standard library only. All SQL is in SQLiteFacts: Facts(store=) takes
another object with the same methods."""
import contextlib, hashlib, re, sqlite3, threading, time

COLUMNS = ("id", "subject", "predicate", "object", "valid_from", "valid_to", "confidence", "source", "recorded_at")
DDL = """
CREATE TABLE IF NOT EXISTS entities(id TEXT PRIMARY KEY, name TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS facts(id TEXT PRIMARY KEY, subject TEXT NOT NULL, predicate TEXT NOT NULL, object TEXT NOT NULL,
    valid_from TEXT, valid_to TEXT, confidence REAL, source TEXT, recorded_at TEXT);
CREATE INDEX IF NOT EXISTS facts_subject ON facts(subject);
CREATE INDEX IF NOT EXISTS facts_object ON facts(object);
"""


def entity_id(name):
    return str(name).strip().lower().replace(" ", "_").replace("'", "")


def predicate_id(predicate):
    return str(predicate).strip().lower().replace(" ", "_")


_DATE = re.compile(r"\d{4}(-(0[1-9]|1[0-2])(-(0[1-9]|[12]\d|3[01])([T ][\d:.]+(Z|[+-]\d\d:?\d\d)?)?)?)?")


def _date(value, what):
    if value in (None, ""): return None
    if not _DATE.fullmatch(str(value)): raise ValueError(f"{what} must be a date like 2026-03-01, not {value!r}")
    return str(value)


class SQLiteFacts:
    """the storage of Facts: rows in and out, no rules"""

    def __init__(self, path):
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.lock = threading.RLock()
        try:
            tables = {n for (n,) in self.db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
            if tables - {"entities", "facts"}:
                raise ValueError(f"{path} is not a bitskitten Facts file (tables: {', '.join(sorted(tables))})")
            self.db.execute("PRAGMA secure_delete = ON")
            self.db.executescript(DDL)
        except BaseException:
            self.db.close(); raise

    @contextlib.contextmanager
    def transaction(self):
        """all or nothing; nested use joins the outer transaction"""
        with self.lock:
            if self.db.in_transaction:
                yield; return
            self.db.execute("BEGIN IMMEDIATE")
            try:
                yield
                self.db.execute("COMMIT")
            except BaseException:
                if self.db.in_transaction: self.db.execute("ROLLBACK")
                raise

    def add_entity(self, eid, name):
        with self.lock:
            self.db.execute("INSERT OR IGNORE INTO entities VALUES (?, ?)", (eid, name))

    def insert(self, fact):
        """-> False when a fact with this id is already there (it is left as it is)"""
        with self.lock:
            cur = self.db.execute(f"INSERT OR IGNORE INTO facts VALUES ({', '.join('?' * len(COLUMNS))})",
                                  [fact.get(c) for c in COLUMNS])
            return cur.rowcount > 0

    def current(self, subject, predicate, object):
        """-> (id, valid_from) of the open fact, or None"""
        with self.lock:
            return self.db.execute("SELECT id, valid_from FROM facts WHERE subject = ? AND predicate = ? AND object = ? "
                                   "AND valid_to IS NULL", (subject, predicate, object)).fetchone()

    def close_current(self, subject, predicate, object, ended):
        with self.lock:
            return self.db.execute("UPDATE facts SET valid_to = ? WHERE subject = ? AND predicate = ? AND object = ? "
                                   "AND valid_to IS NULL", (ended, subject, predicate, object)).rowcount

    def select(self, subject=None, object=None, either=None, as_of=None, by_time=False, limit=None):
        """facts with "subject_name" / "object_name"; either: the entity on any side"""
        where, args = [], []
        if subject is not None: where.append("f.subject = ?"); args.append(subject)
        if object is not None: where.append("f.object = ?"); args.append(object)
        if either is not None: where.append("(f.subject = ? OR f.object = ?)"); args += [either, either]
        if as_of:
            where.append("(f.valid_from IS NULL OR f.valid_from <= ?) AND (f.valid_to IS NULL OR f.valid_to >= ?)"); args += [as_of, as_of]
        sql = (f"SELECT {', '.join('f.' + c for c in COLUMNS)}, coalesce(s.name, f.subject), coalesce(o.name, f.object) FROM facts f "
               "LEFT JOIN entities s ON s.id = f.subject LEFT JOIN entities o ON o.id = f.object")
        if where: sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY f.valid_from IS NULL, f.valid_from, f.rowid" if by_time else " ORDER BY f.rowid"
        if limit is not None: sql += f" LIMIT {int(limit)}"
        with self.lock:
            return [dict(zip(COLUMNS + ("subject_name", "object_name"), r)) for r in self.db.execute(sql, args)]

    def counts(self):
        with self.lock:
            one = lambda q: self.db.execute(q).fetchone()[0]
            return {"entities": one("SELECT count(*) FROM entities"), "facts": one("SELECT count(*) FROM facts"),
                    "current": one("SELECT count(*) FROM facts WHERE valid_to IS NULL"),
                    "predicates": dict(self.db.execute("SELECT predicate, count(*) FROM facts GROUP BY 1 ORDER BY 2 DESC, 1"))}

    def close(self):
        with self.lock:
            self.db.close()


class Facts:
    def __init__(self, path=None, store=None):
        if (path is None) == (store is None): raise ValueError("give a path (SQLite) or store=, one of the two")
        self.store = SQLiteFacts(path) if store is None else store

    def transaction(self):
        """several writes as one: `with facts.transaction(): ...`"""
        return self.store.transaction()

    def add_entity(self, name):
        """register a name (the first spelling of a name is the one shown); add() does it for both sides by itself"""
        if not str(name).strip(): raise ValueError("empty name")
        self.store.add_entity(entity_id(name), str(name).strip())
        return entity_id(name)

    def add(self, subject, predicate, object, valid_from=None, valid_to=None, confidence=1.0, source=None, id=None, recorded_at=None):
        """-> the fact's id. Without id: an open fact that already holds is not added twice, its id is returned. With id (an
        import): written as given, unless that id is there."""
        if not all(str(x or "").strip() for x in (subject, predicate, object)):
            raise ValueError("subject, predicate and object must not be empty")
        s, p, o = entity_id(subject), predicate_id(predicate), entity_id(object)
        if id is None:
            valid_from, valid_to = _date(valid_from, "valid_from"), _date(valid_to, "valid_to")
            if valid_from and valid_to and valid_to < valid_from[:len(valid_to)]: raise ValueError("valid_to is before valid_from")
        with self.store.transaction():
            self.add_entity(subject); self.add_entity(object)
            if id is None:
                known = self.store.current(s, p, o) if valid_to is None else None
                if known: return known[0]
                id = f"t_{s}_{p}_{o}"[:80] + "_" + hashlib.sha1(f"{s}\0{p}\0{o}\0{valid_from}\0{time.time_ns()}".encode()).hexdigest()[:8]
            self.store.insert({"id": id, "subject": s, "predicate": p, "object": o, "valid_from": valid_from or None,
                               "valid_to": valid_to or None, "confidence": confidence, "source": source,
                               "recorded_at": recorded_at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        return id

    def current(self, subject, predicate, object):
        """the id of the open fact saying this, or None"""
        known = self.store.current(entity_id(subject), predicate_id(predicate), entity_id(object))
        return known[0] if known else None

    def invalidate(self, subject, predicate, object, ended=None):
        """the fact stopped being true on `ended` (default today) -> how many current facts were closed"""
        ended = _date(ended, "ended") or time.strftime("%Y-%m-%d")
        key = (entity_id(subject), predicate_id(predicate), entity_id(object))
        with self.store.transaction():
            known = self.store.current(*key)
            if known and known[1] and ended < known[1][:len(ended)]:
                raise ValueError(f"ended {ended} is before the fact began ({known[1]})")
            return self.store.close_current(*key, ended)

    def query(self, entity, as_of=None, direction="both"):
        """facts about an entity -> [{direction, subject, predicate, object, valid_from, valid_to, confidence, source, current}];
        "outgoing": the entity is the subject, "incoming": the object. as_of: only what held on that date."""
        if direction not in ("outgoing", "incoming", "both"): raise ValueError("direction: outgoing, incoming or both")
        as_of = _date(as_of, "as_of")
        eid, out = entity_id(entity), []
        for d, side in (("outgoing", "subject"), ("incoming", "object")):
            if direction in (d, "both"):
                for r in self.store.select(as_of=as_of, **{side: eid}):
                    out.append(self._shape(r, direction=d, **{side: entity}))
        return out

    def timeline(self, entity=None, limit=100):
        """facts in the order they began (undated last): of one entity, or the first `limit` of all"""
        eid = None if entity in (None, "") else entity_id(entity)
        rows = self.store.select(either=eid, by_time=True, limit=None if eid else limit)
        return [self._shape(r) for r in rows]

    def stats(self):
        """{entities, facts, current, expired, predicates: {name: n}}"""
        c = self.store.counts()
        return {**c, "expired": c["facts"] - c["current"]}

    def __len__(self):
        return self.store.counts()["facts"]

    @staticmethod
    def _shape(r, direction=None, subject=None, object=None):
        out = {"subject": subject or r["subject_name"], "predicate": r["predicate"], "object": object or r["object_name"],
               "valid_from": r["valid_from"], "valid_to": r["valid_to"], "confidence": r["confidence"], "source": r["source"],
               "current": r["valid_to"] is None}
        return {"direction": direction, **out} if direction else out

    def close(self):
        self.store.close()

    def __enter__(self): return self

    def __exit__(self, *a): self.close()
