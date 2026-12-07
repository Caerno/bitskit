"""The storage of `Memory` on SQLite: rows in and out, no rules. All of Memory's SQL is here; `Memory(store=)` takes another
object with the same methods (examples/postgres_store.py in the repository). Memory serialises every call with its own lock."""
import contextlib, sqlite3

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
HEAD = "id, seq, meta, recorded_at, kind, scope, status, source, author, supersedes, superseded_by, happened_at"


def _marks(xs):
    return ",".join("?" * len(xs))


class SQLiteStore:
    def __init__(self, path):
        self.name = path
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)

    def open(self, schema):
        """check that the file is a store of this schema (or new), create what is missing -> meta as a dict"""
        tables = {n for (n,) in self.db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if tables and not ({"meta", "records"} <= tables and tables <= TABLES):
            raise ValueError(f"{self.name} is not a bitskitten Memory file (tables: {', '.join(sorted(tables))})")
        meta = dict(self.db.execute("SELECT key, value FROM meta")) if tables else {}
        if meta.get("schema") not in (None, str(schema)):
            raise ValueError(f"{self.name}: store schema v{meta['schema']}, this bitskitten reads v{schema}")
        self.db.execute("PRAGMA secure_delete = ON")  # deleted content is overwritten in the file, not left in free pages
        self.db.executescript(DDL)
        return meta

    @contextlib.contextmanager
    def transaction(self):
        """all or nothing; one writer at a time from its first statement"""
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.db.execute("COMMIT")
        except BaseException:
            if self.db.in_transaction: self.db.execute("ROLLBACK")
            raise

    def _rows(self, sql, args=()):
        cur = self.db.execute(sql, args); names = [d[0] for d in cur.description]
        return [dict(zip(names, r)) for r in cur.fetchall()]

    def write_meta(self, pairs):
        self.db.executemany("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", list(pairs.items()))

    # records ----------------------------------------------------------------------------------------------------------------
    def count(self):
        return self.db.execute("SELECT count(*) FROM records").fetchone()[0]

    def max_seq(self):
        return self.db.execute("SELECT coalesce(max(seq), 0) FROM records").fetchone()[0]

    def load(self, vectors=True):
        """records, oldest write first: id, text, meta; with vectors also dim, d, c, chunks, title, ntok"""
        if not vectors: return self._rows("SELECT id, text, meta FROM records ORDER BY seq")
        return self._rows("SELECT r.id, r.text, r.meta, v.dim, v.d, v.c, v.chunks, v.title, v.ntok FROM records r "
                          "JOIN vectors v ON v.record_id = r.id ORDER BY r.seq")

    def reset_vectors(self, vectors):
        """vectors: {id: (dim, d, c, chunks, title, ntok)}, all there are"""
        self.db.execute("DELETE FROM vectors")
        for rid, v in vectors.items(): self.db.execute("INSERT INTO vectors VALUES (?, ?, ?, ?, ?, ?, ?)", (rid,) + v)

    def put(self, r, keys, vector):
        """write a record (a dict of the columns of `records`), replacing one of the same id, with its keys and vector"""
        self.db.execute("DELETE FROM keys WHERE record_id = ?", (r["id"],))
        self.db.execute("INSERT OR REPLACE INTO records VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        [r[c] for c in ("id", "seq", "text", "kind", "scope", "status", "supersedes", "superseded_by", "source",
                                        "author", "happened_at", "recorded_at", "hash", "meta")])
        self.insert_keys(r["id"], keys)
        self.db.execute("INSERT OR REPLACE INTO vectors VALUES (?, ?, ?, ?, ?, ?, ?)", (r["id"],) + vector)

    def keys_of(self, rid):
        return [k for (k,) in self.db.execute("SELECT key FROM keys WHERE record_id = ? ORDER BY key", (rid,))]

    def insert_keys(self, rid, keys):
        self.db.executemany("INSERT INTO keys VALUES (?, ?)", [(k, rid) for k in keys])

    def update(self, rid, **fields):
        self.db.execute(f"UPDATE records SET {', '.join(f'{c} = ?' for c in fields)} WHERE id = ?", [*fields.values(), rid])

    def delete(self, ids):
        """the records, their vectors and keys, links of other records to them, log lines that showed them"""
        q = _marks(ids)
        for t, col in (("records", "id"), ("vectors", "record_id"), ("keys", "record_id")):
            self.db.execute(f"DELETE FROM {t} WHERE {col} IN ({q})", ids)
        self.db.execute(f"UPDATE records SET supersedes = NULL WHERE supersedes IN ({q})", ids)
        self.db.execute(f"UPDATE records SET superseded_by = NULL WHERE superseded_by IN ({q})", ids)
        self.db.execute(f"DELETE FROM log WHERE n IN (SELECT n FROM log_ids WHERE record_id IN ({q}))", ids)
        self.db.execute("DELETE FROM log_ids WHERE n NOT IN (SELECT n FROM log)")

    def get(self, rid):
        """all columns of one record, or None"""
        rows = self._rows("SELECT * FROM records WHERE id = ?", (rid,))
        return rows[0] if rows else None

    def heads(self, ids=None):
        """records without their text (id, seq, meta, recorded_at and the fields): all, or those of `ids` that exist"""
        if ids is None: return self._rows(f"SELECT {HEAD} FROM records")
        ids = list(ids)
        return self._rows(f"SELECT {HEAD} FROM records WHERE id IN ({_marks(ids)})", ids)

    def scan(self, where, statuses):
        """[{id, meta}] of records whose columns equal `where` (None: an empty field) and whose status is one of `statuses`
        (None: any)"""
        sql, args = [], []
        if statuses is not None: sql.append(f"status IN ({_marks(statuses)})"); args += statuses
        for column, value in where.items(): sql.append(f"{column} IS ?"); args.append(value)
        return self._rows("SELECT id, meta FROM records" + (" WHERE " + " AND ".join(sql) if sql else ""), args)

    def newest(self):
        """ids, newest first: by happened_at, else recorded_at, then by write order"""
        return [i for (i,) in self.db.execute("SELECT id FROM records ORDER BY coalesce(happened_at, recorded_at) DESC, seq DESC")]

    def active(self, text_hash, scope):
        """ids of active records with this text hash in this scope"""
        return [i for (i,) in self.db.execute("SELECT id FROM records WHERE hash = ? AND scope IS ? AND status = 'active'",
                                              (text_hash, scope))]

    def keys_in(self, text):
        """[(key, record id)] of the keys that occur in `text` as a substring"""
        return self.db.execute("SELECT key, record_id FROM keys WHERE instr(?, key) > 0", (text,)).fetchall()

    # log ---------------------------------------------------------------------------------------------------------------------
    def add_log(self, line, ids):
        n = self.db.execute("INSERT INTO log(line) VALUES (?)", (line,)).lastrowid
        self.db.executemany("INSERT INTO log_ids VALUES (?, ?)", [(n, i) for i in ids])

    def log_lines(self):
        return [x for (x,) in self.db.execute("SELECT line FROM log ORDER BY n")]

    def close(self):
        self.db.close()
