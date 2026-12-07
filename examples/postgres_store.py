"""`Memory` and `Facts` on PostgreSQL instead of SQLite. An example, not part of the package: copy it next to your code.
Needs psycopg 3 (`pip install 'psycopg[binary]'`).

    from postgres_store import PostgresStore, PostgresFacts
    mem = Memory(store=PostgresStore("postgresql://user:password@host/db"), model_dir=fetch_model())
    facts = Facts(store=PostgresFacts("postgresql://user:password@host/db"))

Ranking stays in Python (the same `Index`, loaded at the start), so answers are the same as on SQLite. Each store takes a
schema of the database for itself (`schema=`). As with the SQLite file, one process writes a Memory.

What PostgreSQL does not give:
- `forget()` deletes the rows, but not the bytes: SQLite's secure_delete has no equivalent here. The old row versions stay
  in the table files until the space is reused after VACUUM, and the WAL, replicas and backups keep them longer.
- A NUL character is refused, in a stored text and also in a query or an id (psycopg.DataError).
- The confidence of a fact has to be a number.
"""
import contextlib, sqlite3, threading

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

from bitskitten.facts import COLUMNS as FACT

RECORD = ("id", "seq", "text", "kind", "scope", "status", "supersedes", "superseded_by", "source", "author", "happened_at",
          "recorded_at", "hash", "meta")
HEAD = "id, seq, meta, recorded_at, kind, scope, status, source, author, supersedes, superseded_by, happened_at"
VECTOR = ("record_id", "dim", "d", "c", "chunks", "title", "ntok")


_SQLITE = sqlite3.connect(":memory:", check_same_thread=False)


def _text(value):
    """what SQLite keeps when `value` is written into a TEXT column; refuses what SQLite refuses (and bytes)"""
    if value is None or isinstance(value, str): return value
    if isinstance(value, (bytes, bytearray, memoryview)): raise TypeError("bytes do not go into a text field")
    return _SQLITE.execute("SELECT CAST(? AS TEXT)", (value,)).fetchone()[0]


def _real(value):
    """as a REAL column of SQLite: True is 1.0, NaN is NULL"""
    return None if value is None or value != value else float(value)


class _Schema:
    """a connection that works in one schema of its own"""
    TABLES, REQUIRED, DDL = (), (), ()

    def __init__(self, dsn, schema):
        self.db = psycopg.connect(dsn, autocommit=True)
        self.schema = schema
        self.name = f"schema {schema!r} of database {self.db.info.dbname!r}"  # for error messages: no password in it
        self.db.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema)))
        self.db.execute("SET lock_timeout = '5s'")  # as SQLite, which gives up on a busy file after 5 s

    def _tables(self):
        """the tables of the schema, if it is a new one or ours"""
        found = {n for (n,) in self.db.execute("SELECT tablename FROM pg_tables WHERE schemaname = %s", (self.schema,))}
        if found and not set(self.REQUIRED) <= found <= set(self.TABLES):
            raise ValueError(f"{self.name} holds other tables: {', '.join(sorted(found))}")
        return found

    def _create(self):
        with self.transaction():
            # not IF NOT EXISTS: that asks for the right to create schemas even when this one is there
            if not self.db.execute("SELECT 1 FROM pg_namespace WHERE nspname = %s", (self.schema,)).fetchone():
                self.db.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(self.schema)))
            for statement in self.DDL: self.db.execute(statement)

    @contextlib.contextmanager
    def transaction(self):
        """all or nothing, one writer at a time across processes (as BEGIN IMMEDIATE). Nested use is a savepoint: PostgreSQL
        aborts a whole transaction on a failed statement, and its COMMIT would then drop the outer writes without an error"""
        nested = self.db.info.transaction_status != psycopg.pq.TransactionStatus.IDLE
        with self.db.transaction():
            if not nested: self.db.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (self.schema,))
            yield

    def _dicts(self, query, args=()):
        with self.db.cursor(row_factory=dict_row) as cur:
            return cur.execute(query, args).fetchall()

    def _column(self, query, args=()):
        return [row[0] for row in self.db.execute(query, args)]

    def close(self):
        self.db.close()


class PostgresStore(_Schema):
    """the storage of `bitskitten.search.Memory`: the methods of `search.sqlite_store.SQLiteStore`"""
    TABLES = ("meta", "records", "keys", "vectors", "log", "log_ids")
    REQUIRED = ("meta", "records")
    DDL = (
        "CREATE TABLE IF NOT EXISTS meta(key text PRIMARY KEY, value text)",
        "CREATE TABLE IF NOT EXISTS records(id text PRIMARY KEY, seq bigint NOT NULL, text text NOT NULL, kind text, scope text, "
        "status text NOT NULL, supersedes text, superseded_by text, source text, author text, happened_at text, "
        "recorded_at text, hash text, meta text)",
        "CREATE INDEX IF NOT EXISTS records_hash ON records(hash)",
        "CREATE TABLE IF NOT EXISTS keys(n bigserial, key text NOT NULL, record_id text NOT NULL)",
        "CREATE INDEX IF NOT EXISTS keys_record ON keys(record_id)",
        "CREATE TABLE IF NOT EXISTS vectors(record_id text PRIMARY KEY, dim integer, d bytea, c bytea, chunks text, title text, "
        "ntok integer)",
        "CREATE TABLE IF NOT EXISTS log(n bigserial PRIMARY KEY, line text)",
        "CREATE TABLE IF NOT EXISTS log_ids(n bigint NOT NULL, record_id text NOT NULL)",
        "CREATE INDEX IF NOT EXISTS log_ids_record ON log_ids(record_id)",
    )

    def __init__(self, dsn, schema="bitskitten_memory"):
        super().__init__(dsn, schema)

    def open(self, schema):
        meta = dict(self.db.execute("SELECT key, value FROM meta").fetchall()) if "meta" in self._tables() else {}
        if meta.get("schema") not in (None, str(schema)):  # before anything is created
            raise ValueError(f"{self.name}: store schema v{meta['schema']}, this bitskitten reads v{schema}")
        self._create()
        return meta

    def write_meta(self, pairs):
        for k, v in pairs.items():
            self.db.execute("INSERT INTO meta VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value", (k, v))

    def count(self):
        return self._column("SELECT count(*) FROM records")[0]

    def max_seq(self):
        return self._column("SELECT coalesce(max(seq), 0) FROM records")[0]

    def load(self, vectors=True):
        if not vectors: return self._dicts("SELECT id, text, meta FROM records ORDER BY seq")
        return self._dicts("SELECT r.id, r.text, r.meta, v.dim, v.d, v.c, v.chunks, v.title, v.ntok FROM records r "
                           "JOIN vectors v ON v.record_id = r.id ORDER BY r.seq")

    def _upsert(self, table, columns, values):
        rest = ", ".join(f"{c} = EXCLUDED.{c}" for c in columns[1:])
        self.db.execute(f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({', '.join(['%s'] * len(columns))}) "
                        f"ON CONFLICT ({columns[0]}) DO UPDATE SET {rest}", values)

    def reset_vectors(self, vectors):
        self.db.execute("DELETE FROM vectors")
        for rid, v in vectors.items(): self._upsert("vectors", VECTOR, (rid, *v))

    def put(self, r, keys, vector):
        self.db.execute("DELETE FROM keys WHERE record_id = %s", (r["id"],))
        self._upsert("records", RECORD, [r[c] if c == "seq" else _text(r[c]) for c in RECORD])
        self.insert_keys(r["id"], keys)
        self._upsert("vectors", VECTOR, (r["id"], *vector))

    def keys_of(self, rid):
        return self._column('SELECT key FROM keys WHERE record_id = %s ORDER BY key COLLATE "C"', (rid,))

    def insert_keys(self, rid, keys):
        for k in keys: self.db.execute("INSERT INTO keys (key, record_id) VALUES (%s, %s)", (k, rid))

    def update(self, rid, **fields):
        self.db.execute(f"UPDATE records SET {', '.join(f'{c} = %s' for c in fields)} WHERE id = %s",
                        [*map(_text, fields.values()), rid])

    def delete(self, ids):
        for table, column in (("records", "id"), ("vectors", "record_id"), ("keys", "record_id")):
            self.db.execute(f"DELETE FROM {table} WHERE {column} = ANY(%s)", (ids,))
        self.db.execute("UPDATE records SET supersedes = NULL WHERE supersedes = ANY(%s)", (ids,))
        self.db.execute("UPDATE records SET superseded_by = NULL WHERE superseded_by = ANY(%s)", (ids,))
        self.db.execute("DELETE FROM log WHERE n IN (SELECT n FROM log_ids WHERE record_id = ANY(%s))", (ids,))
        self.db.execute("DELETE FROM log_ids WHERE n NOT IN (SELECT n FROM log)")

    def get(self, rid):
        rows = self._dicts(f"SELECT {', '.join(RECORD)} FROM records WHERE id = %s", (rid,))
        return rows[0] if rows else None

    def heads(self, ids=None):
        if ids is None: return self._dicts(f"SELECT {HEAD} FROM records ORDER BY seq")
        return self._dicts(f"SELECT {HEAD} FROM records WHERE id = ANY(%s) ORDER BY seq", (list(ids),))

    def scan(self, where, statuses):
        tests, args = [], []
        if statuses is not None: tests.append("status = ANY(%s)"); args.append(list(statuses))
        for column, value in where.items():  # column: one of Memory's own field names
            if value is None: tests.append(f"{column} IS NULL")
            else: tests.append(f"{column} = %s"); args.append(_text(value))
        return self._dicts("SELECT id, meta FROM records" + (" WHERE " + " AND ".join(tests) if tests else "") + " ORDER BY seq", args)

    def newest(self):
        return self._column('SELECT id FROM records ORDER BY coalesce(happened_at, recorded_at) COLLATE "C" DESC NULLS LAST, seq DESC')

    def active(self, text_hash, scope):
        test, args = ("scope IS NULL", ()) if scope is None else ("scope = %s", (_text(scope),))
        return self._column(f"SELECT id FROM records WHERE hash = %s AND {test} AND status = 'active' ORDER BY seq", (text_hash, *args))

    def keys_in(self, text):
        return self.db.execute("SELECT key, record_id FROM keys WHERE strpos(%s, key) > 0 ORDER BY n", (text,)).fetchall()

    def add_log(self, line, ids):
        n = self._column("INSERT INTO log (line) VALUES (%s) RETURNING n", (line,))[0]
        for i in ids: self.db.execute("INSERT INTO log_ids VALUES (%s, %s)", (n, i))

    def log_lines(self):
        return self._column("SELECT line FROM log ORDER BY n")


class PostgresFacts(_Schema):
    """the storage of `bitskitten.facts.Facts`: the methods of `facts.SQLiteFacts`"""
    TABLES = ("entities", "facts")
    DDL = (  # COLLATE "C": dates and names compare byte by byte, as in SQLite
        "CREATE TABLE IF NOT EXISTS entities(id text PRIMARY KEY, name text NOT NULL)",
        'CREATE TABLE IF NOT EXISTS facts(n bigserial, id text PRIMARY KEY, subject text NOT NULL, predicate text COLLATE "C" '
        'NOT NULL, object text NOT NULL, valid_from text COLLATE "C", valid_to text COLLATE "C", confidence double precision, '
        "source text, recorded_at text)",
        "CREATE INDEX IF NOT EXISTS facts_subject ON facts(subject)",
        "CREATE INDEX IF NOT EXISTS facts_object ON facts(object)",
    )

    def __init__(self, dsn, schema="bitskitten_facts"):
        super().__init__(dsn, schema)
        self.lock = threading.RLock()
        try:
            self._tables()
            self._create()
        except BaseException:
            self.close(); raise

    @contextlib.contextmanager
    def transaction(self):
        with self.lock, super().transaction():
            yield

    def add_entity(self, eid, name):
        with self.lock:
            self.db.execute("INSERT INTO entities VALUES (%s, %s) ON CONFLICT DO NOTHING", (eid, name))

    def insert(self, fact):
        values = [(_real if c == "confidence" else _text)(fact.get(c)) for c in FACT]
        with self.lock:
            cur = self.db.execute(f"INSERT INTO facts ({', '.join(FACT)}) VALUES ({', '.join(['%s'] * len(FACT))}) "
                                  "ON CONFLICT (id) DO NOTHING", values)
            return cur.rowcount > 0

    def current(self, subject, predicate, object):
        with self.lock:
            return self.db.execute("SELECT id, valid_from FROM facts WHERE subject = %s AND predicate = %s AND object = %s "
                                   "AND valid_to IS NULL ORDER BY n", (subject, predicate, object)).fetchone()

    def close_current(self, subject, predicate, object, ended):
        with self.lock:
            return self.db.execute("UPDATE facts SET valid_to = %s WHERE subject = %s AND predicate = %s AND object = %s "
                                   "AND valid_to IS NULL", (ended, subject, predicate, object)).rowcount

    def select(self, subject=None, object=None, either=None, as_of=None, by_time=False, limit=None):
        where, args = [], []
        if subject is not None: where.append("f.subject = %s"); args.append(subject)
        if object is not None: where.append("f.object = %s"); args.append(object)
        if either is not None: where.append("(f.subject = %s OR f.object = %s)"); args += [either, either]
        if as_of:
            where.append("(f.valid_from IS NULL OR f.valid_from <= %s) AND (f.valid_to IS NULL OR f.valid_to >= %s)"); args += [as_of, as_of]
        query = (f"SELECT {', '.join('f.' + c for c in FACT)}, coalesce(s.name, f.subject) AS subject_name, "
                 "coalesce(o.name, f.object) AS object_name FROM facts f "
                 "LEFT JOIN entities s ON s.id = f.subject LEFT JOIN entities o ON o.id = f.object")
        if where: query += " WHERE " + " AND ".join(where)
        query += " ORDER BY f.valid_from IS NULL, f.valid_from, f.n" if by_time else " ORDER BY f.n"
        if limit is not None and int(limit) >= 0: query += f" LIMIT {int(limit)}"  # SQLite: a negative limit is none
        with self.lock:
            return self._dicts(query, args)

    def counts(self):
        with self.lock:
            one = lambda q: self._column(q)[0]
            return {"entities": one("SELECT count(*) FROM entities"), "facts": one("SELECT count(*) FROM facts"),
                    "current": one("SELECT count(*) FROM facts WHERE valid_to IS NULL"),
                    "predicates": dict(self.db.execute("SELECT predicate, count(*) FROM facts GROUP BY 1 ORDER BY 2 DESC, 1").fetchall())}

    def close(self):
        with self.lock:  # waits for a transaction of another thread
            super().close()
