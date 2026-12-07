"""examples/postgres_store.py answers as SQLite does, also after a restart. Needs a server: BITSKITTEN_PG_DSN=postgresql://..."""
import os, sys, uuid

import pytest

DSN = os.environ.get("BITSKITTEN_PG_DSN")
if not DSN or os.environ.get("BITSKITTEN_STORE"):  # with BITSKITTEN_STORE the "SQLite" side would be PostgreSQL too
    pytest.skip("needs BITSKITTEN_PG_DSN and no BITSKITTEN_STORE", allow_module_level=True)
psycopg = pytest.importorskip("psycopg")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples"))

from postgres_store import PostgresFacts, PostgresStore
from bitskitten.facts import Facts
from bitskitten.search import Memory
from test_memory_store import Fake, RECS

CORPUS = RECS + [
    {"id": "k1", "text": "Рубильник серверной стоит за дверью 4", "scope": "ops", "kind": "note", "keys": ["рубильник", "DOOR-4"]},
    {"id": "k2", "text": "The staging database is reset every night", "scope": "ops", "meta": {"team": "core", "n": 3}},
    {"id": "t1", "text": "Standup moved to 10:15", "scope": "ops", "happened_at": "2026-05-02", "author": "a"},
    {"id": "t2", "text": "Standup moved to 10:30", "scope": "ops", "happened_at": "2026-04-01", "source": "chat"},
    {"id": "t3", "text": "The Zebra release is frozen", "scope": 7, "happened_at": 2026, "kind": "state", "status": "check"},
]
QUERIES = ["when do we deploy", "рубильник за дверью", "DOOR-4 and standup", "database reset", "something about holidays", "zebra"]


def change(m):
    """every kind of write"""
    ids = m.add(CORPUS)
    ids += m.add([{"id": "dup", "text": "  the STAGING database is reset every night ", "scope": "ops", "keys": ["nightly"]}])
    ids += m.add([{"id": "t4", "text": "Standup moved to 11:00", "scope": "ops", "supersedes": "t1", "keys": ["standup"]}])
    ids += m.add([{"id": "r3", "text": "Refunds take 5 days to arrive", "keys": ["refund"]}])  # the same id: replaced
    m.set_status("r5", "archived")
    m.search("expense reports")  # a log line that shows r11, which then goes
    return ids, m.forget(["r11"], where={"author": "a"})


def clean(record):
    return {k: v for k, v in record.items() if k != "recorded_at"}


def answers(m):
    out = []
    for q in QUERIES:
        for kw in ({}, {"where": {"scope": "ops"}}, {"where": {"scope": None}}, {"where": {"team": "core"}}, {"status": None}):
            for page in (1, 2):
                r = m.search(q, page=page, **kw)
                out.append(([clean(x) for x in r["results"]], r["abstain"], r["has_more"], r["dense_top1"], r["bm25_top1"]))
    out.append([clean(x) for x in m.records()])
    out.append([x["id"] for x in m.records(where={"scope": "ops"}, status=None, limit=3)])
    out.append((len(m), m.count(), m.count(status=None), m.count(by=("scope", "kind"), status=None), m.count(by="team")))
    out.append([m.get(i) and clean(m.get(i)) for i in ("t1", "t3", "t4", "r3", "k2", "r11", "dup")])
    out.append([m.similar(CORPUS[2]["text"]), m.similar("Standup moved to 11:00", where={"scope": "ops"})])
    out.append([{k: v for k, v in line.items() if k not in ("ts", "ms")} for line in m.log_lines()])
    return out


def test_memory_answers_as_on_sqlite_before_and_after_a_restart(tmp_path):
    schema, path = "p_" + uuid.uuid4().hex[:20], str(tmp_path / "m.db")
    lite = Memory(path, encoder=Fake())
    pg = Memory(store=PostgresStore(DSN, schema), encoder=Fake())
    assert change(pg) == change(lite)
    assert answers(pg) == answers(lite)
    lite.close(); pg.close()
    enc = Fake()
    lite, pg = Memory(path, encoder=Fake()), Memory(store=PostgresStore(DSN, schema), encoder=enc)
    assert enc.texts == 1  # the probe of the dimension only: stored vectors are read, nothing is encoded again
    assert answers(pg) == answers(lite)
    pg.close(); lite.close()


def test_facts_answer_as_on_sqlite(tmp_path):
    def run(f):
        f.add("Billing", "runs on", "pg14", valid_from="2025-01-10", source="r1")
        f.invalidate("billing", "runs on", "pg14", ended="2026-03-01")
        f.add("billing", "runs on", "pg16", valid_from="2026-03")
        f.add("reports", "reads", "Billing", confidence=0.5)
        again = f.add("reports", "reads", "billing")
        f.add("a", "Likes", "b", valid_from="2024", valid_to="2025", id="given", recorded_at="2024-01-01T00:00:00Z")
        return (again == f.current("reports", "reads", "billing"), f.query("billing"), f.query("billing", as_of="2025-06-01"),
                f.query("billing", direction="incoming"), f.timeline(), f.timeline("billing"), f.timeline(limit=2), f.stats(), len(f))

    schema = "q_" + uuid.uuid4().hex[:20]
    with Facts(str(tmp_path / "f.db")) as lite, Facts(store=PostgresFacts(DSN, schema)) as pg:
        assert run(pg) == run(lite)
    with Facts(str(tmp_path / "f.db")) as lite, Facts(store=PostgresFacts(DSN, schema)) as pg:
        assert pg.timeline() == lite.timeline() and pg.stats() == lite.stats()


def name(prefix):
    return prefix + uuid.uuid4().hex[:20]


def test_a_statement_that_fails_in_a_nested_transaction_leaves_the_outer_writes():
    with Facts(store=PostgresFacts(DSN, name("n_"))) as f:
        with f.transaction():
            f.add("a", "p", "b")
            with pytest.raises(psycopg.errors.DivisionByZero), f.transaction():
                f.store.db.execute("SELECT 1/0")
        assert f.current("a", "p", "b")


def test_odd_values_are_kept_or_refused_as_on_sqlite(tmp_path):
    def records(m):
        m.add([{"id": "f", "text": "floats", "scope": 0.1 + 0.2, "happened_at": 1765100000.123456, "kind": float("nan"), "author": 1e16}])
        with pytest.raises(Exception) as e:
            m.add([{"id": "ok", "text": "fine"}, {"id": "bad", "text": "x y", "kind": ["a"]}])
        return e.type, clean(m.get("f")), len(m)

    def facts(f):
        f.add("a", "p", "b", confidence=True)
        f.add("c", "p", "d", confidence=float("nan"))
        with pytest.raises(Exception) as e:
            f.add("e", "p", "f", source=["r1"])
        return e.type, f.query("a"), f.query("c"), f.timeline(limit=-1), len(f)

    with Memory(str(tmp_path / "m.db"), encoder=Fake()) as lite, Memory(store=PostgresStore(DSN, name("o_")), encoder=Fake()) as pg:
        assert records(pg) == records(lite)
    with Facts(str(tmp_path / "f.db")) as lite, Facts(store=PostgresFacts(DSN, name("o_"))) as pg:
        assert facts(pg) == facts(lite)


def test_a_foreign_or_newer_schema_is_refused_and_left_alone():
    foreign, newer = name("x_"), name("y_")
    with psycopg.connect(DSN, autocommit=True) as db:
        db.execute(f"CREATE SCHEMA {foreign}")
        db.execute(f"CREATE TABLE {foreign}.log(line text)")
        with pytest.raises(ValueError, match="other tables"):
            Memory(store=PostgresStore(DSN, foreign), encoder=Fake())
        Memory(store=PostgresStore(DSN, newer), encoder=Fake()).close()
        db.execute(f"UPDATE {newer}.meta SET value = '99' WHERE key = 'schema'")
        db.execute(f"DROP TABLE {newer}.log_ids")
        with pytest.raises(ValueError, match="schema v99"):
            Memory(store=PostgresStore(DSN, newer), encoder=Fake())
        assert db.execute("SELECT to_regclass(%s)", (f"{newer}.log_ids",)).fetchone()[0] is None


def test_a_held_lock_is_not_waited_for_for_ever():
    store = PostgresFacts(DSN, name("l_"))
    assert store.db.execute("SHOW lock_timeout").fetchone()[0] == "5s"
    store.db.execute("SET lock_timeout = '200ms'")
    with psycopg.connect(DSN) as other:  # an open transaction: it holds the lock until the block ends
        other.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (store.schema,))
        with pytest.raises(psycopg.errors.LockNotAvailable), store.transaction():
            pass
    store.close()
