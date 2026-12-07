"""BITSKITTEN_STORE=postgres (with BITSKITTEN_PG_DSN) runs the Memory and Facts tests on examples/postgres_store.py instead of
SQLite: a file path then stands for a schema of its own. Without it nothing here does anything. Tests that start the server
in a subprocess stay on SQLite: the server has no option for another store."""
import hashlib, os, sys, uuid

import pytest

POSTGRES = os.environ.get("BITSKITTEN_STORE") == "postgres"

if POSTGRES:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples"))
    import postgres_store
    import bitskitten.facts
    import bitskitten.search.memory

    def _schema(kind, path):
        key = uuid.uuid4().hex if str(path) == ":memory:" else os.path.abspath(str(path))
        return kind + hashlib.sha1(key.encode()).hexdigest()[:20]

    def _memory(path):
        return postgres_store.PostgresStore(os.environ["BITSKITTEN_PG_DSN"], _schema("m_", path))

    def _facts(path):
        return postgres_store.PostgresFacts(os.environ["BITSKITTEN_PG_DSN"], _schema("f_", path))

    bitskitten.search.memory.SQLiteStore = _memory
    bitskitten.facts.SQLiteFacts = _facts


def pytest_collection_modifyitems(items):
    if POSTGRES:
        for item in items:
            if item.get_closest_marker("sqlite_only"):
                item.add_marker(pytest.mark.skip(reason="about the SQLite file itself"))
