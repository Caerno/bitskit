"""facts.Facts: names, the time window, import by id, the store behind it."""
import sqlite3
import pytest
from bitskitten.facts import Facts, SQLiteFacts


@pytest.fixture
def facts(tmp_path):
    with Facts(str(tmp_path / "facts.db")) as f:
        yield f


def test_query_both_sides_and_names_without_case(facts):
    facts.add("Billing Service", "runs on", "Postgres 14")
    facts.add("reports", "reads", "billing_service")
    got = facts.query("billing service")
    assert [(f["direction"], f["subject"], f["predicate"], f["object"]) for f in got] == [
        ("outgoing", "billing service", "runs_on", "Postgres 14"), ("incoming", "reports", "reads", "billing service")]
    assert [f["direction"] for f in facts.query("BILLING_SERVICE", direction="incoming")] == ["incoming"]
    assert facts.query("nobody") == []
    with pytest.raises(ValueError):
        facts.query("billing service", direction="sideways")


def test_a_fact_that_holds_is_not_added_twice(facts):
    a = facts.add("a", "likes", "b")
    assert facts.add("A", "likes", "B", valid_from="2020-01-01") == a and len(facts) == 1
    assert facts.invalidate("a", "likes", "b", ended="2021-01-01") == 1
    assert facts.add("a", "likes", "b") != a and len(facts) == 2  # true again: a new fact, the old one stays


def test_invalidate_leaves_the_past(facts):
    facts.add("billing", "runs on", "pg14", valid_from="2025-01-10")
    assert facts.invalidate("billing", "runs on", "pg14", ended="2026-03-01") == 1
    assert facts.invalidate("billing", "runs on", "pg14") == 0  # nothing current left
    facts.add("billing", "runs on", "pg16", valid_from="2026-03-01")
    now = {f["object"]: f["current"] for f in facts.query("billing")}
    assert now == {"pg14": False, "pg16": True}
    assert [f["object"] for f in facts.query("billing", as_of="2025-06-01")] == ["pg14"]
    assert [f["object"] for f in facts.query("billing", as_of="2026-03-01")] == ["pg14", "pg16"]  # both ends count
    assert facts.query("billing", as_of="2024-01-01") == []


def test_timeline_and_stats(facts):
    facts.add("x", "p", "undated")
    facts.add("x", "p", "late", valid_from="2026-02-01")
    facts.add("x", "q", "early", valid_from="2026-01-01")
    assert [f["object"] for f in facts.timeline("x")] == ["early", "late", "undated"]
    assert [f["object"] for f in facts.timeline(limit=1)] == ["early"]
    s = facts.stats()
    assert (s["entities"], s["facts"], s["current"], s["expired"], s["predicates"]) == (4, 3, 3, 0, {"p": 2, "q": 1})


def test_import_by_id_is_idempotent_and_a_batch_is_all_or_nothing(facts):
    for _ in range(2):
        facts.add("a", "p", "b", valid_to="2020-01-01", source="rec-1", id="t1")
    assert len(facts) == 1 and facts.query("a")[0]["source"] == "rec-1" and not facts.query("a")[0]["current"]
    with pytest.raises(ValueError):
        with facts.transaction():
            facts.add("c", "p", "d")
            facts.add("", "p", "d")
    assert len(facts) == 1 and facts.query("c") == []


@pytest.mark.sqlite_only
def test_a_file_of_something_else_is_refused(tmp_path):
    path = str(tmp_path / "other.db")
    db = sqlite3.connect(path); db.execute("CREATE TABLE records(id)"); db.commit(); db.close()
    with pytest.raises(ValueError, match="not a bitskitten Facts file"):
        Facts(path)
    with pytest.raises(ValueError):
        Facts()


def test_a_store_of_your_own(tmp_path):
    store = SQLiteFacts(str(tmp_path / "f.db"))
    with Facts(store=store) as f:
        f.add("a", "p", "b")
        assert f.store is store and len(f) == 1
