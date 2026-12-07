"""Fixes after the 29.11 review of search.Memory (bitskit/11 §1 №1-9 and §2): each test was red before the fix."""
import os, sqlite3, threading, time, unicodedata
import pytest
from bitskitten.search import Memory
from bitskitten.llm import MemoryTools
from test_memory_store import Fake, RECS


def mem(tmp_path, enc=None, name="m.db", **kw):
    return Memory(str(tmp_path / name), encoder=enc or Fake(), **kw)


def test_forget_where_missing_meta_key_matches_nothing(tmp_path):
    m = mem(tmp_path); m.add(RECS)
    assert m.forget(where={"clinet": None}) == [] and len(m) == 12
    assert m.search("deploy", where={"team": None})["results"] == []


def test_forget_takes_a_single_id_string(tmp_path):
    m = mem(tmp_path); m.add([{"id": "a", "text": "alpha record text"}, {"id": "ab", "text": "beta record text"}])
    assert m.forget("ab") == ["ab"] and m.get("a") is not None


def test_duplicate_of_text_the_batch_replaces_is_kept(tmp_path):
    m = mem(tmp_path); m.add([{"id": "x", "text": "Office opens at nine"}])
    assert m.add([{"id": "x", "text": "Office opens at ten"}, {"id": "y", "text": "Office opens at nine"}]) == ["x", "y"]
    assert m.get("y")["text"] == "Office opens at nine" and len(m) == 2


def test_duplicate_of_an_archived_record_in_the_batch_is_kept(tmp_path):
    m = mem(tmp_path)
    assert m.add([{"id": "a", "text": "Office opens at nine", "status": "archived"}, {"id": "b", "text": "Office opens at nine"}]) == ["a", "b"]
    assert [x["id"] for x in m.search("office opens")["results"]] == ["b"]


def test_replace_by_id_and_supersedes_are_not_swallowed_by_dedupe(tmp_path):
    m = mem(tmp_path); m.add([{"id": "p", "text": "Office opens at nine"}, {"id": "o", "text": "Office opens at eight"}])
    assert m.add([{"id": "o", "text": "Office opens at nine"}]) == ["o"] and m.get("o")["text"] == "Office opens at nine"
    m.add([{"id": "q", "text": "Office closes at six"}])
    n = m.add([{"id": "n", "text": "Office opens at nine", "supersedes": "q", "keys": ["REF-1"]}])
    assert n == ["n"] and m.get("q")["status"] == "superseded" and m.get("n")["keys"] == ["ref-1"]


def test_plain_duplicate_returns_existing_id_and_keeps_its_keys(tmp_path):
    m = mem(tmp_path); a = m.add([{"text": "Office opens at nine"}])[0]
    assert m.add([{"text": "office opens at NINE", "keys": ["HOURS"]}]) == [a] and m.get(a)["keys"] == ["hours"]


def test_supersede_within_a_batch_in_any_order(tmp_path):
    m = mem(tmp_path)
    m.add([{"id": "new", "text": "Deploys run on Wednesday", "supersedes": "old"}, {"id": "old", "text": "Deploys run on Tuesday"}])
    assert m.get("old")["status"] == "superseded" and m.get("old")["superseded_by"] == "new"
    assert [x["id"] for x in m.search("deploys run")["results"]] == ["new"]


def test_self_supersede_is_rejected(tmp_path):
    with pytest.raises(ValueError): mem(tmp_path).add([{"id": "s", "text": "a record about itself", "supersedes": "s"}])


def test_replacing_a_superseded_record_keeps_its_lifecycle(tmp_path):
    m = mem(tmp_path); m.add([{"id": "a", "text": "Deploys run on Tuesday"}])
    m.add([{"id": "b", "text": "Deploys run on Wednesday", "supersedes": "a"}])
    m.add([{"id": "a", "text": "Deploys ran on Tuesday until May"}])
    r = m.get("a"); assert r["status"] == "superseded" and r["superseded_by"] == "b"
    m.add([{"id": "a", "text": "Deploys ran on Tuesday until May", "status": "active"}])
    r = m.get("a"); assert r["status"] == "active" and r["superseded_by"] is None


def test_reads_from_threads(tmp_path):
    m = mem(tmp_path); m.add(RECS)
    bad = []

    def reader():
        for _ in range(200):
            try:
                if m.get("r3") is None or len(m) != 12: bad.append("wrong")
            except Exception as e: bad.append(type(e).__name__)
    ts = [threading.Thread(target=reader) for _ in range(4)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert bad == []


@pytest.mark.sqlite_only
def test_failed_commit_leaves_the_store_usable(tmp_path):
    m = mem(tmp_path, keep_log=False); m.add(RECS[:2])
    other = sqlite3.connect(str(tmp_path / "m.db"), timeout=0); other.execute("BEGIN"); other.execute("SELECT count(*) FROM records").fetchone()
    m.db.execute("PRAGMA busy_timeout = 0")
    with pytest.raises(sqlite3.OperationalError):
        m.add([{"id": "z", "text": "Backups are copied daily to another region"}])
    other.rollback(); other.close()
    assert not m.db.in_transaction and m.get("z") is None and "z" not in m.ix.pos
    assert m.add([{"id": "z", "text": "Backups are copied daily to another region"}]) == ["z"] and m.get("z")


def test_rebuild_is_atomic(tmp_path, monkeypatch):
    m = mem(tmp_path); m.add(RECS); m.close()
    m2 = None
    orig = Memory._write_meta

    def boom(self, *a, **kw):
        orig(self, *a, **kw); raise RuntimeError("crash after the vectors")
    monkeypatch.setattr(Memory, "_write_meta", boom)
    with pytest.raises(RuntimeError):
        m2 = mem(tmp_path, model_id="other-model", rebuild=True)
    monkeypatch.setattr(Memory, "_write_meta", orig)
    m3 = mem(tmp_path)   # the old model still opens it, with its own vectors
    assert m3.search(RECS[3]["text"])["dense_top1"] > 0.99


def test_memory_tools_remember_tells_the_truth(tmp_path):
    m = mem(tmp_path); text = "The coffee machine is on the third floor near the kitchen"
    first = m.add([{"text": text}])[0]
    mt = MemoryTools(m, writable=True)
    out, err = mt.call("memory_remember", {"text": text})
    assert not err and first in out and m.get(first)
    mid = mt.call("memory_remember", {"text": "Parking passes are issued by the front desk on Mondays"})[0].split()[-1]
    m.set_status(mid, "archived"); m.add([{"id": mid, "text": m.get(mid)["text"], "kind": "procedure", "status": "archived", "keys": ["PARK"]}])
    mt.call("memory_remember", {"text": "Parking passes are issued by the front desk on Mondays"})
    r = m.get(mid); assert r["status"] == "archived" and r["kind"] == "procedure" and r["keys"] == ["park"]


def test_two_stores_on_one_file_do_not_crash_search(tmp_path):
    m1, m2 = mem(tmp_path), mem(tmp_path)
    m1.add(RECS); m2.add([{"id": "bug", "text": "Login fails after the update", "keys": ["BUG-245"]}])
    assert all(x["id"] != "bug" for x in m1.search("BUG-245")["results"])


@pytest.mark.sqlite_only
def test_search_survives_a_locked_log(tmp_path):
    m = mem(tmp_path); m.add(RECS); m.db.execute("PRAGMA busy_timeout = 0")
    other = sqlite3.connect(str(tmp_path / "m.db"), timeout=0); other.execute("BEGIN IMMEDIATE")
    with pytest.warns(UserWarning):
        assert m.search("deploy")["results"]
    other.rollback(); other.close()


def test_concurrent_same_text_gives_one_record(tmp_path):
    class Slow(Fake):
        def __call__(self, texts, prefix="", bs=None):
            time.sleep(0.05); return super().__call__(texts, prefix, bs)
    m = mem(tmp_path, Slow()); out = []
    ts = [threading.Thread(target=lambda: out.append(m.add([{"text": "Same words from two threads"}])[0])) for _ in range(2)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert len(set(out)) == 1 and len(m) == 1


@pytest.mark.sqlite_only
def test_foreign_and_newer_files_are_refused(tmp_path):
    p = tmp_path / "other.db"; c = sqlite3.connect(str(p)); c.execute("CREATE TABLE users(id)"); c.commit(); c.close()
    with pytest.raises(ValueError, match="not a bitskitten"): mem(tmp_path, name="other.db")
    assert [r[0] for r in sqlite3.connect(str(p)).execute("SELECT name FROM sqlite_master WHERE type='table'")] == ["users"]
    m = mem(tmp_path); m.add(RECS[:1]); m.db.execute("UPDATE meta SET value = '2' WHERE key = 'schema'"); m.close()
    with pytest.raises(ValueError, match="schema v2"): mem(tmp_path)


def test_other_dense_text_or_dim_needs_rebuild(tmp_path):
    m = mem(tmp_path); m.add(RECS); m.close()
    with pytest.raises(ValueError, match="rebuild"): mem(tmp_path, dense_text=lambda t: t.upper())


def test_keys_boundaries_underscore_and_unicode(tmp_path):
    m = mem(tmp_path); m.add([{"id": "f", "text": "the config loader", "keys": ["file.py"]},
                              {"id": "c", "text": "a cafe record", "keys": [unicodedata.normalize("NFC", "café")]}])
    assert all(x.get("key") is None for x in m.search("open my_file.py now")["results"])
    assert m.search(unicodedata.normalize("NFD", "café menu"))["results"][0]["id"] == "c"


def test_non_string_ids(tmp_path):
    m = mem(tmp_path); assert m.add([{"id": 0, "text": "zero record text"}, {"id": 1, "text": "one record text"}]) == ["0", "1"]
    assert m.forget([1]) == ["1"] and "1" not in m.ix.pos and len(m) == 1


def test_failed_open_closes_the_file(tmp_path):
    m = mem(tmp_path); m.add(RECS[:1]); m.close()
    with pytest.raises(ValueError): mem(tmp_path, model_id="x")
    fds = [os.readlink(f"/proc/self/fd/{f}") for f in os.listdir("/proc/self/fd") if os.path.exists(f"/proc/self/fd/{f}")]
    assert not any(x.startswith(str(tmp_path)) for x in fds)


def test_search_lines_carry_tokens(tmp_path):
    m = mem(tmp_path); m.add(RECS); m.search("deploy")
    assert m.log_lines()[-1]["tokens_returned"] > 0
