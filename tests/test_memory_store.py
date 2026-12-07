"""search.Memory (SQLite store) and the allow= filter of Index, on a deterministic fake encoder: no model needed."""
import hashlib, os, re
import numpy as np
import pytest
from bitskitten.search import Index, Memory
from bitskitten.nollm import Cards
from bitskitten.llm import MemoryTools

DIM = 64


class Fake:
    """bag of character 3-grams hashed into 64 dims, unit length; counts calls"""
    meta, file, maxlen, dp, qp, model_id = {}, "fake.onnx", 256, "", "", "fake-1"

    def __init__(self): self.calls = self.texts = 0

    def ntok(self, s): return len(s.split())

    def __call__(self, texts, prefix="", bs=None):
        self.calls += 1; self.texts += len(texts)
        out = np.zeros((len(texts), DIM), np.float32)
        for i, t in enumerate(texts):
            t = f" {(prefix + t).lower()} "
            for j in range(len(t) - 2):
                out[i, int(hashlib.md5(t[j:j + 3].encode()).hexdigest(), 16) % DIM] += 1
            n = np.linalg.norm(out[i]); out[i] /= n or 1
        return out


RECS = [{"id": f"r{i}", "text": t} for i, t in enumerate([
    "Deploys run on Tuesday and Friday after the review", "Vacation requests go to HR two weeks ahead",
    "The staging database is reset every night", "Refunds take 3 to 10 days to arrive",
    "Release notes live in CHANGELOG.md", "The office is closed on public holidays",
    "Deploy freeze during the last week of December", "Passwords rotate every 90 days",
    "Backups are copied to another region daily", "The on-call engineer answers within 15 minutes",
    "Deploy rollbacks need the release manager", "Expense reports are due by the 5th"])]


def ranking(r): return [(x["id"], x["dense"], x["bm25"]) for x in r["results"]]


def test_allow_all_is_the_old_path():
    ix = Index(RECS, encoder=Fake())
    for q in ("when do we deploy", "refund days", "!!!"):
        for p in (1, 2):
            a, b = ix.search(q, p), ix.search(q, p, allow={r["id"] for r in RECS})
            assert ranking(a) == ranking(b) and a["dense_top1"] == b["dense_top1"] and a["has_more"] == b["has_more"]


def test_allow_filters_before_ranking_and_abstain():
    ix = Index(RECS, encoder=Fake(), abstain_below=0.5)
    full = ix.search("Deploys run on Tuesday and Friday after the review")
    assert full["results"][0]["id"] == "r0" and not full["abstain"]
    part = ix.search("Deploys run on Tuesday and Friday after the review", allow={"r1", "r5", "r7"})
    assert {x["id"] for x in part["results"]} <= {"r1", "r5", "r7"} and part["abstain"]   # the hidden best match does not count
    assert ix.search("deploy", allow=set())["results"] == []


def mem(tmp_path, enc=None, **kw):
    return Memory(str(tmp_path / "m.db"), encoder=enc or Fake(), **kw)


def test_reopen_gives_the_same_ranking_without_encoding(tmp_path):
    m = mem(tmp_path)
    m.add(RECS[:7]); m.add(RECS[7:]); m.add([{"id": "r3", "text": "Refunds take 5 to 7 days now"}])
    before = [ranking(m.search(q, p)) for q in ("deploy", "refund days", "backups") for p in (1, 2)]
    m.close()
    enc = Fake(); m2 = mem(tmp_path, enc)
    assert enc.texts == 1  # the dimension probe; records are not re-encoded
    after = [ranking(m2.search(q, p)) for q in ("deploy", "refund days", "backups") for p in (1, 2)]
    assert before == after and len(m2) == 12


def test_same_ranking_as_index(tmp_path):
    m, ix = mem(tmp_path), Index(RECS, encoder=Fake())
    m.add(RECS)
    for q in ("deploy", "who answers on call", "HR"):
        assert ranking(m.search(q)) == ranking(ix.search(q)) and ranking(m.search(q, 2)) == ranking(ix.search(q, 2))


def test_duplicates_and_replace(tmp_path):
    m = mem(tmp_path)
    a = m.add([{"text": "Passwords rotate every 90 days", "scope": "it"}])[0]
    assert m.add([{"text": "  passwords ROTATE every 90 days ", "scope": "it"}]) == [a]   # same text, same scope: nothing new
    b = m.add([{"text": "Passwords rotate every 90 days", "scope": "hr"}])[0]
    assert b != a and len(m) == 2
    m.add([{"id": a, "text": "Passwords rotate every 60 days", "scope": "it"}])
    assert m.get(a)["text"].endswith("60 days") and len(m) == 2


def test_supersede_hides_the_old_record(tmp_path):
    m = mem(tmp_path); m.add(RECS)
    new = m.add([{"text": "Deploys run on Wednesday only", "supersedes": "r0", "kind": "procedure"}])[0]
    assert m.get("r0")["status"] == "superseded" and m.get("r0")["superseded_by"] == new
    ids = [x["id"] for p in (1, 2) for x in m.search("deploys run on tuesday", p)["results"]]
    assert "r0" not in ids and new in ids
    assert m.search("deploys run on tuesday", status=("superseded",))["results"][0]["id"] == "r0"
    with pytest.raises(ValueError):
        m.add([{"text": "x" * 30, "supersedes": "nope"}])


def test_where_status_and_check(tmp_path):
    m = mem(tmp_path)
    m.add([{"id": "a", "text": "Deploys run on Tuesday", "scope": "ops", "kind": "procedure", "meta": {"team": "core"}},
           {"id": "b", "text": "Deploys run on Friday", "scope": "web", "kind": "procedure", "meta": {"team": "front"}},
           {"id": "c", "text": "The deploy server is deploy-01", "scope": "ops", "kind": "state"}])
    ids = lambda **kw: {x["id"] for x in m.search("deploy", **kw)["results"]}
    assert ids(where={"scope": "ops"}) == {"a", "c"} and ids(where={"team": "front"}) == {"b"}
    assert ids(where={"scope": "ops", "kind": "state"}) == {"c"}
    m.set_status("c", "check"); assert m.search("deploy server", where={"id": "c"})["results"][0]["status"] == "check"
    m.set_status("a", "archived"); assert "a" not in ids()
    with pytest.raises(ValueError): m.set_status("b", "check")   # check is for kind=state


def test_keys_first_with_boundaries(tmp_path):
    m = mem(tmp_path); m.add(RECS)
    m.add([{"id": "bug", "text": "Login page fails after the update; fixed by the new session cookie", "keys": ["BUG-245"]}])
    r = m.search("что с bug-245 ?")
    assert r["results"][0]["id"] == "bug" and r["results"][0]["key"] == "bug-245" and not r["abstain"]
    assert all(x.get("key") is None for x in m.search("BUG-2451 deploy")["results"])


def test_paging_and_interface(tmp_path):
    m = mem(tmp_path); m.add(RECS)
    cards = Cards([{"id": r["id"], "q": r["text"], "a": ""} for r in RECS])
    for engine in (Index(RECS, encoder=Fake()), cards, m):
        p1, p2 = engine.search("deploy the release"), engine.search("deploy the release", page=2)
        assert {"results", "abstain", "has_more", "page", "query_id"} <= set(p1)
        assert [x["pos"] for x in p1["results"]] == list(range(1, len(p1["results"]) + 1))
        assert all(x["pos"] > 5 for x in p2["results"]) and all({"pos", "id", "text"} <= set(x) for x in p1["results"])
        with pytest.raises(ValueError): engine.search("deploy", page=3)
        assert engine.search("")["results"] == [] and engine.search("")["abstain"]


def test_memory_tools_over_memory(tmp_path):
    m = mem(tmp_path); m.add(RECS)
    mt = MemoryTools(m, writable=True, session="s")
    out, err = mt.call("memory_search", {"query": "when do deploys run"}); assert not err and "r0" in out
    out, err = mt.call("memory_remember", {"text": "The coffee machine is on the third floor near the kitchen"}); assert not err
    assert len(m) == 13
    assert any(r["type"] == "search" for r in m.log_lines())


def _bytes_of(tmp_path):
    return b"".join(open(os.path.join(tmp_path, f), "rb").read() for f in os.listdir(tmp_path) if f.startswith("m.db"))


@pytest.mark.sqlite_only
@pytest.mark.parametrize("secure", [True, False])
def test_forget_erases_the_bytes(tmp_path, secure):
    marker = "Zyxwvut-4417 passport number of the test user"
    m = mem(tmp_path); m.add(RECS); fid = m.add([{"text": marker, "keys": ["zyxwvut-4417"], "meta": {"note": marker}}])[0]
    m.search("Zyxwvut-4417 passport"); m.add([{"text": "Lost passports go to the front desk", "supersedes": fid}])
    if not secure: m.db.execute("PRAGMA secure_delete = OFF")   # red control: without it the bytes stay in free pages
    assert m.forget([fid]) == [fid]
    assert m.get(fid) is None and all(x["id"] != fid for x in m.search("passport number")["results"])
    assert not any("Zyxwvut" in str(line) for line in m.log_lines())   # the line of the search that showed it is gone
    assert all(m.get(x["id"])["supersedes"] != fid for x in m.search("passports")["results"])
    m.close()
    assert (b"Zyxwvut-4417" in _bytes_of(tmp_path)) is (not secure)


def test_query_text_in_the_log_is_the_callers_choice(tmp_path):
    m = mem(tmp_path, log_query_text=False); m.add(RECS)
    m.search("Zyxwvut-4417 deploy")   # a query that names personal data but shows other records: forget cannot find it
    assert all(line["query"] is None for line in m.log_lines())


def test_model_mismatch_and_rebuild(tmp_path):
    m = mem(tmp_path); m.add(RECS); m.close()
    with pytest.raises(ValueError, match="rebuild=True"):
        mem(tmp_path, model_id="other-model")
    enc = Fake(); m2 = mem(tmp_path, enc, model_id="other-model", rebuild=True)
    assert enc.texts >= 12 and len(m2) == 12 and m2.search("deploy")["results"]


def test_the_run_is_on_the_store_asked_for(tmp_path):   # else a broken swap in conftest.py would pass on SQLite unseen
    from bitskitten.facts import Facts
    want = "Postgres" if os.environ.get("BITSKITTEN_STORE") == "postgres" else "SQLite"
    with mem(tmp_path) as m, Facts(str(tmp_path / "f.db")) as f:
        assert (type(m.store).__name__, type(f.store).__name__) == (want + "Store", want + "Facts")
