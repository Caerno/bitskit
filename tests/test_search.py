"""Edge cases: empty / whitespace / symbols-only / very long / mixed ru-en queries, paging without repeats, header strip, empty index,
long record shown as a chunk, usage log fields. Needs a model directory: BITSKITTEN_MODEL (skipped when absent)."""
import json, os
import pytest
from bitskitten.search import Index, strip_header

MODEL = os.environ.get("BITSKITTEN_MODEL", "")
pytestmark = pytest.mark.skipif(not os.path.isdir(MODEL), reason="no model directory (set BITSKITTEN_MODEL)")

RECS = [{"id": "a", "text": "> автор: x, 01.01\n> наблюдатели: y\nБот путает услуги при записи на УЗИ сердца, TICKET-245, фикс в MR !370"},
        {"id": "b", "text": "Deploy schedule: prod deploys Tuesday and Friday 9:00 MSK, DB dump before deploy"},
        {"id": "c", "text": "Длинная запись. " + " ".join(f"Пункт {i}: настройка группы рассылки и передача оператору." for i in range(120))}] + \
       [{"id": f"n{i}", "text": f"заметка номер {i} про разное: кофе, погода, книги {i}"} for i in range(12)]


@pytest.fixture(scope="module")
def ix(tmp_path_factory):
    return Index(RECS, model_dir=MODEL, log=str(tmp_path_factory.mktemp("log") / "usage.jsonl"))


def first(ix, q): return ix.search(q)["results"][0]["id"]


def test_empty_queries(ix):
    assert ix.search("")["results"] == [] and ix.search("   \n ")["results"] == []


def test_symbols_only(ix):
    assert isinstance(ix.search("!!! ??? ###")["results"], list)


def test_long_mixed_and_keys(ix):
    assert first(ix, "передача оператору " * 400) == "c"
    assert first(ix, "deploy schedule когда деплой прод") == "b"
    assert first(ix, "TICKET-245 УЗИ сердца") == "a"


def test_header_strip():
    assert strip_header(RECS[0]["text"]).startswith("Бот путает")


def test_paging(ix):
    p1 = ix.search("заметка про погоду"); p2 = ix.search("заметка про погоду", page=2, query_id=p1["query_id"])
    a, b = [x["id"] for x in p1["results"]], [x["id"] for x in p2["results"]]
    assert len(a) == len(b) == 5 and not set(a) & set(b) and p1["has_more"] and not p2["has_more"]


def test_long_record_shown_as_chunk(ix):
    c = ix.search("настройка группы рассылки")["results"][0]
    assert c["id"] == "c" and c["chunks_in_record"] > 1 and len(c["text"]) < len(RECS[2]["text"])


def test_empty_index(ix):
    assert Index([], encoder=ix.enc).search("что угодно")["results"] == []


def test_log_fields(ix):
    ix.search("кофе")
    last = json.loads(open(ix.log).read().splitlines()[-1])
    assert all(k in last for k in ("query", "results", "page", "tokens_returned", "ms", "used_ids", "task_ok"))


def test_abstain_flag_and_raw_scores(ix):
    r = ix.search("кофе и погода")
    assert "abstain" in r and r["dense_top1"] is not None and all("dense" in x and "bm25" in x for x in r["results"])
    hi = Index(RECS[:3], encoder=ix.enc, abstain_below=1.01).search("деплой")
    lo = Index(RECS[:3], encoder=ix.enc, abstain_below=-1.0).search("деплой")
    assert hi["abstain"] and hi["results"] and not lo["abstain"]   # «не знаю» не прячет результаты


def test_add_remove_get_upsert(ix):
    import numpy as np
    from bitskitten.llm import MemoryTools
    x = Index(RECS[:3], encoder=ix.enc)
    assert x.search("расписание деплоя")["results"][0]["id"] == "b"
    assert x.add([{"id": "new", "text": "Урок: перед пересборкой индекса остановить сервер памяти", "meta": {"k": 1}},
                  {"id": "blank", "text": "   "}]) == ["new"]                       # empty text skipped
    assert x.search("что сделать перед пересборкой индекса")["results"][0]["id"] == "new"  # cached rankings dropped
    assert x.get("new")["meta"] == {"k": 1} and x.get("blank") is None
    x.add([{"id": "new", "text": "Урок: кофе варить в турке"}])                  # upsert
    assert len(x) == 4 and "турке" in x.get("new")["text"]
    assert x.remove(["b", "nope"]) == ["b"] and x.get("b") is None
    assert "b" not in [r["id"] for r in x.search("deploy schedule")["results"]]
    fresh = Index([RECS[0], RECS[2], {"id": "new", "text": "Урок: кофе варить в турке"}], encoder=ix.enc)
    q = "кофе турка оператор"
    assert np.array_equal(x.bm.scores(["кофе"]), fresh.bm.scores(["кофе"]))   # BM25 of a grown index = fresh build
    assert [r["id"] for r in x.search(q)["results"]] == [r["id"] for r in fresh.search(q)["results"]]
    t, err = MemoryTools(x, writable=True).call("memory_remember", {"text": "Урок: релиз только после дампа базы данных."})
    assert not err and x.search("дамп базы перед релизом")["results"][0]["id"] == t.split()[-1]


def test_page_and_query_id_guards(ix):
    with pytest.raises(ValueError):
        ix.search("кофе", page=0)
    with pytest.raises(ValueError):
        ix.search("кофе", page="2")
    a = ix.search("заметка номер 3", query_id="same"); b = ix.search("Deploy schedule", query_id="same")
    assert b["results"][0]["id"] == "b" and a["results"][0]["id"] != "b"   # another query under a reused id is ranked anew


def test_log_sink_private_and_threshold_file(ix):
    import warnings
    got = []
    x = Index(RECS[:3], encoder=ix.enc, log=got.append, log_query_text=False)
    x.search("кофе")
    assert got and got[0]["query"] is None and got[0]["results"]
    saved = dict(ix.enc.meta)
    ix.enc.meta.update({"abstain_below": 0.5, "abstain_file": "other.onnx"})
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            assert Index(RECS[:3], encoder=ix.enc).abstain_below is None and w
        ix.enc.meta["abstain_file"] = ix.enc.file
        assert Index(RECS[:3], encoder=ix.enc).abstain_below == 0.5
    finally:
        ix.enc.meta.clear(); ix.enc.meta.update(saved)


def test_memory_store_ranks_like_index_and_reopens(tmp_path, ix):
    from bitskitten.search import Memory
    qs = ("УЗИ сердца путает", "когда деплой", "настройка группы рассылки", "TICKET-245")
    rank = lambda r: [(x["id"], x["dense"], x["bm25"], x["text"]) for x in r["results"]]
    with Memory(str(tmp_path / "m.db"), model_dir=MODEL) as m:
        m.add(RECS)
        got = [rank(m.search(q, p)) for q in qs for p in (1, 2)]
        assert got == [rank(ix.search(q, p)) for q in qs for p in (1, 2)]
        assert m.search("TICKET-245")["abstain"] == ix.search("TICKET-245")["abstain"]
    with Memory(str(tmp_path / "m.db"), model_dir=MODEL) as m2:
        assert [rank(m2.search(q, p)) for q in qs for p in (1, 2)] == got
