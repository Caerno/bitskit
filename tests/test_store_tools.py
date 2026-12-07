"""Memory.records / count / similar and the tools of a store (MemoryTools(rights=), FactTools), on the fake encoder."""
import re
import pytest
from bitskitten.facts import Facts
from bitskitten.llm import FactTools, MemoryTools
from bitskitten.search import Index, Memory
from test_memory_store import Fake

R = [{"id": "d1", "text": "Deploys run on Tuesday and Friday after the review", "scope": "ops", "kind": "decisions", "happened_at": "2026-01-02"},
     {"id": "d2", "text": "Deploy rollbacks need the release manager", "scope": "ops", "kind": "bugs", "happened_at": "2026-03-05"},
     {"id": "d3", "text": "Vacation requests go to HR two weeks ahead", "scope": "hr", "kind": "decisions", "happened_at": "2026-02-01",
      "author": "ann", "meta": {"team": "people"}}]


@pytest.fixture
def mem(tmp_path):
    with Memory(str(tmp_path / "m.db"), encoder=Fake(), depth=15) as m:
        m.add(R)
        yield m


def tools(mem, rights=("read", "write", "delete"), **kw):
    return MemoryTools(mem, rights=rights, dedupe=False, **kw)


def ids(text):
    return re.findall(r"id=([\w-]+)", text)


def test_records_and_count(mem):
    assert [r["id"] for r in mem.records()] == ["d2", "d3", "d1"]
    assert [r["id"] for r in mem.records({"scope": "ops"}, limit=1)] == ["d2"]
    mem.set_status("d2", "archived")
    assert [r["id"] for r in mem.records()] == ["d3", "d1"] and len(mem.records(status=None)) == 3
    assert mem.count() == 2 and mem.count(status=None) == 3
    assert mem.count(by="scope", status=None) == {"ops": 2, "hr": 1}
    assert mem.count(by=("scope", "kind")) == {("ops", "decisions"): 1, ("hr", "decisions"): 1}
    assert mem.count(by="team") == {"people": 1, None: 1}
    assert mem.count(where={"scope": "nowhere"}) == 0


def test_similar(mem, tmp_path):
    text = "Deploys run on Tuesday and Friday after the review"
    near = mem.similar(text)
    assert near[0]["id"] == "d1" and near[0]["copy"] and near[0]["overlap"] == 1.0 and near[0]["similarity"] > 0.999
    assert len(near) == 3 and [r["copy"] for r in near[1:]] == [False, False]
    assert mem.similar(text, where={"scope": "hr"})[0]["id"] == "d3"
    assert mem.similar("") == [] and mem.similar("!!!") == []
    with Memory(str(tmp_path / "empty.db"), encoder=Fake()) as empty:
        assert empty.similar("anything") == [] and empty.records() == [] and empty.count(by="scope") == {}


def test_similarity_is_that_of_the_weakest_chunk(tmp_path):
    class Small(Fake):
        maxlen = 12  # words per chunk
    first = "alpha beta gamma delta epsilon zeta eta theta iota"
    both = first + "\n\n" + "refunds arrive within ten days of the request being filed"
    with Memory(str(tmp_path / "c.db"), encoder=Small()) as m:
        m.add([{"id": "short", "text": first}])
        assert m.similar(first)[0]["similarity"] > 0.999
        assert m.similar(both)[0]["similarity"] < 0.9 and not m.similar(both)[0]["copy"]  # it says more than the record does


STORED = ("The nightly backup of the billing database runs at 02:00 and keeps 14 copies. Do not delete the old copies by hand. "
          "The job reads config_prod.yaml; the lag alert fires when it is < 200 ms and the clock is -3 hours off, default is []. "
          "Отчёт о сбое на тестовой базе «оплаты» ещё не готов.")


@pytest.mark.parametrize("text", [
    STORED,
    STORED.upper(),
    STORED.replace("ё", "е").replace("«", '"').replace("»", '"'),
    STORED.rstrip("."),
    "  " + STORED.replace(". ", ".\n"),
])
def test_a_copy_is_the_whole_record(tmp_path, text):
    with Memory(str(tmp_path / "n.db"), encoder=Fake()) as m:
        m.add([{"id": "base", "text": STORED}])
        assert m.similar(text, top=1)[0]["copy"]


@pytest.mark.parametrize("old, new", [
    ("14 copies", "30 copies"), ("config_prod.yaml", "config_dev.yaml"), ("тестовой", "боевой"), ("Do not delete", "Do delete"),
    ("< 200 ms", "> 200 ms"), ("-3 hours", "+3 hours"), ("[]", "{}"), ("config_prod.yaml;", "config_prod.yaml,"),
    ("by hand. The job", "by hand? The job"), (" Do not delete the old copies by hand.", ""),
    (STORED[:STORED.index("Do not")], ""),
])
def test_anything_less_or_other_is_not_a_copy(tmp_path, old, new):
    assert old in STORED
    with Memory(str(tmp_path / "n.db"), encoder=Fake()) as m:
        m.add([{"id": "base", "text": STORED}])
        assert not m.similar(STORED.replace(old, new), top=1)[0]["copy"]


def test_a_marked_record_is_a_record_like_any_other(mem):
    mem.add([{"id": "m1", "text": "Deploys run on Tuesday and Friday after the review, says the wiki", "scope": "ops",
              "meta": {"dup_of": "d1", "dup_overlap": 0.9}}])
    mt = tools(mem)
    found = mt.call("memory_search", {"query": "Deploys on Tuesday, says the wiki"})[0]
    assert "id=m1" in found and 'close to d1 (compare: a number or "not" may differ)' in found
    got = mt.call("memory_get", {"id": "m1"})[0]
    assert "says the wiki" in got and 'close to d1 (compare: a number or "not" may differ)' in got
    assert 'close to d1 (compare: a number or "not" may differ)' in mt.call("memory_recent", {"scope": "ops"})[0]


def test_a_known_text_that_supersedes_replaces(mem):
    mt = tools(mem)
    first = mt.call("memory_remember", {"text": "Releases are frozen in the last week of December", "scope": "ops"})[0].split()[-1]
    other = mt.call("memory_remember", {"text": "Releases are never frozen, ship at any time", "scope": "ops"})[0].split()[-1]
    text, err = mt.call("memory_remember", {"text": "Releases are frozen in the last week of December", "scope": "ops", "supersedes": other})
    assert not err and mem.get(other)["status"] == "superseded" and mem.get(other)["superseded_by"] == first
    assert mem.get(first)["status"] == "active" and mem.count(status=None) == 5


def test_rights_decide_the_tools(mem):
    read = tools(mem, rights="read")
    assert read.names == ["memory_search", "memory_get", "memory_recent", "memory_overview", "memory_check_duplicate"]
    assert [t["name"] for t in read.anthropic()] == read.names
    text, err = read.call("memory_forget", {"id": "d1"})
    assert err and "unknown tool" in text and mem.get("d1") is not None
    assert "memory_forget" not in tools(mem, rights=("read", "write")).names
    full = tools(mem)
    assert full.call("memory_forget", {"id": "d1"}) == ("deleted d1", False) and mem.get("d1") is None
    assert full.call("memory_forget", {"id": "d1"})[1]
    with pytest.raises(ValueError):
        tools(mem, rights="admin")
    with pytest.raises(ValueError, match="needs a store"):
        MemoryTools(Index([], encoder=Fake()), rights="read")


def test_search_filters_and_limit(mem):
    mt = tools(mem)
    text, err = mt.call("memory_search", {"query": "when do we deploy", "scope": "ops"})
    assert not err and set(ids(text)) == {"d1", "d2"} and "· ops/decisions, 2026-01-02" in text
    assert ids(mt.call("memory_search", {"query": "when do we deploy", "kind": "bugs"})[0]) == ["d2"]
    assert ids(mt.call("memory_search", {"query": "deploy", "scope": "nowhere"})[0]) == []
    mem.add([{"id": f"n{i}", "text": f"Deploy note number {i} about the staging server", "scope": "ops"} for i in range(20)])
    five = ids(mt.call("memory_search", {"query": "deploy note"})[0])
    twelve = ids(mt.call("memory_search", {"query": "deploy note", "limit": 12})[0])
    assert len(five) == 5 and len(twelve) == 12 and twelve[:5] == five and len(set(twelve)) == 12
    assert len(ids(mt.call("memory_search", {"query": "deploy note", "limit": 99})[0])) == 15  # the store's depth
    assert len(ids(mt.call("memory_search", {"query": "deploy note", "limit": 2})[0])) == 2
    page3 = mt.call("memory_search", {"query": "deploy note", "page": 3})[0]
    assert ids(page3) == ids(mt.call("memory_search", {"query": "deploy note", "limit": 15})[0])[10:]


def test_remember_with_fields_limits_and_duplicates(mem):
    mt = tools(mem, max_chars=200)
    text, err = mt.call("memory_remember", {"text": "Backups are copied to another region daily", "scope": "ops", "kind": "findings",
                                            "keys": ["BUG-7"], "author": "bot"})
    rid = text.split()[-1]
    rec = mem.get(rid)
    assert not err and (rec["scope"], rec["kind"], rec["author"], rec["keys"]) == ("ops", "findings", "bot", ["bug-7"])
    assert "keys: bug-7" in mt.call("memory_get", {"id": rid})[0]
    again = mt.call("memory_remember", {"text": "Backups are copied to another region daily", "scope": "ops"})
    assert again == (f"already known, kept as {rid}", False)
    copy = mt.call("memory_remember", {"text": "Backups are copied to another region daily.", "scope": "ops", "keys": ["BUG-9"]})
    assert copy == (f"already known, kept as {rid}", False) and mem.count() == 4 and mem.get(rid)["keys"] == ["bug-7", "bug-9"]
    text, err = mt.call("memory_remember", {"text": "Backups are copied to another region daily.", "scope": "ops", "supersedes": rid})
    assert not err and mem.get(rid)["status"] == "superseded" and mem.get(rid)["superseded_by"] == text.split()[-1]
    text, err = mt.call("memory_remember", {"text": "word " * 60})
    assert err and "limit is 200" in text
    assert mt.call("memory_remember", {"text": "A new fact about nothing in particular", "supersedes": "ghost"})[1]


def test_the_same_text_in_another_scope_is_another_record(mem):
    mt = tools(mem)
    text = "The staging database is reset every night"
    a = mt.call("memory_remember", {"text": text, "scope": "ops"})[0]
    b = mt.call("memory_remember", {"text": text, "scope": "hr"})[0]
    assert a.startswith("saved") and b.startswith("saved") and a.split()[-1] != b.split()[-1]


def test_on_remember_may_refuse(mem):
    mt = tools(mem, on_remember=lambda rec: None if rec["scope"] == "ops" else f"no scope {rec['scope']}")
    assert mt.call("memory_remember", {"text": "A fact long enough to be saved here", "scope": "x"}) == ("error: not saved: no scope x", True)
    assert not mt.call("memory_remember", {"text": "A fact long enough to be saved here", "scope": "ops"})[1]


def test_recent_overview_duplicate_status(mem):
    mt = tools(mem)
    assert ids(mt.call("memory_recent", {"scope": "ops"})[0]) == ["d2", "d1"]
    assert ids(mt.call("memory_recent", {"author": "ann", "limit": 5})[0]) == ["d3"]
    assert mt.call("memory_recent", {"kind": "diary"}) == ("No records.", False)
    over = mt.call("memory_overview", {})[0]
    assert "3 records in 2 scopes" in over and "ops 2, hr 1" in over and "decisions 2, bugs 1" in over
    assert "scope ops: 2 records" in mt.call("memory_overview", {"scope": "ops"})[0]
    said = mt.call("memory_check_duplicate", {"text": "Vacation requests go to HR two weeks ahead."})[0]
    assert "1 near duplicate" in said and "id=d3 (the same text)" in said
    close = mt.call("memory_check_duplicate", {"text": "Vacation requests go to HR three weeks ahead"})[0]
    assert "No near duplicate" in close and ids(close)[0] == "d3"  # the record being corrected stays in sight
    assert mt.call("memory_set_status", {"id": "d2", "status": "archived"}) == ("d2: status is now archived", False)
    assert ids(mt.call("memory_recent", {"scope": "ops"})[0]) == ["d1"]
    assert mt.call("memory_set_status", {"id": "ghost", "status": "active"})[1]
    assert mt.call("memory_set_status", {"id": "d1", "status": "gone"})[1]


def test_fact_tools(tmp_path):
    with Facts(str(tmp_path / "f.db")) as facts:
        read, both = FactTools(facts), FactTools(facts, rights=("read", "write"))
        assert read.names == ["fact_query", "fact_timeline", "fact_stats"]
        assert read.call("fact_add", {"subject": "a", "predicate": "p", "object": "b"})[1] and len(facts) == 0
        assert not both.call("fact_add", {"subject": "a", "predicate": "p", "object": "b", "valid_from": "2026-01-01", "source": "d1"})[1]
        text = read.call("fact_query", {"entity": "a"})[0]
        assert "a -> p -> b  [2026-01-01 .. now]  (d1)" in text
        assert both.call("fact_invalidate", {"subject": "a", "predicate": "p", "object": "b", "ended": "2026-02-01"}) == ("closed 1 fact(s)", False)
        assert both.call("fact_invalidate", {"subject": "a", "predicate": "p", "object": "b"})[1]
        assert "no facts" in read.call("fact_query", {"entity": "a", "as_of": "2026-03-01"})[0]
        assert "2026-02-01" in read.call("fact_query", {"entity": "b", "as_of": "2026-01-15"})[0]
        assert "1 facts (0 current, 1 expired)" in read.call("fact_stats", {})[0]
        assert "all: 1 facts" in read.call("fact_timeline", {})[0]
        assert read.call("fact_query", {})[1]


# found by review: each failed before its fix ------------------------------------------------------------------------------
def test_without_rights_the_page_hint_is_unchanged():
    ix = Index([{"id": f"n{i}", "text": f"Deploy note number {i} about the staging server"} for i in range(20)], encoder=Fake(), depth=15)
    assert "More: same query with page=2." in MemoryTools(ix, dedupe=False).call("memory_search", {"query": "deploy note", "page": 2})[0]


def test_unknown_arguments_are_refused_with_rights_only(mem):
    text, err = tools(mem).call("memory_search", {"query": "deploy", "wing": "ops"})
    assert err and "unknown argument(s) wing" in text and "scope" in text
    assert tools(mem).call("memory_remember", {"text": "A fact long enough to be saved here", "room": "bugs"})[1] and mem.count() == 3
    assert not MemoryTools(mem).call("memory_search", {"query": "deploy", "wing": "ops"})[1]


def test_limit_starts_at_the_asked_page(mem):
    mem.add([{"id": f"n{i}", "text": f"Deploy note number {i} about the staging server"} for i in range(20)])
    mt = tools(mem)
    all15 = ids(mt.call("memory_search", {"query": "deploy note", "limit": 15})[0])
    assert ids(mt.call("memory_search", {"query": "deploy note", "limit": 5, "page": 2})[0]) == all15[5:10]


def test_a_long_record_is_read_whole_in_a_store(mem):
    mt = tools(mem, max_chars=20000)
    text = "start " + "word " * 3800 + "THE END"
    rid = mt.call("memory_remember", {"text": text})[0].split()[-1]
    assert "THE END" in mt.call("memory_get", {"id": rid})[0]


def test_saving_a_hidden_record_again(mem):
    mt = tools(mem)
    a_text, b_text = "The release train leaves on Monday morning", "The release train leaves on Friday evening"
    a = mt.call("memory_remember", {"text": a_text})[0].split()[-1]
    b = mt.call("memory_remember", {"text": b_text, "supersedes": a})[0].split()[-1]
    text, err = mt.call("memory_remember", {"text": a_text})
    assert err and "is superseded by " + b in text and mem.get(a)["status"] == "superseded"
    assert mt.call("memory_remember", {"text": a_text, "supersedes": b}) == (f"saved as {a}", False)
    assert (mem.get(a)["status"], mem.get(a)["superseded_by"], mem.get(b)["status"]) == ("active", None, "superseded")


def test_a_duplicate_of_another_scope_is_not_a_duplicate(mem):
    mt = tools(mem)
    assert not mt.call("memory_remember", {"text": "Vacation requests go to HR two weeks ahead", "scope": "ops"})[1] and mem.count() == 4


def test_count_by_any_field(mem):
    assert sum(mem.count(by="recorded_at").values()) == 3 and None not in mem.count(by="recorded_at")
    mem.add([{"id": "t", "text": "A record with a list in meta", "meta": {"tags": ["a", "b"]}}])
    assert mem.count(by="tags") == {'["a", "b"]': 1, None: 3}


def test_fact_dates_and_ended_periods(tmp_path):
    with Facts(str(tmp_path / "f.db")) as facts:
        both = FactTools(facts, rights=("read", "write"))
        a = {"subject": "a", "predicate": "p", "object": "b"}
        both.call("fact_add", {**a, "valid_from": "2024-01-01"})
        assert "recorded" in both.call("fact_add", {**a, "valid_from": "2010-01-01", "valid_to": "2012-01-01"})[0]
        assert len(facts) == 2 and [f["valid_from"] for f in facts.query("a", as_of="2011-01-01")] == ["2010-01-01"]
        assert "already holds" in both.call("fact_add", a)[0] and len(facts) == 2
        for bad in ({"ended": "yesterday"}, {"ended": "2026-3-1"}, {"ended": "2020-01-01"}):
            assert both.call("fact_invalidate", {**a, **bad})[1], bad
        assert facts.current("a", "p", "b")
        assert both.call("fact_add", {**a, "object": "c", "valid_from": "2026-3-1"})[1]
        assert both.call("fact_query", {"entity": "a", "as_of": "now"})[1]
        assert both.call("fact_add", {**a, "since": "2026-01-01"})[1]
        assert facts.add("x", "p", "y", valid_from="2026-01", valid_to="2026-01-15")


def test_a_cut_timeline_says_so(tmp_path):
    with Facts(str(tmp_path / "f.db")) as facts:
        with facts.transaction():
            for i in range(105):
                facts.add(f"s{i}", "p", "o", valid_from="2026-01-01")
        ft = FactTools(facts)
        assert "the first 100 of 105" in ft.call("fact_timeline", {})[0]
        assert "105" not in ft.call("fact_timeline", {"entity": "s1"})[0]



@pytest.mark.parametrize("status", ["active", "archived"])
def test_a_known_text_that_supersedes_keeps_its_fields(mem, status):
    mt = tools(mem)
    first = mt.call("memory_remember", {"text": "Releases are frozen in the last week of December", "scope": "ops", "kind": "decisions",
                                        "author": "ann", "keys": ["REL-1"]})[0].split()[-1]
    if status == "archived": mem.set_status(first, "archived")
    text, err = mt.call("memory_remember", {"text": "Releases are frozen in the last week of December", "scope": "ops", "supersedes": "d2",
                                            "keys": ["REL-2"]})
    rec = mem.get(first)
    assert not err and (rec["kind"], rec["author"], rec["keys"], rec["status"]) == ("decisions", "ann", ["rel-1", "rel-2"], "active")
    assert mem.get("d2")["superseded_by"] == first


def test_a_key_given_as_a_string_is_one_key(mem):
    mt = tools(mem)
    first = mt.call("memory_remember", {"text": "Releases are frozen in the last week of December", "scope": "ops"})[0].split()[-1]
    mt.call("memory_remember", {"text": "Releases are frozen in the last week of December", "scope": "ops", "supersedes": "d2", "keys": "REL-22"})
    assert mem.get(first)["keys"] == ["rel-22"]


def test_a_known_text_gets_the_new_keys(mem):
    mt = tools(mem)
    first = mt.call("memory_remember", {"text": "Releases are frozen in the last week of December", "scope": "ops"})[0].split()[-1]
    again = mt.call("memory_remember", {"text": "Releases are frozen in the last week of December", "scope": "ops", "keys": ["REL-1"]})
    assert again == (f"already known, kept as {first}", False) and mem.get(first)["keys"] == ["rel-1"] and mem.count(status=None) == 4


@pytest.mark.parametrize("status", ["archived", "superseded", "check"])
def test_a_copy_of_a_record_that_is_there_adds_none(mem, status):
    mem.add([{"id": "st", "text": "The gateway has two nodes behind one address", "scope": "ops", "kind": "state", "status": status}])
    text, err = tools(mem).call("memory_remember", {"text": "The gateway has two nodes behind one address.", "scope": "ops"})
    assert mem.count(status=None) == 4 and err == (status != "check") and "st" in text


def test_a_custom_id_that_collides_loses_nothing(mem):
    mt = tools(mem, new_id=lambda t: "note-" + t.split()[0].lower())
    a = mt.call("memory_remember", {"text": "Releases are frozen in December", "scope": "ops"})[0].split()[-1]
    b = mt.call("memory_remember", {"text": "Releases are announced on Monday", "scope": "ops"})[0].split()[-1]
    assert a != b and mem.get(a)["text"] != mem.get(b)["text"]
    assert mt.call("memory_remember", {"text": "Releases are announced on Monday", "scope": "ops"}) == (f"already known, kept as {b}", False)


def test_rights_need_a_whole_store():
    class Half:
        records = []
    with pytest.raises(ValueError):
        MemoryTools(Half(), rights="read")


def test_a_decomposed_copy_is_a_copy(mem):
    import unicodedata
    mem.add([{"id": "nfc", "text": "Йод и ёлка лежат на складе номер два", "scope": "ops"}])
    assert mem.similar(unicodedata.normalize("NFD", "Йод и ёлка лежат на складе номер два"))[0]["copy"]


def test_a_timeline_of_nothing(tmp_path):
    with Facts(str(tmp_path / "f.db")) as facts:
        facts.add("a", "b", "c")
        assert facts.timeline(limit=0) == [] and len(facts.timeline()) == 1
