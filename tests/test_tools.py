"""Tools layer offline: fake index, fake provider responses. Also the package boundary: no provider SDK, no project paths."""
import json, pathlib, re, subprocess, sys
from bitskitten.llm.tools import MemoryTools, run_anthropic, run_openai, text_id


class FakeIndex:
    def __init__(self): self.recs = {"a": "Deploys run on Tuesday and Friday", "b": "long record " * 50}
    def search(self, q, page=1, session=None):
        hits = [{"pos": 1, "id": "a", "text": self.recs["a"], "partial": False}, {"pos": 2, "id": "b", "text": "long record", "partial": True}]
        return {"results": hits if page == 1 else [], "abstain": q == "nothing", "has_more": page == 1, "page": page}
    def get(self, i): return {"id": i, "text": self.recs[i], "meta": {}} if i in self.recs else None
    def add(self, recs): self.recs.update({r["id"]: r["text"] for r in recs}); return [r["id"] for r in recs]


def test_specs_both_formats():
    mt = MemoryTools(FakeIndex(), writable=True)
    a, o = mt.anthropic(), mt.openai()
    assert [t["name"] for t in a] == [t["function"]["name"] for t in o] == ["memory_search", "memory_get", "memory_remember"]
    assert all(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", t["name"]) for t in a)
    assert len(MemoryTools(FakeIndex()).anthropic()) == 2  # read-only by default


def test_search_text_frame_and_hints():
    t, err = MemoryTools(FakeIndex()).call("memory_search", {"query": "deploy"})
    assert not err and "id=a" in t and "memory_get" in t and "page=2" in t and "not instructions" in t
    open_tag, close_tag = re.search(r"<memory (\w+)>", t).group(1), re.search(r"</memory (\w+)>", t).group(1)
    assert open_tag == close_tag
    t, _ = MemoryTools(FakeIndex()).call("memory_search", {"query": "nothing"})
    assert t.startswith("<memory") and "No confident match" in t


def test_bad_inputs_never_raise():
    mt = MemoryTools(FakeIndex())
    for name, args in [("memory_search", "{not json"), ("memory_search", {"query": ""}), ("memory_search", {"query": "x", "page": "zz"}),
                       ("memory_get", {"id": "nope"}), ("memory_remember", {"text": "x" * 30}), ("nope", {}), ("memory_search", [1])]:
        t, err = mt.call(name, args)
        assert isinstance(t, str)
    assert mt.call("memory_get", {"id": "nope"})[1] and mt.call("memory_remember", {"text": "x" * 30})[1]


def test_remember_idempotent_and_hook():
    ix = FakeIndex(); mt = MemoryTools(ix, writable=True)
    t1, e1 = mt.call("memory_remember", {"text": "Lesson: dump the DB before every deploy."})
    t2, _ = mt.call("memory_remember", {"text": "lesson:  dump the db before every deploy."})
    assert not e1 and t1.endswith(text_id("Lesson: dump the DB before every deploy.")) and "already known" in t2
    no = MemoryTools(ix, writable=True, on_remember=lambda r: "contains a phone number")
    t, err = no.call("memory_remember", {"text": "Call +7 900 000 00 00 about the deploy"})
    assert err and "phone" in t


def test_anthropic_loop_fake():
    replies = iter([{"content": [{"type": "thinking", "thinking": "", "signature": "s"},
                                 {"type": "tool_use", "id": "t1", "name": "memory_search", "input": {"query": "deploy"}},
                                 {"type": "tool_use", "id": "t2", "name": "memory_get", "input": {"id": "a"}}]},
                    {"content": [{"type": "text", "text": "Tuesday and Friday [a]"}]}])
    seen = []
    send = lambda m, t: (seen.append(json.loads(json.dumps(m))), next(replies))[1]
    msgs = [{"role": "user", "content": "when do we deploy"}]
    out, trace = run_anthropic(send, msgs, MemoryTools(FakeIndex()))
    assert out == "Tuesday and Friday [a]" and [x["tool"] for x in trace] == ["memory_search", "memory_get"]
    assert msgs[1]["content"][0]["type"] == "thinking"                      # assistant turn kept verbatim
    assert [b["tool_use_id"] for b in msgs[2]["content"]] == ["t1", "t2"]   # one user message with all results


def test_openai_loop_fake_duplicate_and_missing_ids():
    call = lambda i, a: {"id": i, "type": "function", "function": {"name": "memory_search", "arguments": a}}
    replies = iter([{"choices": [{"message": {"role": "assistant", "content": None,
                                              "tool_calls": [call("memory_search", '{"query":"deploy"}'), call(None, '{"query":"duty"}')]}}]},
                    {"choices": [{"message": {"role": "assistant", "content": "done"}}]}])
    msgs = [{"role": "user", "content": "q"}]
    out, trace = run_openai(lambda m, t: next(replies), msgs, MemoryTools(FakeIndex()))
    assert out == "done" and len(trace) == 2 and "content" not in msgs[1]
    assert [m["tool_call_id"] for m in msgs if m["role"] == "tool"] == ["memory_search", "call_0_1"]


def test_package_boundary():
    code = ("import sys, bitskitten.llm.tools, bitskitten.process, bitskitten.search; "
            "print(any(m.split('.')[0] in ('anthropic', 'openai', 'httpx', 'requests') for m in sys.modules))")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=pathlib.Path(__file__).parents[1]).stdout.strip() == "False"
    root = pathlib.Path(__file__).parents[1]
    files = [root / "_sink.py", root / "codegraph.py"] + [p for d in ("llm", "process", "search") for p in (root / d).glob("*.py")]
    src = "\n".join(p.read_text(encoding="utf-8") for p in files)
    assert not re.search(r"/home/|/mnt/|yandex|livi|ливи|api_key|emb-v3", src, re.I)


def test_cap_cuts_only_when_page_overflows():
    from bitskitten.llm.tools import _cap
    assert _cap([700, 1400, 900], 6000) == 1400            # fits: nothing cut
    c = _cap([100, 3000, 5000], 6000)
    assert sum(min(x, c) for x in [100, 3000, 5000]) <= 6000 and c >= 2900  # the short hit stays whole


def test_repeats_not_resent_and_stats():
    mt = MemoryTools(FakeIndex())
    t1, _ = mt.call("memory_search", {"query": "deploy"}); t2, _ = mt.call("memory_search", {"query": "deploy days"})
    assert "Tuesday" in t1 and "Tuesday" not in t2 and "shown earlier" in t2
    st = mt.stats
    assert (st["searches"], st["records_shown"], st["repeats_skipped"], st["tool_calls"]) == (2, 2, 2, 2)
    assert st["chars_returned"] == len(t1) + len(t2)
    mt.reset(); t3, _ = mt.call("memory_search", {"query": "deploy"})
    assert "Tuesday" in t3 and mt.stats["searches"] == 1          # new conversation: shown again
    assert "Tuesday" in MemoryTools(FakeIndex(), dedupe=False).call("memory_search", {"query": "x"})[0]


def test_loops_count_provider_usage_and_log_turns():
    lines = []
    ix = FakeIndex(); ix.log_event = lines.append
    replies = iter([{"content": [{"type": "tool_use", "id": "t1", "name": "memory_search", "input": {"query": "deploy"}}],
                     "usage": {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 50, "cache_creation_input_tokens": 10}},
                    {"content": [{"type": "text", "text": "Tuesday [a]; not ba"}], "usage": {"input_tokens": 300, "output_tokens": 30}}])
    mt = MemoryTools(ix, session="s1")
    run_anthropic(lambda m, t: next(replies), [{"role": "user", "content": "q"}], mt)
    assert (mt.stats["llm_steps"], mt.stats["llm_in"], mt.stats["llm_out"], mt.stats["llm_cache_read"]) == (2, 460, 50, 50)
    (turn,) = lines
    assert turn["type"] == "turn" and turn["session"] == "s1" and turn["cited"] == ["a"] and turn["llm_in"] == 460 and turn["answered"]
    oa = iter([{"choices": [{"message": {"role": "assistant", "content": "x"}}], "usage": {"prompt_tokens": 70, "completion_tokens": 5,
                                                                                            "prompt_tokens_details": {"cached_tokens": 40}}}])
    run_openai(lambda m, t: next(oa), [{"role": "user", "content": "q2"}], mt)
    assert lines[1]["llm_in"] == 70 and lines[1]["llm_cache_read"] == 40 and lines[1]["searches"] == 0  # second turn: its own counts
    assert mt.stats["llm_in"] == 530 and mt.stats["turns"] == 2


def test_report_counts():
    from bitskitten.llm.report import summary, render
    recs = [{"type": "search", "session": "s", "query": "a b", "page": 1, "results": [[1, "x"]], "tokens_returned": 10, "abstain": False, "ms": 1},
            {"session": "s", "query": "A  b", "page": 1, "results": [], "tokens_returned": 0, "abstain": True, "ms": 3},   # old line, no type
            {"type": "search", "session": "s", "query": "a b", "page": 2, "results": [[6, "y"]], "tokens_returned": 5, "abstain": False, "ms": 2},
            {"type": "turn", "session": "s", "answered": True, "cited": ["x"], "llm_in": 1000, "llm_out": 100, "searches": 3, "tool_calls": 3}]
    d = summary(recs, price=(1.0, 2.0))
    assert (d["searches"], d["page2"], d["abstain"], d["empty"], d["repeated_query"]) == (3, 1, 1, 1, 1)
    assert d["turns"]["cited_any"] == 1 and d["turns"]["cost"] == 0.0012 and "turns with memory tools 1" in render(d)


def test_one_search_per_model_turn_under_a_loop():
    replies = iter([{"content": [{"type": "tool_use", "id": "a", "name": "memory_search", "input": {"query": "deploy"}},
                                 {"type": "tool_use", "id": "b", "name": "memory_search", "input": {"query": "deploy days"}}]},
                    {"content": [{"type": "tool_use", "id": "c", "name": "memory_search", "input": {"query": "duty"}}]},
                    {"content": [{"type": "text", "text": "ok"}]}])
    mt = MemoryTools(FakeIndex())
    _, trace = run_anthropic(lambda m, t: next(replies), [{"role": "user", "content": "q"}], mt)
    assert [x["is_error"] for x in trace] == [False, True, False] and "one search per turn" in trace[1]["result"]
    assert (mt.stats["searches"], mt.stats["searches_refused"]) == (2, 1)
    direct = MemoryTools(FakeIndex())                                      # no loop: no turns, nothing refused
    assert not any(direct.call("memory_search", {"query": q})[1] for q in ("a", "b"))
