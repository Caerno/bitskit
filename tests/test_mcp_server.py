"""The MCP server: registry, queue, process tools; the protocol itself where the MCP SDK is installed, and the whole
server over stdio where a model is there too (BITSKITTEN_MODEL)."""
import asyncio, json, os, re, subprocess, sys
import pytest
from bitskitten import mcp_server
from bitskitten.facts import Facts
from bitskitten.llm import FactTools, MemoryTools
from bitskitten.process import Toolbox, examples_dir, load
from bitskitten.search import Memory
from test_memory_store import Fake

REG = {"rooms": ["decisions", "bugs"], "wings": {"ops": {"aliases": ["operations"], "rooms": ["deploys"]}, "hr": {}}}


@pytest.fixture
def mem(tmp_path):
    with Memory(str(tmp_path / "m.db"), encoder=Fake()) as m:
        yield m


@pytest.fixture
def registry(tmp_path):
    path = tmp_path / "reg.json"; path.write_text(json.dumps(REG), encoding="utf-8")
    return str(path)


def test_registry(registry):
    check = mcp_server.registry_check(registry)
    ok = lambda scope, kind: check({"scope": scope, "kind": kind})
    assert ok("ops", "bugs") is None and ok("ops", "deploys") is None and ok("hr", "diary") is None
    assert "old name of scope 'ops'" in ok("operations", "bugs")
    assert "Close names: ops" in ok("opps", "bugs") and "no scope 'zzz'" in ok("zzz", "bugs")
    assert "kinds: decisions, bugs" in ok("hr", "deploys")
    assert "give scope and kind" in ok(None, "note")


def put(queue, name, args, queued_at="2026-12-01T10:00:00"):
    (queue / name).write_text(args if isinstance(args, str) else json.dumps({"tool": "add", "args": args, "queued_at": queued_at}),
                              encoding="utf-8")


def test_drain(tmp_path, mem, registry):
    q = tmp_path / "queue"; q.mkdir()
    check = mcp_server.registry_check(registry)
    put(q, "1.json", {"wing": "ops", "room": "bugs", "content": "The deploy job fails when the cache is cold", "added_by": "bot"})
    put(q, "2.json", {"wing": "nope", "room": "bugs", "content": "A record for a scope nobody registered"})
    put(q, "3.json", "{broken")
    put(q, "4.json", {"wing": "ops", "room": "bugs", "content": "The deploy job fails when the cache is cold."})
    put(q, ".tmp-5.json", "half written")
    assert mcp_server.drain(str(q), mem, check, duplicate_at=0.9) == {"stored": 2, "known": 0, "rejected": 2}
    rec = mem.get("q-1")
    assert (rec["scope"], rec["kind"], rec["author"], rec["happened_at"]) == ("ops", "bugs", "bot", mcp_server.utc("2026-12-01T10:00:00"))
    assert mem.get("q-4")["meta"] == {"dup_of": "q-1", "dup_overlap": 1.0}  # marked, not dropped
    assert mcp_server.pending(str(q)) == [] and (q / ".tmp-5.json").exists()
    assert "no scope 'nope'" in (q / "rejected" / "2.json.why").read_text(encoding="utf-8")
    assert json.loads((q / "rejected" / "2.json").read_text(encoding="utf-8"))["args"]["content"].startswith("A record")
    assert (q / "rejected" / "3.json").read_text(encoding="utf-8") == "{broken"
    put(q, "1.json", {"wing": "ops", "room": "bugs", "content": "The deploy job fails when the cache is cold"})
    assert mcp_server.drain(str(q), mem, check) == {"stored": 0, "known": 1, "rejected": 0} and mem.count() == 2
    assert mcp_server.drain(str(tmp_path / "no-such-folder"), mem) == {"stored": 0, "known": 0, "rejected": 0}


def test_a_failing_store_keeps_the_file(tmp_path, mem, monkeypatch):
    q = tmp_path / "queue"; q.mkdir()
    put(q, "1.json", {"wing": "ops", "room": "bugs", "content": "Something worth keeping for later"})
    def boom(records): raise OSError("disk full")
    monkeypatch.setattr(mem, "add", boom)
    with pytest.raises(OSError):
        mcp_server.drain(str(q), mem)
    assert mcp_server.pending(str(q)) == ["1.json"]


def start(desk, **args):
    text, err = desk.call("process_start", args)
    assert not err, text
    return re.match(r"run (\S+)", text).group(1), text


def test_process_desk_walks_an_example(tmp_path):
    defs = load(os.path.join(examples_dir(), "answer-from-memory.bpmn"))
    runs = str(tmp_path / "runs")
    desk = mcp_server.ProcessDesk(defs, runs)
    run, text = start(desk)
    assert "Understand the question" in text
    assert desk.call("process_complete", {"run": run, "outcome": "no such outcome", "summary": "x"})[1]
    for _ in range(10):
        text, err = mcp_server.ProcessDesk(defs, runs).call("process_status", {"run": run})  # state survives the server
        assert not err
        if "completed" in text: break
        label = re.findall(r'^- "([^"]+)"', text, re.M)[0]
        assert not desk.call("process_complete", {"run": run, "outcome": label, "summary": "done"})[1]
    assert "completed" in text
    assert desk.call("process_status", {"run": "../../etc/passwd"})[1] and desk.call("process_status", {"run": "none-1"})[1]


def box(tmp_path, mem, rights=("read", "write")):
    defs = load(os.path.join(examples_dir(), "answer-from-memory.bpmn"))
    return Toolbox(MemoryTools(mem, rights=rights, dedupe=False), FactTools(Facts(str(tmp_path / "f.db")), rights=rights),
                   mcp_server.ProcessDesk(defs, str(tmp_path / "runs")))


def test_over_the_protocol(tmp_path, mem):
    pytest.importorskip("mcp")
    from mcp.shared.memory import create_connected_server_and_client_session as connect
    server = mcp_server.build(box(tmp_path, mem), overview=lambda: "queue: 0 waiting")

    async def talk():
        async with connect(server) as client:
            names = [t.name for t in (await client.list_tools()).tools]
            assert "memory_remember" in names and "fact_add" in names and "process_start" in names and "memory_forget" not in names
            saved = await client.call_tool("memory_remember", {"text": "Releases go out on Wednesdays now", "scope": "ops"})
            assert not saved.isError and saved.content[0].text.startswith("saved")
            found = await client.call_tool("memory_search", {"query": "when are releases"})
            assert saved.content[0].text.split()[-1] in found.content[0].text
            assert "queue: 0 waiting" in (await client.call_tool("memory_overview", {})).content[0].text
            refused = await client.call_tool("memory_forget", {"id": "x"})
            assert refused.isError and "unknown tool" in refused.content[0].text
            assert "run " in (await client.call_tool("process_start", {})).content[0].text

    asyncio.run(talk())


@pytest.mark.skipif(not os.path.isdir(os.environ.get("BITSKITTEN_MODEL", "")), reason="no model directory (set BITSKITTEN_MODEL)")
def test_the_whole_server_over_stdio(tmp_path):
    pytest.importorskip("mcp")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    q = tmp_path / "queue"; q.mkdir()
    put(q, "1.json", {"wing": "ops", "room": "bugs", "content": "Деплой падает, когда кеш сборки пуст"})
    args = ["-m", "bitskitten.mcp_server", "--db", str(tmp_path / "m.db"), "--model", os.environ["BITSKITTEN_MODEL"],
            "--facts", str(tmp_path / "f.db"), "--queue", str(q), "--drain-every", "0.2", "--rights", "read,write,delete"]

    async def talk():
        async with stdio_client(StdioServerParameters(command=sys.executable, args=args, env=dict(os.environ))) as (r, w):
            async with ClientSession(r, w) as client:
                await client.initialize()
                for _ in range(100):
                    got = (await client.call_tool("memory_search", {"query": "почему падает деплой"})).content[0].text
                    if "q-1" in got: break
                    await asyncio.sleep(0.2)
                assert "q-1" in got and "ops/bugs" in got
                assert "queue: 0 waiting" in (await client.call_tool("memory_overview", {})).content[0].text
                if os.name == "posix":  # one server per store, where there is flock
                    second = subprocess.run([sys.executable, *args], capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
                    assert second.returncode != 0 and "already writes" in second.stderr

    asyncio.run(asyncio.wait_for(talk(), 90))


def test_bad_rights(tmp_path):
    with pytest.raises(SystemExit):
        mcp_server.setup(mcp_server.parser().parse_args(["--db", str(tmp_path / "x.db"), "--rights", "root"]))


def test_help_runs():
    out = subprocess.run([sys.executable, "-m", "bitskitten.mcp_server", "--help"], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and "--queue" in out.stdout


def test_a_second_server_on_one_store_does_not_start(tmp_path):
    pytest.importorskip("fcntl")
    db = str(tmp_path / "m.db")
    held = mcp_server.one_writer(db)
    assert held is not None
    args = [sys.executable, "-m", "bitskitten.mcp_server", "--db", db]
    second = subprocess.run(args, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    assert second.returncode != 0 and f"pid {os.getpid()}) already writes" in second.stderr and "proxy" in second.stderr
    assert not os.path.exists(db)  # it stopped before touching the store
    held.close()
    mcp_server.one_writer(db).close()  # free again once the holder is gone


# found by review: each failed before its fix ------------------------------------------------------------------------------
def test_a_taken_file_name_with_other_content_is_its_own_record(tmp_path, mem):
    q = tmp_path / "queue"; q.mkdir()
    put(q, "1.json", {"wing": "ops", "content": "The first thing worth keeping around"})
    mcp_server.drain(str(q), mem)
    put(q, "1.json", {"wing": "hr", "content": "A second, different thing worth keeping"})
    assert mcp_server.drain(str(q), mem) == {"stored": 1, "known": 0, "rejected": 0} and mem.count() == 2


def test_rejected_files_keep_their_bytes_and_names(tmp_path, mem, registry):
    q = tmp_path / "queue"; q.mkdir()
    check = mcp_server.registry_check(registry)
    cp1251 = '{"args": {"wing": "ops", "content": "запись в старой кодировке"}}'.encode("cp1251")
    for _ in range(2):
        (q / "1.json").write_bytes(cp1251)
        assert mcp_server.drain(str(q), mem, check)["rejected"] == 1
    assert (q / "rejected" / "1.json").read_bytes() == cp1251 == (q / "rejected" / "1~2.json").read_bytes()
    assert "utf-8" in (q / "rejected" / "1.json.why").read_text(encoding="utf-8")
    assert mcp_server.pending(str(q / "rejected")) == ["1.json", "1~2.json"]
    (q / "2.json").write_bytes(b"\xef\xbb\xbf" + json.dumps({"args": {"wing": "ops", "room": "bugs", "content": "Saved with a byte order mark"}}).encode())
    assert mcp_server.drain(str(q), mem, check)["stored"] == 1


def test_a_bad_file_does_not_hold_up_the_rest(tmp_path, mem):
    q = tmp_path / "queue"; q.mkdir()
    put(q, "1.json", {"wing": "ops", "room": ["x"], "content": "A room that is a list, not a word"})
    put(q, "2.json", '{"args": {"wing": "ops", "content": "half a surrogate \\ud83d here"}}')
    put(q, "3.json", "[1, 2]")
    put(q, "4.json", {"wing": "ops", "content": "The good one after three bad ones"})
    assert mcp_server.drain(str(q), mem) == {"stored": 1, "known": 0, "rejected": 3} and mcp_server.pending(str(q)) == []


@pytest.mark.parametrize("broken", ['{"wings": {,}}', None])
def test_a_broken_registry_keeps_the_queue(tmp_path, mem, broken):
    q = tmp_path / "queue"; q.mkdir()
    reg = tmp_path / "reg.json"
    if broken: reg.write_text(broken, encoding="utf-8")
    put(q, "1.json", {"wing": "ops", "content": "Must wait until the registry is readable"})
    with pytest.raises(mcp_server.RegistryError):
        mcp_server.drain(str(q), mem, mcp_server.registry_check(str(reg)))
    assert mcp_server.pending(str(q)) == ["1.json"] and not (q / "rejected").exists()


def test_local_times_are_stored_as_utc():
    import time
    assert mcp_server.utc(0) == "1970-01-01T00:00:00Z"
    want = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.mktime((2026, 12, 7, 14, 5, 0, 0, 0, -1))))
    assert mcp_server.utc("2026-12-07T14:05:00.562420") == mcp_server.utc("2026-12-07T14:05:00") == want
    assert mcp_server.utc("2026-12-07T10:00:00Z") == "2026-12-07T10:00:00Z" and mcp_server.utc("2026-12-07") == "2026-12-07"
    assert mcp_server.utc(None) is None and mcp_server.utc("") is None


def test_several_processes_need_a_choice(tmp_path):
    desk = mcp_server.ProcessDesk(load(examples_dir()), str(tmp_path / "runs"))
    pids = list(desk.defs.processes)
    assert len(pids) > 1 and all(p in desk.anthropic()[0]["description"] for p in pids)
    text, err = desk.call("process_start", {})
    assert err and all(p in text for p in pids)
    assert not desk.call("process_start", {"process": pids[0]})[1]
    assert desk.call("process_start", {"process": pids[0], "payload": {}})[1]


def test_process_files_without_the_right_stop_the_start(tmp_path):
    args = ["--db", str(tmp_path / "x.db"), "--process", examples_dir(), "--rights", "read,write"]
    with pytest.raises(SystemExit):
        mcp_server.setup(mcp_server.parser().parse_args(args))


@pytest.mark.parametrize("stamp, same_as", [(1_780_000_000_000, 1_780_000_000), ("2026-05-28T23:26:40+03:00", 1_779_999_999 + 1),
                                           ("2026-05-28T20:26:40Z", 1_780_000_000), ("2026-05-28 20:26:40.5+0000", 1_780_000_000)])
def test_other_clocks(stamp, same_as):
    assert mcp_server.utc(stamp) == mcp_server.utc(same_as) == "2026-05-28T20:26:40Z"


def test_a_time_out_of_range_rejects_only_its_file(tmp_path, mem):
    q = tmp_path / "queue"; q.mkdir()
    (q / "1.json").write_text('{"args": {"content": "A record with a time nobody can read"}, "queued_at": 1e30}', encoding="utf-8")
    put(q, "2.json", {"content": "The record behind it is still taken in"})
    assert mcp_server.drain(str(q), mem) == {"stored": 1, "known": 0, "rejected": 1}
    assert "is not a time" in (q / "rejected" / "1.json.why").read_text(encoding="utf-8")


@pytest.mark.parametrize("shape", [{"scopes": {"ops": ["bugs"]}}, {"scopes": {"ops": "Operations"}}, {"kinds": "bugs", "scopes": {"ops": {}}}])
def test_a_registry_of_another_shape_keeps_the_queue(tmp_path, mem, shape):
    reg = tmp_path / "reg.json"; reg.write_text(json.dumps(shape), encoding="utf-8")
    q = tmp_path / "queue"; q.mkdir()
    put(q, "1.json", {"wing": "ops", "room": "bugs", "content": "A good record that must not be thrown out"})
    with pytest.raises(mcp_server.RegistryError):
        mcp_server.drain(str(q), mem, mcp_server.registry_check(str(reg)))
    assert mcp_server.pending(str(q)) == ["1.json"]


@pytest.mark.parametrize("stamp, want", [("yesterday", None), ("2026-05-28", "2026-05-28"), (1_780_000_000_000_000, "2026-05-28T20:26:40Z"),
                                         ("2026-05-28T23:26:40+03", "2026-05-28T20:26:40Z")])
def test_odd_times(stamp, want):
    assert mcp_server.utc(stamp) == want


def test_a_folder_among_the_files_does_not_stop_the_queue(tmp_path, mem):
    q = tmp_path / "queue"; q.mkdir(); (q / "0.json").mkdir()
    put(q, "1.json", {"content": "The record behind the folder is still taken in"})
    assert mcp_server.drain(str(q), mem) == {"stored": 1, "known": 0, "rejected": 0}


def test_a_registry_of_another_shape_is_found_at_the_start(tmp_path):
    reg = tmp_path / "reg.json"; reg.write_text('{"scopes": {"ops": "Operations"}}', encoding="utf-8")
    with pytest.raises(mcp_server.RegistryError):
        mcp_server.registry_check(str(reg))({})


def test_a_lock_error_is_not_another_server(tmp_path, monkeypatch):
    fcntl = pytest.importorskip("fcntl")
    def no_locks(*a): raise OSError(37, "No locks available")
    monkeypatch.setattr(fcntl, "flock", no_locks)
    with pytest.raises(OSError, match="No locks"):
        mcp_server.one_writer(str(tmp_path / "m.db"))


def test_a_file_replaced_while_it_is_taken_waits(tmp_path, mem, monkeypatch):
    q = tmp_path / "queue"; q.mkdir()
    put(q, "note.json", {"content": "The first note under this name"})
    add = mem.add
    def meanwhile(records):
        put(q, ".new", {"content": "The second note under the same name"})
        os.replace(q / ".new", q / "note.json")
        return add(records)
    monkeypatch.setattr(mem, "add", meanwhile)
    mcp_server.drain(str(q), mem)
    monkeypatch.setattr(mem, "add", add)
    assert mcp_server.pending(str(q)) == ["note.json"]
    mcp_server.drain(str(q), mem)
    assert sorted(r["text"] for r in mem.records()) == ["The first note under this name", "The second note under the same name"]


def test_deeply_nested_json_is_a_bad_file(tmp_path, mem):
    q = tmp_path / "queue"; q.mkdir()
    (q / "1.json").write_text("[" * 100_000 + "]" * 100_000, encoding="utf-8")
    assert mcp_server.drain(str(q), mem)["rejected"] == 1


def test_a_time_without_seconds():
    assert mcp_server.utc("2026-05-28T20:26Z") == "2026-05-28T20:26:00Z"


def test_kinds_of_one_scope_must_be_a_list(tmp_path):
    reg = tmp_path / "reg.json"; reg.write_text('{"scopes": {"ops": {"rooms": "bugs"}}}', encoding="utf-8")
    with pytest.raises(mcp_server.RegistryError):
        mcp_server.registry_check(str(reg))({})
