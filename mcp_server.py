"""Memory, facts and BPMN processes for LLM agents as an MCP server on stdio.

    python -m bitskitten.mcp_server --db memory.db --facts facts.db --rights read,write,delete,process \\
        --process processes/ --registry scopes.json --queue queue/

`pip install 'bitskitten[mcp]'` (Python >= 3.10 for the MCP SDK). One server process writes the store (a second one on the same --db
refuses to start where the system has flock, a lock file next to it says who holds it); for several clients put an HTTP proxy for stdio servers in
front of it. The tools are `llm.MemoryTools` and `llm.FactTools` as they are, plus
process_start / process_status / process_complete over `process.Run`.

--queue: a folder of JSON files {"args": {"content", "wing", "room", "added_by"?}, "queued_at"?} ("text", "scope", "kind",
"author" are read too) that hooks and scripts drop without loading a model; the server stores and removes them, whatever
--rights says (rights are about what a client may call). Write a file under a name starting with a dot and rename it. What
cannot be taken moves to <queue>/rejected/ as it is, the reason next to it.

--registry: JSON {"kinds": [...], "scopes": {name: {"aliases": [...], "kinds": [...]}}} ("rooms" / "wings" are read too); then
a new record must name a registered scope and kind. The file is read at every write."""
import argparse, calendar, contextlib, difflib, hashlib, json, os, re, sys, threading, time

from ._deps import missing
from .llm.tools import FactTools, MemoryTools, OVERVIEW, RIGHTS, _obj, _unknown
from .process import ProcessTools, Run, Toolbox, load

ALL_RIGHTS = tuple(RIGHTS) + ("process",)
_HELD = []  # lock files of the stores this process writes: only its end releases them


class RegistryError(RuntimeError):
    """the registry cannot be read: nothing is wrong with the record, so queued files wait"""


# registry of scopes and kinds ----------------------------------------------------------------------------------------------
def registry_check(path):
    """-> check(record) -> None if its scope and kind are registered, else the reason to refuse it (for the writer to read)"""
    def check(rec):
        try:
            return judge(rec)
        except (OSError, ValueError, TypeError, AttributeError, KeyError) as e:  # unreadable or of another shape
            raise RegistryError(f"registry {path}: {type(e).__name__}: {e}") from e

    def judge(rec):
        with open(path, encoding="utf-8-sig") as fh:
            reg = json.load(fh)
        scopes = dict(reg.get("scopes") or reg.get("wings") or {})
        if not all(isinstance(v, dict) for v in scopes.values()): raise ValueError("every scope must be an object")
        for v in [reg, *scopes.values()]:
            if not isinstance(v.get("kinds") or v.get("rooms") or [], list): raise ValueError("kinds must be a list")
        scope, kind = rec.get("scope"), rec.get("kind")
        known = ", ".join(sorted(scopes))
        if not scope: return f"give scope and kind; registered scopes: {known}"
        if scope not in scopes:
            canon = next((s for s, v in scopes.items() if scope in (v.get("aliases") or [])), None)
            if canon: return f"{scope!r} is an old name of scope {canon!r}: write scope={canon!r}"
            near = difflib.get_close_matches(scope, list(scopes), 5, 0.6)
            return (f"no scope {scope!r} in the registry {path}." + (f" Close names: {', '.join(near)}." if near else "")
                    + f" Registered: {known}")
        kinds = (reg.get("kinds") or reg.get("rooms") or []) + (scopes[scope].get("kinds") or scopes[scope].get("rooms") or [])
        if kinds and kind != "diary" and kind not in kinds:
            return f"no kind {kind!r} in scope {scope!r}; kinds: {', '.join(kinds)}"
        return None
    return check


# one writer ------------------------------------------------------------------------------------------------------------
def one_writer(db):
    """-> the lock file of a store, to be held open while writing it (None where there is no flock); SystemExit when another
    process holds it. A second Memory on one file does not see what the first one writes, so a second server must not start."""
    try:
        import fcntl
    except ImportError:
        return None  # ponytail: no guard where there is no flock (Windows); msvcrt.locking if somebody serves there
    if db == ":memory:": return None
    fh = open(os.path.realpath(db) + ".lock", "a+", encoding="utf-8")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:  # held; any other error of flock is its own and goes up
        fh.seek(0)
        pid = fh.read().strip() or "?"
        fh.close()
        raise SystemExit(f"a server (pid {pid}) already writes {db}. One process writes a store: for several clients put one "
                         "HTTP proxy for stdio servers in front of it") from None
    fh.seek(0)
    fh.truncate()
    fh.write(f"{os.getpid()}\n")
    fh.flush()
    return fh


# queue ------------------------------------------------------------------------------------------------------------------
def pending(queue):
    """queue files by name, which is the order they were written when the names start with the time (names starting with
    a dot are being written or are state)"""
    try:
        return sorted(n for n in os.listdir(queue) if n.endswith(".json") and not n.startswith("."))
    except OSError:
        return []


def utc(stamp):
    """the time of a queue file -> "...Z" in UTC, as the store writes recorded_at, so that "newest first" holds across both:
    epoch seconds (or milliseconds), an ISO time with a zone, or a local one without; anything else is kept as it is"""
    try:
        if isinstance(stamp, (int, float)):
            secs = stamp
            while 1e11 < secs < 1e20: secs /= 1000  # milli-, micro- or nanoseconds
        else:
            m = re.fullmatch(r"(\d{4}-\d\d-\d\d)[T ](\d\d:\d\d)(:\d\d(?:\.\d+)?)?(Z|[+-]\d\d(?::?\d\d)?)?", str(stamp or ""))
            if not m: return stamp if re.match(r"\d{4}-\d\d", str(stamp or "")) else None  # "yesterday" would sort on top
            t, zone = time.strptime(f"{m[1]}T{m[2]}{(m[3] or ':00')[:3]}", "%Y-%m-%dT%H:%M:%S"), m[4]
            if zone is None: secs = time.mktime(t)
            else:
                east = 0 if zone == "Z" else (int(zone[1:3]) * 60 + int(zone[3:].lstrip(":") or 0)) * (60 if zone[0] == "+" else -60)
                secs = calendar.timegm(t) - east
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(secs))
    except (OverflowError, OSError) as e:
        raise ValueError(f"queued_at {stamp!r} is not a time") from e


def queue_record(name, item):
    """a queue file -> a record for Memory.add; its id comes from the file name, so taking a file twice stores one record"""
    a = item["args"]
    text = a.get("content") or a.get("text")
    if not isinstance(text, str) or not text.strip(): raise ValueError("empty text")
    fields = {"scope": a.get("wing") or a.get("scope"), "kind": a.get("room") or a.get("kind") or "note",
              "author": a.get("added_by") or a.get("author"), "source": a.get("source_file") or a.get("source") or None}
    for k, v in fields.items():
        if v is not None and not isinstance(v, str): raise ValueError(f"{k} must be a string")
    "".join([text] + [v for v in fields.values() if v]).encode("utf-8")  # a lone surrogate cannot be stored
    return {"id": "q-" + os.path.splitext(name)[0], "text": text, **fields, "happened_at": utc(item.get("queued_at")), "meta": {}}


@contextlib.contextmanager
def _locked(queue):
    """one drainer at a time (where the system has flock) -> whether it is us"""
    try:
        import fcntl
    except ImportError:
        yield True; return
    with open(os.path.join(queue, ".lock"), "w") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False; return
        yield True


def _reject(queue, name, why):
    """the file moves to queue/rejected/ byte for byte, under a name not taken; the reason goes next to it"""
    folder = os.path.join(queue, "rejected")
    os.makedirs(folder, exist_ok=True)
    stem, ext = os.path.splitext(name)
    target, n = os.path.join(folder, name), 1
    while os.path.exists(target):
        n += 1
        target = os.path.join(folder, f"{stem}~{n}{ext}")
    os.replace(os.path.join(queue, name), target)
    with open(target + ".why", "w", encoding="utf-8", errors="backslashreplace") as fh:
        fh.write(why + "\n")


def drain(queue, memory, check=None, duplicate_at=None):
    """store the queue -> {"stored", "known", "rejected"}. A file is removed only after its record is committed; one that cannot
    be taken moves to queue/rejected/. With duplicate_at, a record that is a copy of one of its scope, or shares that part
    of its words, is stored all the same and marked (meta "dup_of")."""
    out = {"stored": 0, "known": 0, "rejected": 0}
    if not os.path.isdir(queue): return out
    with _locked(queue) as ours:
        for name in pending(queue) if ours else []:
            path, why = os.path.join(queue, name), None
            try:
                with open(path, "rb") as fh:
                    raw, taken = fh.read(), os.fstat(fh.fileno())
            except OSError:  # gone, or not a file we can read: it waits, the ones behind it do not
                continue
            try:
                rec = queue_record(name, json.loads(raw.decode("utf-8-sig")))
                why = check(rec) if check else None
                if why is None:
                    old = memory.get(rec["id"])
                    if old is not None and (old["text"], old["scope"]) != (rec["text"].strip(), rec["scope"]):
                        # a file name used again for something else: its own record, nothing is lost
                        rec["id"] += "-" + hashlib.sha1(f"{rec['scope']}\0{rec['text']}".encode()).hexdigest()[:8]
                        old = memory.get(rec["id"])
                    if old is not None:
                        out["known"] += 1
                    else:
                        near = memory.similar(rec["text"], where={"scope": rec["scope"]}) if duplicate_at else []
                        like = next((x for x in near if x["copy"] or x["overlap"] >= duplicate_at), None)
                        if like: rec["meta"] = {"dup_of": like["id"], "dup_overlap": like["overlap"]}
                        out["stored" if memory.add([rec])[0] == rec["id"] else "known"] += 1
            except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as e:  # a bad file; a failing store or registry raises: kept
                why = f"{type(e).__name__}: {e}"
            with contextlib.suppress(FileNotFoundError):
                now = os.stat(path)
                if (now.st_ino, now.st_mtime_ns) != (taken.st_ino, taken.st_mtime_ns):
                    continue  # another file came under this name meanwhile: the next look takes it
                if why:
                    _reject(queue, name, why); out["rejected"] += 1
                else:
                    os.remove(path)
    return out


# processes --------------------------------------------------------------------------------------------------------------
_S = {"type": "string"}
PROCESS_SPECS = {
    "process_start": ("Start a run of a process; returns its run id and what the first step asks for.",
                      _obj({"process": {**_S, "description": "process id; may be left out when only one is loaded"},
                            "data": {"type": "object"}})),
    "process_status": ("What a run asks for now.", _obj({"run": _S}, "run")),
    "process_complete": ("Finish the active step of a run with one of its outcomes; the process then moves on.",
                         _obj({"run": _S, "outcome": {**_S, "description": "one of the step's outcome labels"},
                               "summary": {**_S, "description": "one or two sentences: what was done and found"},
                               "step": {**_S, "description": "step id, when several are active"}, "data": {"type": "object"}},
                              "run", "outcome", "summary")),
}


class ProcessDesk:
    """BPMN processes walked through tool calls; run states are JSON files in a folder, so they outlive the server"""
    names = list(PROCESS_SPECS)

    def __init__(self, defs, runs):
        self.defs, self.runs = defs, runs
        self.loaded = ", ".join(f"{pid} ({p.name})" for pid, p in defs.processes.items())
        os.makedirs(runs, exist_ok=True)

    def anthropic(self):
        return [{"name": n, "description": d + (f" Loaded: {self.loaded}." if n == "process_start" else ""), "input_schema": s}
                for n, (d, s) in PROCESS_SPECS.items()]

    def _path(self, run):
        if not re.fullmatch(r"[\w.-]+", run) or run.startswith("."): raise ValueError(f"no run {run!r}")
        return os.path.join(self.runs, run + ".json")

    def _save(self, run):
        tmp = self._path(run.run_id) + ".part"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(run.state(), fh, ensure_ascii=False)
        os.replace(tmp, self._path(run.run_id))

    def _show(self, run):
        if run.done:
            return f"run {run.run_id}: {run.status}, {len(run.history)} steps taken"
        return "\n\n".join([f"run {run.run_id}"] + [f"step {s['id']}\n{run.brief(s['id'])}" for s in run.active()])

    def call(self, name, args):
        try:
            if isinstance(args, str): args = json.loads(args or "{}")
            bad = _unknown(args, PROCESS_SPECS[name][1])
            if bad: return bad, True
            if name == "process_start":
                if not args.get("process") and len(self.defs.processes) > 1:
                    return f"error: several processes are loaded, give process: {self.loaded}", True
                run = Run(self.defs, args.get("process") or None, data=args.get("data"))
                self._save(run)
                return self._show(run), False
            path = self._path(str(args.get("run") or ""))
            if not os.path.exists(path): return f"error: no run {args.get('run')!r}", True
            with open(path, encoding="utf-8") as fh:
                run = Run.from_state(self.defs, json.load(fh))
            if name == "process_status": return self._show(run), False
            active = [s["id"] for s in run.active()]
            step = args.get("step") or (active[0] if len(active) == 1 else None)
            if step is None:
                return (f"error: give step, one of: {', '.join(active)}" if active else f"error: the run is {run.status}"), True
            tool = ProcessTools(run, step)
            text, err = tool.call("process_complete", {k: args[k] for k in ("outcome", "summary", "data") if k in args})
            if err: return text, True
            run.complete(step, tool.result["outcome"], tool.result["summary"], tool.result["data"])
            self._save(run)
            return self._show(run), False
        except Exception as e:
            return f"error: {type(e).__name__}: {e}"[:600], True


# server -----------------------------------------------------------------------------------------------------------------
def build(tools, overview=None, name="bitskitten-memory"):
    """an mcp low-level Server over tool sets (anything with anthropic() and call(), e.g. process.Toolbox).
    overview() -> lines appended to the answer of memory_overview (what the server knows beyond the store)."""
    from mcp import types
    from mcp.server.lowlevel import Server
    from . import __version__
    server = Server(name, version=__version__)

    @server.list_tools()
    async def list_tools():
        return [types.Tool(name=t["name"], description=t["description"], inputSchema=t["input_schema"]) for t in tools.anthropic()]

    @server.call_tool(validate_input=False)  # the tools check their input themselves and answer the model in words
    async def call_tool(tool, arguments):
        text, error = tools.call(tool, arguments or {})
        if tool == OVERVIEW and overview and not error: text += "\n" + overview()
        return types.CallToolResult(content=[types.TextContent(type="text", text=text)], isError=error)

    return server


def parser():
    ap = argparse.ArgumentParser(prog="python -m bitskitten.mcp_server", description=__doc__.split("\n")[0])
    ap.add_argument("--db", required=True, help="the memory store (SQLite), created if missing")
    ap.add_argument("--model", help="model folder; default: bitskitten.search.fetch_model()")
    ap.add_argument("--facts", help="the facts store (SQLite), created if missing; without it there are no fact tools")
    ap.add_argument("--rights", default="read,write", help=f"comma list of {', '.join(ALL_RIGHTS)}")
    ap.add_argument("--process", action="append", default=[], help="a .bpmn file or folder; may repeat")
    ap.add_argument("--runs", help="folder of process run states; default: <db>.runs")
    ap.add_argument("--registry", help="JSON of allowed scopes and kinds")
    ap.add_argument("--queue", help="folder of records to take in")
    ap.add_argument("--drain-every", type=float, default=30, help="seconds between looks at the queue")
    ap.add_argument("--depth", type=int, default=15, help="the most results one query can give")
    ap.add_argument("--abstain-below", type=float, help='"don\'t know" under this cosine; default: the model\'s')
    ap.add_argument("--duplicate-at", type=float,
                    help="queue: mark (never drop) a record sharing this part of its words with one of its scope, e.g. 0.9")
    ap.add_argument("--max-chars", type=int, default=20000, help="the longest record memory_remember takes")
    ap.add_argument("--log", help="usage log, JSONL")
    return ap


def setup(a):
    """parsed arguments -> (tools, memory, overview, check): everything of the server but the transport"""
    from .facts import Facts
    from .search import Memory, fetch_model
    rights = {x.strip() for x in a.rights.split(",") if x.strip()}
    if not rights <= set(ALL_RIGHTS): raise SystemExit(f"--rights: any of {', '.join(ALL_RIGHTS)}")
    if a.process and "process" not in rights: raise SystemExit("--process needs 'process' in --rights")
    memory = Memory(a.db, model_dir=a.model or fetch_model(), depth=a.depth, abstain_below=a.abstain_below, log=a.log)
    check = registry_check(a.registry) if a.registry else None
    if check: check({})  # a wrong path or broken JSON stops the start, not the first write
    parts = [MemoryTools(memory, rights=rights & set(RIGHTS), on_remember=check, dedupe=False, one_search_per_turn=False,
                         max_chars=a.max_chars)]
    facts = Facts(a.facts) if a.facts else None
    if facts is not None:
        parts.append(FactTools(facts, rights=rights & {"read", "write"}))
    if a.process and "process" in rights:
        parts.append(ProcessDesk(load(*a.process), a.runs or a.db + ".runs"))

    def overview():
        lines = []
        if facts is not None:
            s = facts.stats()
            lines.append(f"facts: {s['facts']} ({s['current']} current), entities: {s['entities']}")
        if a.queue:
            lines.append(f"queue: {len(pending(a.queue))} waiting, {len(pending(os.path.join(a.queue, 'rejected')))} rejected")
        return "\n".join(lines)

    return Toolbox(*parts), memory, overview, check


def main(argv=None):
    import asyncio
    a = parser().parse_args(argv)
    _HELD.append(one_writer(a.db))
    if sys.version_info < (3, 10): raise SystemExit("bitskitten.mcp_server needs Python 3.10 or newer, as the MCP SDK does")
    try:
        from mcp.server.stdio import stdio_server
    except ModuleNotFoundError as e:
        raise missing(e.name, "bitskitten.mcp_server", "mcp") from e
    tools, memory, overview, check = setup(a)

    def take():
        while True:
            try:
                done = drain(a.queue, memory, check, a.duplicate_at)
                if any(done.values()): print(f"queue: {done}", file=sys.stderr, flush=True)
            except Exception as e:  # the files stay for the next look
                print(f"queue: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            time.sleep(a.drain_every)

    if a.queue: threading.Thread(target=take, daemon=True).start()
    server = build(tools, overview)

    async def serve():
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    asyncio.run(serve())


if __name__ == "__main__":
    main()
