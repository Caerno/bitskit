"""An agent walks a BPMN 2.0 process: the code moves along the graph, the model picks the outcome of each step.

    defs = load("examples/bug-fix.bpmn")            # files or folders; call activities resolve across them
    run = Run(defs)                                  # main process; tokens wait on the first steps
    step = run.active()[0]
    print(run.brief(step["id"]))                     # what to tell the agent now: instructions, outcomes and where each leads
    run.complete(step["id"], "reproduced", summary="fails on empty cart")
    state = run.state()                              # plain JSON; Run.from_state(defs, state) continues (LangGraph keeps it in its state)

What becomes a step: tasks of every kind, call activities whose process is not loaded, intermediate catch events (wait for a
message / timer / signal) and message throw events (send), plus a decision step where an exclusive gateway cannot be decided
from the data (no task before it, or its variable is unknown). Outcomes of a step = the branches of the exclusive gateway(s)
right after it (a chain of gateways is flattened), labelled by the flow name, else the value in a `=var = "value"` condition,
else the target's name; plus the task's boundary events ("error: …", "timer: …"). A chosen branch sets its condition's variable,
so later gateways on the same variable route by themselves. Other condition shapes are shown to the agent as raw text.

Instructions: an element's `documentation` (short), and a Markdown file linked by the extension property `instruction`
(Camunda Modeler: "Extension properties"; zeebe:properties or camunda:properties) = "file.md" or "file.md#section", relative
to the BPMN file and inside its folder. On the process (pool) it is the general instruction; a step without its own link takes
the section of the process file whose heading is the step's name or id. A broken link fails at load, naming the element.

Scopes: an error end leaves its (sub)process by the host's error boundary or an error event subprocess, else goes up the
call stack; at the top the run is "failed". A terminate end ends its own scope only. Boundary events of an enclosing subprocess
or call activity and event subprocesses (triggeredByEvent) are offered as outcomes of every step inside them. A parallel join
waits for one token per incoming flow; tokens stuck at a join with nothing left to move = status "deadlock".

Not supported (load fails, naming the element): inclusive, complex and event-based gateways, multi-instance and loop markers,
compensation, transactions. Timers are not run: a timer is a step or an outcome the host or the agent reports."""
import copy, json, os, re, uuid, xml.etree.ElementTree as ET
from .._sink import emit
from ..llm.tools import usage_of

B = "{http://www.omg.org/spec/BPMN/20100524/MODEL}"
EXT = ("{http://camunda.org/schema/zeebe/1.0}", "{http://camunda.org/schema/1.0/bpmn}")
TASKS = {"task", "userTask", "serviceTask", "sendTask", "receiveTask", "scriptTask", "manualTask", "businessRuleTask"}
FLOW_NODES = TASKS | {"startEvent", "endEvent", "exclusiveGateway", "parallelGateway", "intermediateCatchEvent",
                      "intermediateThrowEvent", "boundaryEvent", "subProcess", "callActivity"}
UNSUPPORTED = {"inclusiveGateway", "complexGateway", "eventBasedGateway", "transaction", "adHocSubProcess",
               "multiInstanceLoopCharacteristics", "standardLoopCharacteristics", "compensateEventDefinition", "cancelEventDefinition"}
EVENT_DEFS = {"messageEventDefinition": "message", "timerEventDefinition": "timer", "errorEventDefinition": "error",
              "escalationEventDefinition": "escalation", "signalEventDefinition": "signal", "terminateEventDefinition": "terminate",
              "linkEventDefinition": "link", "conditionalEventDefinition": "condition"}
SIMPLE = re.compile(r'^=?\s*([\w.]+)\s*==?\s*"([^"]*)"\s*$')  # FEEL / JUEL equality on a string: the only shape we evaluate
MAX_MOVES = 10_000
STATE_VERSION = 1  # Run.state() format; from_state refuses a newer one


class ProcessError(ValueError):
    pass


def _tag(e): return e.tag.rsplit("}", 1)[-1]


def _name(e): return (e.get("name") or "").strip()


def _props(e):
    """extension properties {name: value} (zeebe or camunda namespace)"""
    out = {}
    ext = e.find(B + "extensionElements")
    if ext is None: return out
    for ns in EXT:
        for p in ext.iter(ns + "property"):
            if p.get("name"): out[p.get("name")] = p.get("value") or ""
    return out


def _task_type(e):
    ext = e.find(B + "extensionElements")
    if ext is None: return None
    for ns in EXT:
        td = ext.find(ns + "taskDefinition")
        if td is not None: return td.get("type")
    return e.get("{http://camunda.org/schema/1.0/bpmn}topic")


def _doc(e):
    return "\n".join((d.text or "").strip() for d in e.findall(B + "documentation") if (d.text or "").strip())


def _headings(md):
    """[(line index, level, title)] of Markdown headings, skipping fenced code blocks (a "# comment" in bash is not a heading)"""
    out, fence = [], None
    for i, line in enumerate(md.splitlines()):
        f = re.match(r"^\s{0,3}(`{3,}|~{3,})", line)
        if f:
            if fence is None: fence = f.group(1)
            elif f.group(1)[0] == fence[0] and len(f.group(1)) >= len(fence): fence = None
            continue
        if fence is None:
            m = re.match(r"^(#{1,6})\s+(.*?)\s*#*\s*$", line)
            if m: out.append((i, len(m.group(1)), m.group(2)))
    return out


def _section(md, key):
    """text under the heading equal to key (case- and space-insensitive, or its slug); None if absent"""
    norm = lambda s: re.sub(r"\s+", " ", s.strip().lower())
    slug = lambda s: re.sub(r"[^\w]+", "-", norm(s)).strip("-")
    lines, heads = md.splitlines(), _headings(md)
    for j, (i, level, title) in enumerate(heads):
        if norm(title) == norm(key) or slug(title) == slug(key):
            end = next((k for k, lv, _ in heads[j + 1:] if lv <= level), len(lines))
            return "\n".join(lines[i + 1:end]).strip()
    return None


def _general(md):
    """the general part of a process guide: text before the first heading, or under a leading H1 title before the next heading"""
    lines, heads = md.splitlines(), _headings(md)
    if not heads: return md.strip()
    i, level, _ = heads[0]
    if level == 1 and not "\n".join(lines[:i]).strip():
        end = heads[1][0] if len(heads) > 1 else len(lines)
        return "\n".join(lines[i + 1:end]).strip()
    return "\n".join(lines[:i]).strip()


def _jsonable(v, what):
    try: json.dumps(v)
    except (TypeError, ValueError) as e: raise ProcessError(f"{what} must be JSON (the run state is JSON): {e}")


def _val(v):
    """a data value as a condition compares it: strings as they are, the rest as JSON (True -> "true")"""
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


class Process:
    """one BPMN process: nodes and flows (embedded subprocesses flattened, each node keeps its scope)"""

    def __init__(self, el, path, lanes):
        self.id, self.name, self.path = el.get("id"), _name(el) or el.get("id"), path
        self.nodes, self.flows, self.links = {}, {}, {}
        self.props, self.doc = _props(el), _doc(el)
        self.lanes = lanes
        self._read(el, scope=None)
        for n in self.nodes.values():
            for b in n["boundary"]:
                self.nodes[b]["attached"] = n["id"]

    def _read(self, el, scope):
        for c in el:
            t = _tag(c)
            if t in UNSUPPORTED:
                raise ProcessError(f"{self.path}: {t} {c.get('id')} {_name(c)!r} is not supported")
            if t == "sequenceFlow":
                ce = c.find(B + "conditionExpression")
                cond = (ce.text or "").strip() if ce is not None else ""
                m = SIMPLE.match(cond) if cond else None
                self.flows[c.get("id")] = {"id": c.get("id"), "src": c.get("sourceRef"), "dst": c.get("targetRef"),
                                           "name": _name(c), "cond": cond, "var": m and m.group(1), "value": m and m.group(2)}
            elif t in FLOW_NODES:
                if c.get("id") in self.nodes: raise ProcessError(f"{self.path}: two elements with id {c.get('id')!r}")
                for x in c.iter():
                    if _tag(x) in UNSUPPORTED:
                        raise ProcessError(f"{self.path}: {_tag(x)} in {t} {c.get('id')} {_name(c)!r} is not supported")
                defs = [EVENT_DEFS[_tag(x)] for x in c if _tag(x) in EVENT_DEFS]
                link = next((x.get("name") for x in c if _tag(x) == "linkEventDefinition"), None)
                called = None
                if t == "callActivity":
                    ce = next((x for x in c.iter() if _tag(x) == "calledElement"), None)
                    called = (ce.get("processId") if ce is not None else None) or c.get("calledElement")
                self.nodes[c.get("id")] = {
                    "id": c.get("id"), "kind": t, "name": _name(c), "scope": scope, "event": defs[0] if defs else None,
                    "link": link, "default": c.get("default"),
                    "interrupting": c.get("cancelActivity", c.get("isInterrupting", "true")) != "false",
                    "triggered": t == "subProcess" and c.get("triggeredByEvent") == "true",
                    "attached": None, "boundary": [], "called": called, "task_type": _task_type(c), "doc": _doc(c),
                    "props": _props(c), "lane": self.lanes.get(c.get("id")), "out": [], "inn": []}
                if t == "boundaryEvent":
                    self._pending = getattr(self, "_pending", []) + [(c.get("attachedToRef"), c.get("id"))]
                if t == "subProcess":
                    self._read(c, scope=c.get("id"))
        for host, b in getattr(self, "_pending", []):
            if host in self.nodes and b not in self.nodes[host]["boundary"]: self.nodes[host]["boundary"].append(b)
        if scope is None:
            for f in self.flows.values():
                for end, key in (("src", "out"), ("dst", "inn")):
                    if f[end] not in self.nodes: raise ProcessError(f"{self.path}: flow {f['id']} points to unknown {f[end]}")
                    self.nodes[f[end]][key].append(f["id"])
            for n in self.nodes.values():
                if n["kind"] == "intermediateCatchEvent" and n["event"] == "link":
                    key = (n["scope"], n["link"] or n["name"])
                    if key in self.links: raise ProcessError(f"{self.path}: two link catch events named {key[1]!r} in one scope")
                    self.links[key] = n["id"]
            for n in self.nodes.values():
                if n["kind"] == "intermediateThrowEvent" and n["event"] == "link" and (n["scope"], n["link"] or n["name"]) not in self.links:
                    raise ProcessError(f"{self.path}: link {n['link'] or n['name']!r} ({n['id']}) has no catch event in its scope")
                if n["kind"] == "subProcess":
                    st = self.starts(n["id"])  # also: two untriggered starts in a subprocess fail here
                    if n["triggered"] and (not st or self.nodes[st[0]]["event"] is None):
                        raise ProcessError(f"{self.path}: event subprocess {self.label(n['id'])!r} has no start event with a trigger")

    def starts(self, scope=None, strict=True):
        """start events of a scope: the untriggered one(s), else the first. strict: several untriggered = ProcessError
        (BPMN reads them as alternatives; Run(..., start=id) picks one for the process itself)"""
        s = [n["id"] for n in self.nodes.values() if n["kind"] == "startEvent" and n["scope"] == scope]
        none = [i for i in s if self.nodes[i]["event"] is None]
        if strict and len(none) > 1:
            where = f"process {self.name!r}" if scope is None else f"subprocess {self.label(scope)!r}"
            raise ProcessError(f"{self.path}: {where} has {len(none)} start events without a trigger ({', '.join(none)}): "
                               "keep one, or start the process with Run(..., start=<id>)")
        return none or s[:1]

    def event_subs(self, scope):
        """event subprocesses (triggeredByEvent) directly in a scope"""
        return [n for n in self.nodes.values() if n["triggered"] and n["scope"] == scope]

    def label(self, nid):
        n = self.nodes[nid]
        return n["name"] or n["id"]


class Definitions:
    """processes from one or more BPMN files; instructions resolved and checked at load"""

    def __init__(self):
        self.processes, self.order = {}, []

    def add_file(self, path):
        path = os.path.abspath(path)
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError as e:
            raise ProcessError(f"{path}: not XML: {e}")
        lanes = {}
        for lane in root.iter(B + "lane"):
            for ref in lane.findall(B + "flowNodeRef"):
                lanes[(ref.text or "").strip()] = _name(lane) or lane.get("id")
        pool = {p.get("processRef"): _name(p) for p in root.iter(B + "participant")}
        found = [e for e in root.iter(B + "process")]
        if not found: raise ProcessError(f"{path}: no bpmn:process")
        new = []
        for el in found:
            if el.get("id") in self.processes or el.get("id") in [p.id for p in new]:
                where = self.processes[el.get("id")].path if el.get("id") in self.processes else path
                raise ProcessError(f"{path}: process id {el.get('id')!r} is already loaded from {where}")
            p = Process(el, path, lanes)
            if pool.get(p.id) and p.name == p.id: p.name = pool[p.id]
            p.executable = el.get("isExecutable") == "true"
            self._instructions(p)
            new.append(p)
        for p in new:  # all processes of the file, or none
            self.processes[p.id] = p; self.order.append(p.id)
        return [p.id for p in new]

    def _read_md(self, p, value, who):
        file, _, sec = value.partition("#")
        if not file.strip(): raise ProcessError(f"{p.path}: {who}: instruction {value!r} names no file (expected file.md#section)")
        base = os.path.dirname(p.path)
        full = os.path.realpath(os.path.join(base, file))
        if not full.startswith(os.path.realpath(base) + os.sep):
            raise ProcessError(f"{p.path}: {who}: instruction {value!r} is outside the folder of the BPMN file")
        try:
            md = open(full, encoding="utf-8").read()
        except OSError as e:
            raise ProcessError(f"{p.path}: {who}: instruction {value!r}: {e.strerror}")
        if not sec: return md.strip(), md
        text = _section(md, sec)
        if text is None: raise ProcessError(f"{p.path}: {who}: instruction {value!r}: no heading {sec!r} in {file}")
        return text, md

    def _instructions(self, p):
        p.instruction, pmd = "", None
        if p.props.get("instruction"):
            p.instruction, pmd = self._read_md(p, p.props["instruction"], f"process {p.name!r}")
            if "#" not in p.props["instruction"]:  # the whole file is the process guide: its general part goes to every step
                p.instruction = _general(pmd)
        for n in p.nodes.values():
            v = n["props"].get("instruction")
            if v:
                n["instruction"] = self._read_md(p, v, f"{n['kind']} {n['name'] or n['id']!r}")[0]
            elif pmd is not None:
                n["instruction"] = _section(pmd, n["name"]) if n["name"] else None
                n["instruction"] = n["instruction"] or _section(pmd, n["id"]) or ""
            else:
                n["instruction"] = ""

    def unresolved(self):
        """call activities whose process is not loaded: {called process id: [(process id, node id)]} (they run as one step)"""
        out = {}
        for p in self.processes.values():
            for n in p.nodes.values():
                if n["kind"] == "callActivity" and n["called"] not in self.processes:
                    out.setdefault(n["called"], []).append((p.id, n["id"]))
        return out

    @property
    def main(self):
        ex = [i for i in self.order if self.processes[i].executable]
        return (ex or self.order)[0]


def load(*paths):
    """BPMN files or folders (all *.bpmn inside, sorted) -> Definitions"""
    d = Definitions()
    for p in paths:
        if os.path.isdir(p):
            for f in sorted(os.listdir(p)):
                if f.endswith(".bpmn"): d.add_file(os.path.join(p, f))
        else:
            d.add_file(p)
    if not d.processes: raise ProcessError(f"no BPMN in {paths}")
    return d


class Run:
    """one walk through a process. Tokens sit on steps; complete() moves them; gateways and events without a decision pass by
    themselves. state() / from_state() round-trip through JSON. log: a JSONL path or callable, one "step" line per completed step
    (with the run id and session, so the report counts runs and LLM tokens right). start: the start event, when the process has
    several without a trigger. status: "running", "completed", "failed" (an error nobody caught), "deadlock" (tokens wait at a
    join that nothing can reach)."""

    def __init__(self, defs, process_id=None, data=None, log=None, session=None, start=None, _state=None):
        self.defs, self.log = defs, log
        if _state is not None:
            self.s = copy.deepcopy(_state); self._check_state(); return
        pid = process_id or defs.main
        if pid not in defs.processes: raise ProcessError(f"no process {pid!r}; loaded: {', '.join(defs.processes)}")
        _jsonable(data, "data")
        p = defs.processes[pid]
        if start is not None and (start not in p.nodes or p.nodes[start]["kind"] != "startEvent" or p.nodes[start]["scope"] is not None):
            raise ProcessError(f"{start!r} is not a start event of process {p.name!r}")
        self.s = {"v": STATE_VERSION, "process": pid, "run": f"{pid}-{uuid.uuid4().hex[:8]}", "session": session, "start": start, "tokens": [],
                  "joins": {}, "data": dict(data or {}), "history": [], "seq": 0, "ended": [], "status": "running"}
        for st in ([start] if start else p.starts()):
            self._spawn(pid, st, [])
        self._advance()

    # state -------------------------------------------------------------------------------------------------------------------
    def state(self): return copy.deepcopy(self.s)

    @classmethod
    def from_state(cls, defs, state, log=None): return cls(defs, log=log, _state=state)

    def _check_state(self):
        v = self.s.setdefault("v", 1)  # states saved before versioning are v1
        if v != STATE_VERSION: raise ProcessError(f"state format v{v}; this bitskitten reads v{STATE_VERSION}")
        P = self.defs.processes
        bad = [f"process {self.s.get('process')!r}"] if self.s.get("process") not in P else []
        for t in self.s.get("tokens", []):
            for proc, node in [(t["proc"], t["node"])] + [(f[0], f[1]) for f in t["stack"]]:
                if proc not in P or node not in P[proc].nodes: bad.append(f"{proc}/{node}")
        if bad: raise ProcessError("the state does not match the loaded BPMN (changed since?): missing " + ", ".join(bad))
        self.s.setdefault("run", f"{self.s['process']}-{uuid.uuid4().hex[:8]}"); self.s.setdefault("session", None)

    @property
    def done(self): return self.s["status"] != "running"

    @property
    def status(self):
        """running / completed / failed / deadlock"""
        return self.s["status"]

    @property
    def history(self):
        """steps taken so far, oldest first (a copy)"""
        return copy.deepcopy(self.s["history"])

    @property
    def ended(self):
        """end events reached, in order (a copy)"""
        return list(self.s["ended"])

    @property
    def run_id(self): return self.s["run"]

    @property
    def data(self): return self.s["data"]

    def _proc(self, tok): return self.defs.processes[tok["proc"]]

    def _spawn(self, proc, node, stack, wait=False, auto=(), via=None):
        """auto: gateways this token's path decided from data since the last step (a second visit asks the agent).
        via: the flow it came by (a parallel join waits for one token per incoming flow)"""
        self.s["seq"] += 1
        t = {"id": f"t{self.s['seq']}", "proc": proc, "node": node, "stack": stack, "wait": wait, "auto": list(auto), "via": via}
        self.s["tokens"].append(t); return t

    # moving ------------------------------------------------------------------------------------------------------------------
    def _advance(self):
        moves = 0
        while True:
            live = [t for t in self.s["tokens"] if not t["wait"]]
            if not live: break
            for t in live:
                if t not in self.s["tokens"]: continue  # taken by a terminate or error end in this pass
                moves += 1
                if moves > MAX_MOVES: raise ProcessError("the process loops without reaching a step")
                self._arrive(t)
        if not self.s["tokens"] and self.s["status"] == "running":
            self.s["status"] = "deadlock" if self.s["joins"] else "completed"

    def _take(self, tok, flow_ids):
        """leave the token's node along flows (several = fork; none = the branch ends here)"""
        p = self._proc(tok); self.s["tokens"].remove(tok)
        if not flow_ids:
            return self._scope_done(tok, {"id": tok["node"], "scope": p.nodes[tok["node"]]["scope"], "event": None})
        for f in flow_ids:
            self._spawn(tok["proc"], p.flows[f]["dst"], tok["stack"], auto=tok.get("auto", ()), via=f)

    def _scope_key(self, tok, node):
        return json.dumps([tok["proc"], tok["stack"], node])

    def _inside(self, stack, prefix): return stack[:len(prefix)] == prefix

    def _kill(self, prefix):
        """end a scope instance: drop its tokens and join counts, nested scopes included (prefix = its stack)"""
        self.s["tokens"][:] = [t for t in self.s["tokens"] if not self._inside(t["stack"], prefix)]
        for k in [k for k in self.s["joins"] if self._inside(json.loads(k)[1], prefix)]:
            del self.s["joins"][k]

    def _arrive(self, tok):
        p = self._proc(tok); n = p.nodes[tok["node"]]; k = n["kind"]
        if k == "startEvent":
            return self._take(tok, n["out"])
        if k == "endEvent":
            self.s["tokens"].remove(tok)
            if n["event"] == "error": return self._throw(tok, n)
            if n["event"] == "terminate": self._kill(tok["stack"])
            return self._scope_done(tok, n)
        if k == "parallelGateway":
            if len(n["inn"]) > 1:
                key = self._scope_key(tok, n["id"])
                c = self.s["joins"].setdefault(key, {})
                f = tok.get("via") if tok.get("via") in n["inn"] else next((x for x in n["inn"] if not c.get(x)), n["inn"][0])
                c[f] = c.get(f, 0) + 1
                if not all(c.get(x) for x in n["inn"]):
                    self.s["tokens"].remove(tok); return
                for x in n["inn"]:
                    c[x] -= 1
                    if not c[x]: del c[x]
                if not c: del self.s["joins"][key]
            return self._take(tok, n["out"])
        if k == "exclusiveGateway":
            if len(n["out"]) <= 1: return self._take(tok, n["out"])
            f = None if n["id"] in tok.get("auto", ()) else self._decide(p, n)  # a loop of gateways with no step: the data is stale
            if f:
                tok.setdefault("auto", []).append(n["id"]); return self._take(tok, [f])
            tok["wait"] = True; return
        if k == "intermediateThrowEvent":
            if n["event"] == "link":
                tgt = p.links[(n["scope"], n["link"] or n["name"])]
                self.s["tokens"].remove(tok); self._spawn(tok["proc"], tgt, tok["stack"], auto=tok.get("auto", ())); return
            if n["event"] in ("message", "signal", "escalation"):
                tok["wait"] = True; return  # sending is the agent's action
            return self._take(tok, n["out"])
        if k == "intermediateCatchEvent" and n["event"] == "link":
            return self._take(tok, n["out"])
        if k == "subProcess" or (k == "callActivity" and n["called"] in self.defs.processes):
            self.s["tokens"].remove(tok)
            return self._enter(tok["proc"], n, tok["stack"], auto=tok.get("auto", ()))
        tok["wait"] = True  # a task, an unloaded call activity, a catch event: a step

    def _enter(self, proc, host, stack, auto=()):
        """start a (sub)process instance hosted by a subProcess or callActivity node of proc"""
        inner = proc if host["kind"] == "subProcess" else host["called"]
        starts = self.defs.processes[inner].starts(host["id"] if host["kind"] == "subProcess" else None)
        if not starts: raise ProcessError(f"{self.defs.processes[proc].path}: {host['kind']} {host['name'] or host['id']!r} has no start event")
        self.s["seq"] += 1
        frame = [proc, host["id"], self.s["seq"]]  # the seq tells apart two instances of one subprocess
        for st in starts: self._spawn(inner, st, stack + [frame], auto=auto)

    def _scope_done(self, tok, end):
        """after a branch ends: if its (sub)process instance has nothing left, the host node completes"""
        st = tok["stack"]
        if not st:  # the run's own process
            self.s["ended"].append(self._proc(tok).label(end["id"])); return
        if any(self._inside(t["stack"], st) for t in self.s["tokens"]): return
        if any(self._inside(json.loads(k)[1], st) for k in self.s["joins"]): return  # tokens held at a join: stuck, not done
        frame = st[-1]; hp = self.defs.processes[frame[0]]
        self._spawn_out(frame[0], hp.nodes[frame[1]], st[:-1], auto=tok.get("auto", ()))

    def _spawn_out(self, proc, node, stack, auto=()):
        """the host node completes and leaves by its outgoing flows"""
        t = self._spawn(proc, node["id"], stack, auto=auto)
        self._take(t, node["out"])

    def _leave(self, proc, bn, stack):
        """a token leaves by boundary event bn (in proc, at stack); no outgoing flow = the branch ends there"""
        p = self.defs.processes[proc]
        for f in bn["out"]: self._spawn(proc, p.flows[f]["dst"], stack, via=f)
        if not bn["out"]: self._scope_done({"proc": proc, "stack": stack, "node": bn["id"]}, {"id": bn["id"], "scope": bn["scope"], "event": None})

    def _throw(self, tok, end):
        """an error end: its scope instance stops; an error event subprocess of that scope or an error boundary of its host
        catches it, else it goes up a level. Uncaught at the top: the run fails."""
        proc, stack, scope = tok["proc"], tok["stack"], end["scope"]
        label = self._proc(tok).label(end["id"])
        while True:
            p = self.defs.processes[proc]
            self._kill(stack)
            es = [e for e in p.event_subs(scope) if p.nodes[p.starts(e["id"])[0]]["event"] == "error"]
            if es: return self._enter(proc, es[0], stack)
            if not stack:
                self.s["ended"].append(label); self.s["status"] = "failed"; return
            frame = stack[-1]; hp = self.defs.processes[frame[0]]; host = hp.nodes[frame[1]]
            eb = [b for b in host["boundary"] if hp.nodes[b]["event"] == "error"]
            if eb: return self._leave(frame[0], hp.nodes[eb[0]], stack[:-1])
            proc, stack, scope = frame[0], stack[:-1], host["scope"]

    def _decide(self, p, gw):
        """route by data when every branch is a simple condition on a known variable (or the default)"""
        fl = [p.flows[f] for f in gw["out"]]
        cond = [f for f in fl if f["id"] != gw["default"]]
        if not cond or any(not f["var"] for f in cond): return None
        if any(f["var"] not in self.s["data"] for f in cond): return None
        hit = [f["id"] for f in cond if _val(self.s["data"][f["var"]]) == f["value"]]
        return hit[0] if hit else gw["default"]

    # steps -------------------------------------------------------------------------------------------------------------------
    def active(self):
        """steps waiting for an outcome, longest waiting first: [{id, node, name, kind, lane, process, options, ...}]"""
        return [self._step(t) for t in self.s["tokens"] if t["wait"]]

    def _tok(self, step_id):
        t = next((t for t in self.s["tokens"] if t["id"] == step_id and t["wait"]), None)
        if t is None: raise ProcessError(f"no active step {step_id!r}; active: {', '.join(x['id'] for x in self.active()) or 'none'}")
        return t

    def _step(self, t):
        p = self._proc(t); n = p.nodes[t["node"]]
        kind = "decision" if n["kind"] == "exclusiveGateway" else n["kind"]
        return {"id": t["id"], "node": n["id"], "name": p.label(n["id"]), "kind": kind, "event": n["event"], "lane": n["lane"],
                "task_type": n["task_type"], "process": p.name, "depth": len(t["stack"]), "props": dict(n["props"]),
                "tools": step_tools(n["props"]), "options": self.options(t["id"])}

    def options(self, step_id):
        """outcomes of a step: [{label, flows, sets, to, default, boundary, ...}]; the agent names one by label"""
        t = self._tok(step_id); p = self._proc(t); n = p.nodes[t["node"]]
        out = []
        cond = [f for f in n["out"] if p.flows[f]["cond"] or f == n["default"]]
        if n["kind"] == "exclusiveGateway":
            out += self._branches(p, n, [], {}, "")
        elif len(n["out"]) == 1 and self._is_split(p, p.nodes[p.flows[n["out"][0]]["dst"]]):
            out += self._branches(p, p.nodes[p.flows[n["out"][0]]["dst"]], [n["out"][0]], {}, "")
        elif len(n["out"]) > 1 and cond:  # conditional flows straight from the task
            always = [f for f in n["out"] if f not in cond]
            br = self._branches(p, dict(n, out=cond), [], {}, "", flatten=not always)
            if always:  # BPMN: unconditioned flows go anyway, next to the chosen condition
                for b in br: b.update(flows=b["flows"] + always, fork=True, to=self._next(p, b["flows"] + always))
                if not n["default"]:
                    br.append({"label": "none of the conditions", "flows": always, "fork": True, "default": True, "boundary": None,
                               "sets": {p.flows[f]["var"]: None for f in cond if p.flows[f]["var"]}, "to": self._next(p, always)})
            out += br
        else:
            one = p.flows[n["out"][0]]["name"] if len(n["out"]) == 1 else ""
            out.append({"label": one or "done", "flows": list(n["out"]), "fork": True, "sets": {}, "to": self._next(p, n["out"]), "default": False,
                        "boundary": None})
        for b in n["boundary"]:
            bn = p.nodes[b]
            out.append({"label": f"{bn['event'] or 'event'}: {bn['name'] or bn['id']}", "flows": [], "sets": {},
                        "to": self._next(p, bn["out"]), "default": False, "boundary": b})
        out += self._enclosing(t, n)
        used, norm = set(), lambda s: re.sub(r"\s+", " ", str(s).strip().lower())
        for o in out:  # labels must be unique (case-insensitively): the agent picks by label
            lab, i = o["label"], 1
            while norm(lab) in used: i += 1; lab = f"{o['label']} ({i})"
            used.add(norm(lab)); o["label"] = lab
        return out

    def _enclosing(self, t, n):
        """outcomes from the scopes around the step: event subprocesses of each scope, boundary events of each host"""
        out, st = [], t["stack"]
        for k in range(len(st), -1, -1):
            if k == len(st): proc, scope = t["proc"], n["scope"]
            else: proc = st[k][0]; scope = self.defs.processes[proc].nodes[st[k][1]]["scope"]
            p = self.defs.processes[proc]
            for es in p.event_subs(scope):
                if [proc, es["id"]] in [f[:2] for f in st[k:]]: continue  # already running it
                sn = p.nodes[p.starts(es["id"])[0]]
                out.append({"label": f"{sn['event']}: {sn['name'] or p.label(es['id'])} ({p.label(es['id'])})", "flows": [], "sets": {},
                            "to": self._next(p, sn["out"]), "default": False, "boundary": None, "event_sub": es["id"], "level": k,
                            "proc": proc, "interrupting": sn["interrupting"]})
            if k:
                hp = self.defs.processes[st[k - 1][0]]; host = hp.nodes[st[k - 1][1]]
                for b in host["boundary"]:
                    bn = hp.nodes[b]
                    out.append({"label": f"{bn['event'] or 'event'}: {bn['name'] or bn['id']} ({hp.label(host['id'])})", "flows": [],
                                "sets": {}, "to": self._next(hp, bn["out"]), "default": False, "boundary": b, "level": k - 1,
                                "proc": st[k - 1][0]})
        return out

    @staticmethod
    def _is_split(p, n):
        return n["kind"] == "exclusiveGateway" and len(n["out"]) > 1

    def _branches(self, p, gw, path, sets, prefix, flatten=True):
        res = []
        for f in gw["out"]:
            fl = p.flows[f]; dst = p.nodes[fl["dst"]]
            lab = fl["name"] or fl["value"] or (fl["cond"] and f"if {fl['cond']}") or p.label(dst["id"])
            if f == gw["default"] and not fl["name"]: lab = f"otherwise ({p.label(dst['id'])})"
            s = dict(sets, **({fl["var"]: fl["value"]} if fl["var"] else {}))
            if f == gw["default"]:  # the default branch: the variables its siblings test no longer hold an old value
                s.update({p.flows[g]["var"]: None for g in gw["out"] if g != f and p.flows[g]["var"] and p.flows[g]["var"] not in s})
            full = f"{prefix}{lab}"
            if flatten and self._is_split(p, dst) and len(dst["inn"]) == 1:  # a chain: flatten into the next gateway's branches
                res += self._branches(p, dst, path + [f], s, f"{full} / ")
            else:
                res.append({"label": full, "flows": path + [f], "sets": s, "to": self._next(p, [f]), "default": f == gw["default"],
                            "boundary": None})
        return res

    def _next(self, p, flows, depth=0, memo=None):
        """where a branch leads: the first step, decision or end along it (merges and links passed)"""
        memo = {} if memo is None else memo
        out = []
        for f in flows:
            d = p.flows[f]["dst"]
            if d not in memo:
                memo[d] = "…"  # a cycle of pass-through nodes
                memo[d] = self._where(p, p.nodes[d], depth, memo)
            if memo[d] and memo[d] not in out: out.append(memo[d])
        s = " + ".join(out)
        return s if len(s) <= 300 else s[:299] + "…"

    def _where(self, p, n, depth, memo):
        deep = depth < 20
        if deep and (n["kind"] == "parallelGateway" or (n["kind"] == "exclusiveGateway" and len(n["out"]) == 1)
                     or (n["kind"] == "intermediateThrowEvent" and n["event"] not in ("message", "signal", "escalation", "link"))):
            return self._next(p, n["out"], depth + 1, memo)
        if n["kind"] == "intermediateThrowEvent" and n["event"] == "link" and deep:
            return self._next(p, p.nodes[p.links[(n["scope"], n["link"] or n["name"])]]["out"], depth + 1, memo)
        if n["kind"] == "endEvent" and n["scope"] and n["event"] not in ("terminate", "error") and deep:  # subprocess ends: go on after it
            host = p.nodes[n["scope"]]
            after = self._next(p, host["out"], depth + 1, memo)
            return f"end of {p.label(host['id'])!r}" + (f", then {after}" if after else "")
        kind = {"endEvent": "end", "exclusiveGateway": "decision"}.get(n["kind"], n["kind"])
        if n["kind"] == "endEvent" and n["event"] in ("error", "terminate"): kind = f"{n['event']} end"
        lane = f", lane {n['lane']}" if n["lane"] else ""
        return f"{kind} {p.label(n['id'])!r}{lane}"

    def complete(self, step_id, outcome="done", summary="", data=None, by="agent", usage=None):
        """finish a step with one of its outcomes (label, or 1-based number). data: variables to keep (merged into run data)."""
        t = self._tok(step_id); opts = self.options(step_id); p = self._proc(t); n = p.nodes[t["node"]]
        o = self._pick(opts, outcome)
        if o is None:
            raise ProcessError(f"unknown outcome {outcome!r} for {p.label(n['id'])!r}; allowed: " + "; ".join(x["label"] for x in opts))
        _jsonable(data, "data")
        self.s["data"].update(data or {})
        for k, v in o["sets"].items():
            if v is None: self.s["data"].pop(k, None)
            else: self.s["data"][k] = v
        rec = {"step": step_id, "node": n["id"], "name": p.label(n["id"]), "outcome": o["label"], "summary": summary, "by": by}
        self.s["history"].append(rec)
        emit(self.log, {"type": "step", "session": self.s.get("session"), "run": self.s.get("run"), "process": p.id, **rec, **(usage or {})})
        if o.get("event_sub"):  # an event subprocess of an enclosing scope starts
            outer = t["stack"][:o["level"]]
            if o["interrupting"]: self._kill(outer)
            self._enter(o["proc"], self.defs.processes[o["proc"]].nodes[o["event_sub"]], outer)
            if not o["interrupting"]: self._requeue(t)  # the step stays, behind the new branch
        elif o["boundary"]:
            lv = o.get("level")
            bp = t["proc"] if lv is None else o["proc"]
            bn = self.defs.processes[bp].nodes[o["boundary"]]
            outer = t["stack"] if lv is None else t["stack"][:lv]
            if bn["interrupting"]:
                if lv is None: self.s["tokens"].remove(t)
                else: self._kill(t["stack"][:lv + 1])  # the whole subprocess / called process instance stops
                self._leave(bp, bn, outer)
            else:
                if bn["out"]: self._leave(bp, bn, outer)
                self._requeue(t)  # the step stays, behind the new branch
        else:
            self.s["tokens"].remove(t)
            if o.get("fork"):  # "done": every outgoing flow (several unconditioned flows = parallel fork); none = end of branch
                for f in o["flows"]: self._spawn(t["proc"], p.flows[f]["dst"], t["stack"], via=f)
                if not o["flows"]: self._scope_done(t, {"id": n["id"], "scope": n["scope"], "event": None})
            else:
                self._spawn(t["proc"], p.flows[o["flows"][-1]]["dst"], t["stack"], via=o["flows"][-1])
        self._advance()
        return self.active()

    def _requeue(self, t):
        """a step that stays active goes to the back of the queue (others get their turn)"""
        self.s["tokens"].remove(t); self.s["tokens"].append(t)

    @staticmethod
    def _pick(opts, outcome):
        """by label first (a label may be a number), else a 1-based number"""
        norm = lambda s: re.sub(r"\s+", " ", str(s).strip().lower())
        hit = [o for o in opts if norm(o["label"]) == norm(outcome)]
        if hit: return hit[0]
        if (isinstance(outcome, int) and not isinstance(outcome, bool)) or (isinstance(outcome, str) and outcome.strip().isdigit()):
            i = int(outcome) - 1
            return opts[i] if 0 <= i < len(opts) else None
        return None

    # what the agent sees -----------------------------------------------------------------------------------------------------
    def outline(self, proc_id=None, limit=40):
        """the whole route in short: each step with its outcomes and where they lead"""
        pid = proc_id or self.s["process"]
        p = self.defs.processes[pid]
        lines, seen = [], set()
        queue = [self.s["start"]] if pid == self.s["process"] and self.s.get("start") else list(p.starts(strict=False))
        while queue and len(lines) < limit:
            nid = queue.pop(0)
            if nid in seen: continue
            seen.add(nid); n = p.nodes[nid]
            flows = list(n["out"]) + [f for b in n["boundary"] for f in p.nodes[b]["out"]]
            queue += [p.flows[f]["dst"] for f in flows]
            if n["kind"] in TASKS or n["kind"] in ("callActivity", "subProcess") or (n["kind"] == "exclusiveGateway" and len(n["out"]) > 1 and
                                                                                    not any(p.nodes[p.flows[f]["src"]]["kind"] in TASKS for f in n["inn"])):
                fake = {"id": "_", "proc": p.id, "node": nid, "stack": [], "wait": True}
                self.s["tokens"].append(fake)
                try: opts = [o for o in self.options("_") if o.get("level") is None]
                finally: self.s["tokens"].remove(fake)
                lane = f" [{n['lane']}]" if n["lane"] else ""
                lines.append(f"- {p.label(nid)}{lane}: " + "; ".join(f"{o['label']} → {o['to']}" for o in opts))
        if any(q not in seen for q in queue): lines.append("- …")
        for es in p.event_subs(None):
            sn = p.nodes[p.starts(es["id"])[0]]
            lines.append(f"- at any step, {sn['event']}: {sn['name'] or p.label(es['id'])} → {p.label(es['id'])}, then {self._next(p, sn['out'])}")
        return "\n".join(lines)

    def brief(self, step_id, history=8):
        """the text to give the agent for this step"""
        t = self._tok(step_id); p = self._proc(t); n = p.nodes[t["node"]]; st = self._step(t)
        L = [f"Process: {p.name}"]
        if p.doc: L.append(p.doc)
        if p.instruction: L.append(p.instruction)
        done = self.s["history"][-history:]
        if done:
            L += ["", "Done so far:"] + [f"- {h['name']} → {h['outcome']}" + (f": {h['summary']}" if h["summary"] else "") for h in done]
        if self.s["data"]:
            L += ["", "Process data: " + json.dumps(self.s["data"], ensure_ascii=False, default=str)]
        lane = f" (lane: {n['lane']})" if n["lane"] else ""
        what = {"decision": "Decide", "intermediateCatchEvent": "Wait for", "intermediateThrowEvent": "Send", "receiveTask": "Wait for"}.get(st["kind"], "Step")
        L += ["", f"Now — {what}: {st['name']}{lane}"]
        before = [h for h in self.s["history"] if h["node"] == n["id"]]
        if before:  # a loop: say so plainly, weak models repeat the same outcome otherwise
            L.append(f"(this step was done {len(before)} time(s) before, outcomes: " + ", ".join(h["outcome"] for h in before[-3:])
                     + "; take what happened since into account)")
        if n["called"] and n["called"] not in self.defs.processes: L.append(f"(calls process {n['called']!r}, not loaded: do it as one step)")
        if n["event"] and n["kind"] != "boundaryEvent": L.append(f"(event: {n['event']})")
        if n["doc"]: L.append(n["doc"])
        if n.get("instruction"): L.append(n["instruction"])
        L += ["", "Outcomes — finish the step with process_complete, outcome = one of:"]
        L += [f"- \"{o['label']}\" → next: {o['to'] or 'end of branch'}" for o in st["options"]]
        L += ["", "Whole process:", self.outline(t["proc"])]
        return "\n".join(L)


def step_tools(props):
    """tool names a step allows: extension property "tools" = names separated by commas or spaces; None if the step does not say"""
    v = (props or {}).get("tools")
    return None if v is None else [x for x in re.split(r"[,\s]+", v) if x]


# tools for the agent -------------------------------------------------------------------------------------------------------
COMPLETE = "process_complete"


class ProcessTools:
    """process_complete for one step: the outcome is an enum of that step's labels. Stops the tool loop when called."""

    def __init__(self, run, step_id, stats=None):
        self.run, self.step = run, step_id
        self.labels = [o["label"] for o in run.options(step_id)]
        self.result, self.stop = None, False
        self.stats = {"llm_steps": 0, "llm_in": 0, "llm_out": 0}

    @property
    def names(self): return [COMPLETE]

    def _schema(self):
        return {"type": "object", "properties": {
            "outcome": {"type": "string", "enum": self.labels, "description": "how the step ended"},
            "summary": {"type": "string", "description": "one or two sentences: what was done and found"},
            "data": {"type": "object", "description": "values later steps need (optional)"}},
            "required": ["outcome", "summary"], "additionalProperties": False}

    DESC = ("Finish the current process step with one of its outcomes; the process then moves on. Call it once, on its own, "
            "after you have the results of any other tools.")

    def anthropic(self): return [{"name": COMPLETE, "description": self.DESC, "input_schema": self._schema()}]

    def openai(self): return [{"type": "function", "function": {"name": COMPLETE, "description": self.DESC, "parameters": self._schema()}}]

    def call(self, name, args):
        if name != COMPLETE: return f"error: unknown tool {name!r}", True
        try:
            if isinstance(args, str): args = json.loads(args or "{}")
        except json.JSONDecodeError as e:
            return f"error: arguments are not JSON: {e}", True
        if args is None: args = {}
        if not isinstance(args, dict): return "error: arguments must be a JSON object: {\"outcome\": ..., \"summary\": ...}", True
        if self.result is not None: return "error: this step is already complete", True
        o = args.get("outcome")
        if Run._pick(self.run.options(self.step), o) is None:
            return "error: outcome must be one of: " + "; ".join(f'"{x}"' for x in self.labels), True
        data = args.get("data") if isinstance(args.get("data"), dict) else None
        self.result = {"outcome": o, "summary": str(args.get("summary") or ""), "data": data}
        self.stop = True
        return f"step complete: {o}", False

    def count_llm(self, response):
        i, o, _, _ = usage_of(response); self.stats["llm_steps"] += 1; self.stats["llm_in"] += i; self.stats["llm_out"] += o

    def finish(self, answer): pass


class Toolbox:
    """several tool sets as one for the loops: specs concatenated, calls routed by name, counting and stopping passed through"""

    SOLO = {COMPLETE}  # must be the only call of its model turn: the model has to read other tools' results first

    def __init__(self, *parts):
        self.parts = [p for p in parts if p is not None]
        self._turn, self._closed = None, False

    def anthropic(self): return [s for p in self.parts for s in p.anthropic()]

    def openai(self): return [s for p in self.parts for s in p.openai()]

    def call(self, name, args):
        if self._turn is not None:
            if self._closed:
                return "not run: process_complete already finished this step", True
            if name in self.SOLO and self._turn:
                return f"error: call {name} on its own, in your next turn, after reading the results above", True
            self._turn.append(name)
        for p in self.parts:
            if name in p.names:
                r = p.call(name, args)
                if name in self.SOLO and not r[1] and self._turn is not None: self._closed = True
                return r
        return f"error: unknown tool {name!r}; available: {', '.join(n for p in self.parts for n in p.names)}", True

    @property
    def stop(self): return any(getattr(p, "stop", False) for p in self.parts)

    def count_llm(self, response):
        for p in self.parts:
            if hasattr(p, "count_llm"): p.count_llm(response)

    def new_turn(self):
        self._turn, self._closed = [], False
        for p in self.parts:
            if hasattr(p, "new_turn"): p.new_turn()

    def finish(self, answer):
        for p in self.parts:
            if hasattr(p, "finish"): p.finish(answer)


def run_process(send, run, loop, tools=None, delegate=None, max_steps=100, nudge=1, loop_steps=8):
    """walk the run to its end. For each active step (longest waiting first): delegate(step, run) -> None (the agent does it) or
    (outcome, summary[, data]) for a human or a service; else a fresh conversation with run.brief() and the tools:
    process_complete + tools(step) (e.g. [MemoryTools(ix)], made new per step; step["tools"] = names the BPMN allows for the
    step, extension property "tools", None if it does not say). Tool sets with a `tags` dict get the run and step ids (their log
    lines are then counted inside the step's tokens, not twice); a MemoryTools without a session takes the run's.
    loop: bitskitten.llm.run_anthropic or run_openai; loop_steps: its max_steps per conversation. -> the run's status ("completed",
    "failed", "deadlock"), or "stuck" (the agent ended without process_complete after `nudge` reminders) or "max_steps": then
    the run is still running and run_process can be called again."""
    for _ in range(max_steps):
        steps = run.active()
        if run.done or not steps: return run.s["status"]
        s = steps[0]
        r = delegate(s, run) if delegate else None
        if r is not None:
            run.complete(s["id"], *r, by="delegate"); continue
        pt = ProcessTools(run, s["id"])
        parts = list(tools(s)) if tools else []
        for x in parts:
            if isinstance(getattr(x, "tags", None), dict): x.tags.update(run=run.s.get("run"), step=s["id"])
            if hasattr(x, "session") and x.session is None: x.session = run.s.get("session")
        box = Toolbox(pt, *parts)
        msgs = [{"role": "user", "content": run.brief(s["id"])}]
        loop(send, msgs, box, max_steps=loop_steps)
        for _ in range(nudge):
            if pt.result: break
            msgs.append({"role": "user", "content": "Finish the step: call process_complete with outcome one of: "
                                                    + "; ".join(f'"{x}"' for x in pt.labels)})
            loop(send, msgs, box, max_steps=loop_steps)
        if not pt.result: return "stuck"
        run.complete(s["id"], pt.result["outcome"], pt.result["summary"], pt.result["data"], usage=dict(pt.stats))
    return run.s["status"] if run.done else "max_steps"
