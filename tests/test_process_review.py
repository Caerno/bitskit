"""Cases from the code review of 29.11.2026 (737bf41): scopes, joins, errors, terminate, labels, instructions, the loops, the report.
Each test was red on 737bf41."""
import json, datetime, pytest
from bitskitten.process import load, Run, ProcessError, ProcessTools, Toolbox, run_process
from bitskitten.llm.tools import MemoryTools, run_anthropic, run_openai
from bitskitten.llm.report import summary
from test_process import bpmn, proc, flow


def T(i, name=None): return f'<bpmn:task id="{i}" name="{name or i}"/>'


def names(run): return sorted(s["name"] for s in run.active())


def do(run, node, outcome="done"):
    s = next(x for x in run.active() if x["node"] == node or x["name"] == node)
    run.complete(s["id"], outcome)


def start_end(*mid):
    """s -> mid... -> e"""
    ids = ["s", *mid, "e"]
    return ('<bpmn:startEvent id="s"/>' + "".join(T(m) for m in mid) + '<bpmn:endEvent id="e"/>'
            + "".join(flow(f"f{i}", a, b) for i, (a, b) in enumerate(zip(ids, ids[1:]))))


# 1 -----------------------------------------------------------------------------------------------------------------------------
def test_digit_label_is_a_label_before_a_number(tmp_path):
    body = ('<bpmn:startEvent id="s"/>' + T("t", "Triage") + '<bpmn:exclusiveGateway id="g"/>' + T("p2", "P2 work") + T("p1", "P1 work")
            + '<bpmn:endEvent id="e"/>' + flow("f0", "s", "t") + flow("f1", "t", "g") + flow("f2", "g", "p2", "2") + flow("f3", "g", "p1", "1")
            + flow("f4", "p1", "e") + flow("f5", "p2", "e"))
    f = bpmn(tmp_path, "h.bpmn", proc("p", body))
    r = Run(load(f)); r.complete(r.active()[0]["id"], "1"); assert names(r) == ["P1 work"]
    r = Run(load(f)); pt = ProcessTools(r, r.active()[0]["id"]); pt.call("process_complete", {"outcome": "2", "summary": ""})
    r.complete(r.active()[0]["id"], pt.result["outcome"]); assert names(r) == ["P2 work"]
    r = Run(load(f)); r.complete(r.active()[0]["id"], 2); assert names(r) == ["P2 work"]  # an int matches the label "2" too


# 2, 3 --------------------------------------------------------------------------------------------------------------------------
def test_error_end_stops_the_whole_subprocess(tmp_path):
    sub = ('<bpmn:subProcess id="sp" name="Inner"><bpmn:startEvent id="is"/><bpmn:parallelGateway id="ifk"/>' + T("ia") + T("ib")
           + '<bpmn:endEvent id="ie"/><bpmn:endEvent id="ix"><bpmn:errorEventDefinition/></bpmn:endEvent>'
           + flow("i0", "is", "ifk") + flow("i1", "ifk", "ia") + flow("i2", "ifk", "ib") + flow("i3", "ia", "ix") + flow("i4", "ib", "ie")
           + '</bpmn:subProcess><bpmn:boundaryEvent id="eb" attachedToRef="sp"><bpmn:errorEventDefinition/></bpmn:boundaryEvent>')
    body = ('<bpmn:startEvent id="s"/>' + sub + T("h", "Handle") + T("n", "Normal") + '<bpmn:endEvent id="e"/>' + flow("f0", "s", "sp")
            + flow("f1", "sp", "n") + flow("f2", "eb", "h") + flow("f3", "h", "e") + flow("f4", "n", "e"))
    r = Run(load(bpmn(tmp_path, "d.bpmn", proc("p", body))))
    do(r, "ia")
    assert names(r) == ["Handle"]  # ib is gone with its subprocess


def test_error_goes_up_the_call_stack_or_fails_the_run(tmp_path):
    child = proc("child", '<bpmn:startEvent id="cs"/><bpmn:subProcess id="csp"><bpmn:startEvent id="is"/>' + T("it", "Inner")
                 + '<bpmn:endEvent id="ix"><bpmn:errorEventDefinition/></bpmn:endEvent>' + flow("i0", "is", "it") + flow("i1", "it", "ix")
                 + '</bpmn:subProcess>' + T("after_child", "After inner") + '<bpmn:endEvent id="ce"/>' + flow("c0", "cs", "csp")
                 + flow("c1", "csp", "after_child") + flow("c2", "after_child", "ce"), 'isExecutable="false"')
    parent = proc("parent", '<bpmn:startEvent id="s"/><bpmn:callActivity id="call" name="Call" calledElement="child"/>'
                  '<bpmn:boundaryEvent id="err" attachedToRef="call"><bpmn:errorEventDefinition/></bpmn:boundaryEvent>'
                  + T("fix", "Handle error") + T("ok", "After call") + '<bpmn:endEvent id="e"/>' + flow("p0", "s", "call")
                  + flow("p1", "call", "ok") + flow("p2", "err", "fix") + flow("p3", "fix", "e") + flow("p4", "ok", "e"))
    defs = load(bpmn(tmp_path, "p.bpmn", parent), bpmn(tmp_path, "c.bpmn", child))
    r = Run(defs); do(r, "Inner"); assert names(r) == ["Handle error"]
    r = Run(defs, "child"); do(r, "Inner")  # nobody catches it
    assert r.s["status"] == "failed" and r.done and not r.active()


def test_error_event_subprocess_catches_the_error(tmp_path):
    body = (start_end("a").replace('<bpmn:endEvent id="e"/>', '<bpmn:endEvent id="e"><bpmn:errorEventDefinition/></bpmn:endEvent>')
            + '<bpmn:subProcess id="es" name="On error" triggeredByEvent="true"><bpmn:startEvent id="ess"><bpmn:errorEventDefinition/>'
            '</bpmn:startEvent>' + T("cleanup", "Clean up") + '<bpmn:endEvent id="ese"/>' + flow("g1", "ess", "cleanup")
            + flow("g2", "cleanup", "ese") + '</bpmn:subProcess>')
    r = Run(load(bpmn(tmp_path, "ee.bpmn", proc("p", body))))
    do(r, "a"); assert names(r) == ["Clean up"]
    do(r, "Clean up"); assert r.s["status"] == "completed"


# 4 -----------------------------------------------------------------------------------------------------------------------------
def test_terminate_in_subprocess_clears_joins_and_nested_tokens(tmp_path):
    sub = ('<bpmn:subProcess id="sp" name="Inner"><bpmn:startEvent id="is"/><bpmn:parallelGateway id="ifk"/>' + T("ia") + T("ib")
           + '<bpmn:parallelGateway id="ij"/><bpmn:endEvent id="ie"/><bpmn:endEvent id="it"><bpmn:terminateEventDefinition/></bpmn:endEvent>'
           + '<bpmn:exclusiveGateway id="ig"/>' + flow("i0", "is", "ifk") + flow("i1", "ifk", "ia") + flow("i2", "ifk", "ib")
           + flow("i3", "ia", "ig") + flow("i3b", "ig", "ij", "go") + flow("i3c", "ig", "it", "abort") + flow("i4", "ib", "ij")
           + flow("i5", "ij", "ie") + '</bpmn:subProcess>')
    body = ('<bpmn:startEvent id="s"/>' + sub + T("chk", "Check") + '<bpmn:exclusiveGateway id="g"/><bpmn:endEvent id="e"/>'
            + flow("f0", "s", "sp") + flow("f1", "sp", "chk") + flow("f1b", "chk", "g") + flow("f2", "g", "e", "ok") + flow("f3", "g", "sp", "again"))
    r = Run(load(bpmn(tmp_path, "c.bpmn", proc("p", body))))
    do(r, "ib"); do(r, "ia", "abort")
    assert names(r) == ["Check"] and r.s["joins"] == {}
    do(r, "Check", "again"); do(r, "ia", "go")
    assert names(r) == ["ib"]  # the join waits for ib this time
    do(r, "ib"); assert names(r) == ["Check"]

    inner = ('<bpmn:subProcess id="sp2" name="Nested"><bpmn:startEvent id="ns"/>' + T("nt", "Nested task") + '<bpmn:endEvent id="ne"/>'
             + flow("n0", "ns", "nt") + flow("n1", "nt", "ne") + '</bpmn:subProcess>')
    sub = ('<bpmn:subProcess id="sp" name="Inner"><bpmn:startEvent id="is"/><bpmn:parallelGateway id="ifk"/>' + T("ia") + inner
           + '<bpmn:endEvent id="it"><bpmn:terminateEventDefinition/></bpmn:endEvent><bpmn:endEvent id="ie"/>' + flow("i0", "is", "ifk")
           + flow("i1", "ifk", "ia") + flow("i2", "ifk", "sp2") + flow("i3", "ia", "it") + flow("i4", "sp2", "ie") + '</bpmn:subProcess>')
    body = ('<bpmn:startEvent id="s"/>' + sub + T("after", "After") + '<bpmn:endEvent id="e"/>' + flow("f0", "s", "sp")
            + flow("f1", "sp", "after") + flow("f2", "after", "e"))
    r = Run(load(bpmn(tmp_path, "c2.bpmn", proc("p", body))))
    do(r, "ia"); assert names(r) == ["After"]


# 5 -----------------------------------------------------------------------------------------------------------------------------
def test_deadlock_and_implicit_ends_are_not_completed(tmp_path):
    body = ('<bpmn:startEvent id="s"/><bpmn:parallelGateway id="fk"/>' + T("a") + T("b") + '<bpmn:parallelGateway id="j"/>' + T("c")
            + '<bpmn:exclusiveGateway id="g"/><bpmn:endEvent id="e"/>' + flow("f0", "s", "fk") + flow("f1", "fk", "a") + flow("f2", "fk", "b")
            + flow("f3", "a", "j") + flow("f4", "b", "j") + flow("f5", "j", "c") + flow("f6", "c", "g") + flow("f7", "g", "e", "ok")
            + flow("f8", "g", "j", "again"))
    r = Run(load(bpmn(tmp_path, "a.bpmn", proc("p", body))))
    do(r, "a"); do(r, "b")
    assert r.s["status"] == "deadlock" and r.done

    sub = ('<bpmn:subProcess id="sp" name="Inner"><bpmn:startEvent id="is"/>' + T("ia", "Inner") + '<bpmn:boundaryEvent id="tb" '
           'attachedToRef="ia"><bpmn:timerEventDefinition/></bpmn:boundaryEvent><bpmn:endEvent id="ie"/>' + flow("i0", "is", "ia")
           + flow("i1", "ia", "ie") + '</bpmn:subProcess>')
    body = ('<bpmn:startEvent id="s"/>' + sub + T("after", "After") + '<bpmn:endEvent id="e"/>' + flow("f0", "s", "sp")
            + flow("f1", "sp", "after") + flow("f2", "after", "e"))
    r = Run(load(bpmn(tmp_path, "k.bpmn", proc("p", body))))
    do(r, "Inner", "timer: tb")  # a boundary with no outgoing flow ends the branch; the subprocess then completes
    assert names(r) == ["After"]


# 6, 7, 23 ----------------------------------------------------------------------------------------------------------------------
def test_process_tools_odd_args_alone_in_a_loop_and_solo_both_ways(tmp_path):
    r = Run(load(bpmn(tmp_path, "pt.bpmn", proc("p", start_end("a")))))
    pt = ProcessTools(r, r.active()[0]["id"])
    for a in ("[1]", '"x"', [1], "x y"):
        text, err = pt.call("process_complete", a); assert err and pt.result is None
    ok = {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [{"id": "c", "type": "function", "function": {
        "name": "process_complete", "arguments": '{"outcome":"done","summary":"x"}'}}]}}]}
    run_openai(lambda m, t: ok, [{"role": "user", "content": "x"}], pt)  # no Toolbox around it
    assert pt.result["outcome"] == "done"

    class Other:
        names, ran = ["memory_search"], 0
        def anthropic(self): return []
        def call(self, n, a): Other.ran += 1; return "found", False
    box = Toolbox(ProcessTools(r, r.active()[0]["id"]), Other())
    send = lambda m, t: {"content": [{"type": "tool_use", "id": "u1", "name": "process_complete", "input": {"outcome": "done", "summary": "x"}},
                                     {"type": "tool_use", "id": "u2", "name": "memory_search", "input": {"query": "q"}}]}
    _, trace = run_anthropic(send, [{"role": "user", "content": "x"}], box)
    assert Other.ran == 0 and trace[1]["is_error"]


# 8, 18 -------------------------------------------------------------------------------------------------------------------------
def test_stuck_and_max_steps_do_not_stick_and_no_starvation(tmp_path):
    r = Run(load(bpmn(tmp_path, "j.bpmn", proc("p", start_end("a")))))
    assert run_process(lambda m, t: {"choices": [{"message": {"role": "assistant", "content": "hm"}}]}, r, run_openai) == "stuck"
    r.complete(r.active()[0]["id"]); assert r.s["status"] == "completed"
    ok = lambda m, t: {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [{"id": "c", "type": "function",
                       "function": {"name": "process_complete", "arguments": '{"outcome":"done","summary":"x"}'}}]}}]}
    r = Run(load(bpmn(tmp_path, "j2.bpmn", proc("p", start_end("a", "b")))))
    assert run_process(ok, r, run_openai, max_steps=1) == "max_steps"
    assert run_process(ok, r, run_openai) == "completed"

    body = ('<bpmn:startEvent id="s"/>' + T("w", "Work") + '<bpmn:boundaryEvent id="nb" name="Remind" attachedToRef="w" cancelActivity="false">'
            '<bpmn:timerEventDefinition/></bpmn:boundaryEvent>' + T("r", "Send reminder") + '<bpmn:endEvent id="e"/><bpmn:endEvent id="e2"/>'
            + flow("f0", "s", "w") + flow("f1", "w", "e") + flow("f2", "nb", "r") + flow("f3", "r", "e2"))
    r = Run(load(bpmn(tmp_path, "ni.bpmn", proc("p", body))))
    r.complete(r.active()[0]["id"], "timer: Remind")
    assert [s["name"] for s in r.active()] == ["Send reminder", "Work"]  # the reminder gets its turn first


# 9, 10 -------------------------------------------------------------------------------------------------------------------------
def test_markdown_code_fences_and_h1_title(tmp_path):
    (tmp_path / "g.md").write_text("# Guide\nGeneral.\n\n## Deploy\nRun:\n```bash\n# build first\nmake build\n```\nThen check.\n\n## Other\nx\n")
    prop = lambda v: f'<bpmn:extensionElements><zeebe:properties><zeebe:property name="instruction" value="{v}"/></zeebe:properties></bpmn:extensionElements>'
    body = '<bpmn:startEvent id="s"/>' + T("dep", "Deploy") + '<bpmn:endEvent id="e"/>' + flow("f0", "s", "dep") + flow("f1", "dep", "e")
    p = load(bpmn(tmp_path, "m.bpmn", f'<bpmn:process id="p" isExecutable="true">{prop("g.md")}{body}</bpmn:process>')).processes["p"]
    assert p.instruction == "General."
    assert p.nodes["dep"]["instruction"].endswith("make build\n```\nThen check.")
    with pytest.raises(ProcessError, match="no heading"):
        load(bpmn(tmp_path, "m3.bpmn", proc("p", '<bpmn:startEvent id="s"/><bpmn:task id="dep" name="Deploy">' + prop("g.md#build first")
                                            + '</bpmn:task>' + flow("f0", "s", "dep"))))


# 11 ----------------------------------------------------------------------------------------------------------------------------
def test_data_loop_through_link_or_empty_subprocess_asks_the_agent(tmp_path):
    tail = {"link": '<bpmn:intermediateThrowEvent id="lt"><bpmn:linkEventDefinition name="back"/></bpmn:intermediateThrowEvent>'
                    '<bpmn:intermediateCatchEvent id="lc"><bpmn:linkEventDefinition name="back"/></bpmn:intermediateCatchEvent>' + flow("f5", "lc", "m"),
            "sub": '<bpmn:subProcess id="lt" name="Pass"><bpmn:startEvent id="is"/><bpmn:endEvent id="ie"/>' + flow("i0", "is", "ie")
                   + '</bpmn:subProcess>' + flow("f5", "lt", "m")}
    for k, extra in tail.items():
        body = ('<bpmn:startEvent id="s"/>' + T("t", "Read") + '<bpmn:exclusiveGateway id="m"/><bpmn:exclusiveGateway id="g" name="Again?"/>'
                '<bpmn:endEvent id="e"/>' + extra + flow("f0", "s", "t") + flow("f1", "t", "m") + flow("f2", "m", "g")
                + flow("f3", "g", "lt", cond='=x = "yes"') + flow("f4", "g", "e", cond='=x = "no"'))
        r = Run(load(bpmn(tmp_path, f"i_{k}.bpmn", proc("p", body))), data={"x": "yes"})
        r.complete(r.active()[0]["id"])
        assert names(r) == ["Again?"], k


# 12, 13 ------------------------------------------------------------------------------------------------------------------------
def test_join_waits_per_flow_and_subprocess_instances_apart(tmp_path):
    body = ('<bpmn:startEvent id="s"/><bpmn:parallelGateway id="fk"/><bpmn:parallelGateway id="fk2"/>' + T("x") + T("y") + T("b")
            + '<bpmn:exclusiveGateway id="m"/><bpmn:parallelGateway id="j"/>' + T("c") + '<bpmn:endEvent id="e"/>'
            + flow("f0", "s", "fk") + flow("f1", "fk", "fk2") + flow("f2", "fk", "b") + flow("f3", "fk2", "x") + flow("f4", "fk2", "y")
            + flow("f5", "x", "m") + flow("f6", "y", "m") + flow("f7", "m", "j") + flow("f8", "b", "j") + flow("f9", "j", "c") + flow("f10", "c", "e"))
    r = Run(load(bpmn(tmp_path, "b.bpmn", proc("p", body))))
    do(r, "x"); do(r, "y"); assert names(r) == ["b"]
    do(r, "b"); assert names(r) == ["c"]

    sub = ('<bpmn:subProcess id="sp" name="Inner"><bpmn:startEvent id="is"/>' + T("ia", "Inner") + '<bpmn:endEvent id="ie"/>'
           + flow("i0", "is", "ia") + flow("i1", "ia", "ie") + '</bpmn:subProcess>')
    body = ('<bpmn:startEvent id="s"/><bpmn:parallelGateway id="fk"/>' + sub + T("after", "After") + '<bpmn:endEvent id="e"/>'
            + flow("f0", "s", "fk") + flow("f1", "fk", "sp") + flow("f2", "fk", "sp") + flow("f3", "sp", "after") + flow("f4", "after", "e"))
    r = Run(load(bpmn(tmp_path, "pp.bpmn", proc("p", body))))
    do(r, "Inner"); assert names(r) == ["After", "Inner"]  # the first instance is done, the second still runs
    do(r, "Inner"); assert names(r) == ["After", "After"]


# 14, 15, 16 --------------------------------------------------------------------------------------------------------------------
def test_two_untriggered_starts_need_a_choice(tmp_path):
    body = ('<bpmn:startEvent id="s1"/><bpmn:startEvent id="s2"/>' + T("a") + T("b") + '<bpmn:endEvent id="e"/>' + flow("f1", "s1", "a")
            + flow("f2", "s2", "b") + flow("f3", "a", "e") + flow("f4", "b", "e"))
    d = load(bpmn(tmp_path, "f.bpmn", proc("p", body)))
    with pytest.raises(ProcessError, match="start="): Run(d)
    r = Run(d, start="s2"); assert names(r) == ["b"] and "- b" in r.brief(r.active()[0]["id"])


def test_event_subprocess_is_an_outcome_of_every_step(tmp_path):
    body = (start_end("a", "b") + '<bpmn:subProcess id="es" name="Expulsion" triggeredByEvent="true"><bpmn:startEvent id="ess" name="Expelled">'
            '<bpmn:messageEventDefinition/></bpmn:startEvent><bpmn:endEvent id="ese" name="Stopped"/>' + flow("g1", "ess", "ese") + '</bpmn:subProcess>')
    d = load(bpmn(tmp_path, "g.bpmn", proc("p", body)))
    r = Run(d); s = r.active()[0]
    assert "message: Expelled (Expulsion)" in [o["label"] for o in s["options"]]
    assert "at any step, message: Expelled" in r.brief(s["id"])
    r.complete(s["id"], "message: Expelled (Expulsion)")
    assert r.s["status"] == "completed" and not r.active()
    nonint = body.replace('<bpmn:startEvent id="ess"', '<bpmn:startEvent id="ess" isInterrupting="false"').replace(
        '<bpmn:endEvent id="ese" name="Stopped"/>', T("n", "Notify") + '<bpmn:endEvent id="ese" name="Stopped"/>').replace(
        flow("g1", "ess", "ese"), flow("g1", "ess", "n") + flow("g2", "n", "ese"))
    r = Run(load(bpmn(tmp_path, "g2.bpmn", proc("p", nonint))))
    r.complete(r.active()[0]["id"], "message: Expelled (Expulsion)")
    assert names(r) == ["Notify", "a"]


def test_boundary_of_the_enclosing_subprocess_is_offered_inside(tmp_path):
    sub = ('<bpmn:subProcess id="sp" name="Inner"><bpmn:startEvent id="is"/>' + T("ia", "Inner step") + '<bpmn:endEvent id="ie"/>'
           + flow("i0", "is", "ia") + flow("i1", "ia", "ie") + '</bpmn:subProcess>'
           '<bpmn:boundaryEvent id="tb" name="2 days" attachedToRef="sp"><bpmn:timerEventDefinition/></bpmn:boundaryEvent>')
    body = ('<bpmn:startEvent id="s"/>' + sub + T("late", "Escalate") + '<bpmn:endEvent id="e"/>' + flow("f0", "s", "sp")
            + flow("f1", "sp", "e") + flow("f2", "tb", "late") + flow("f3", "late", "e"))
    r = Run(load(bpmn(tmp_path, "l.bpmn", proc("p", body))))
    do(r, "Inner step", "timer: 2 days (Inner)")
    assert names(r) == ["Escalate"]


# 17 ----------------------------------------------------------------------------------------------------------------------------
def test_conditional_flows_from_a_task_keep_the_unconditioned_one(tmp_path):
    body = ('<bpmn:startEvent id="s"/>' + T("t", "Review") + T("a", "Always notify") + T("b", "Fix") + '<bpmn:endEvent id="e"/>'
            + flow("f0", "s", "t") + flow("f1", "t", "a") + flow("f2", "t", "b", cond='=result = "bad"') + flow("f3", "a", "e") + flow("f4", "b", "e"))
    f = bpmn(tmp_path, "q.bpmn", proc("p", body))
    r = Run(load(f)); assert [o["label"] for o in r.active()[0]["options"]] == ["bad", "none of the conditions"]
    do(r, "Review", "bad"); assert names(r) == ["Always notify", "Fix"] and r.data == {"result": "bad"}
    r = Run(load(f)); do(r, "Review", "none of the conditions"); assert names(r) == ["Always notify"]


# 19, 20, 21 --------------------------------------------------------------------------------------------------------------------
def test_data_is_json_next_is_not_exponential_state_checks_defs(tmp_path):
    f = bpmn(tmp_path, "v1.bpmn", proc("p", start_end("a")))
    with pytest.raises(ProcessError, match="JSON"): Run(load(f), data={"t": datetime.datetime(2026, 11, 29)})
    r = Run(load(f))
    with pytest.raises(ProcessError, match="JSON"): r.complete(r.active()[0]["id"], data={"t": {1, 2}})
    st = Run(load(f)).state()
    with pytest.raises(ProcessError, match="does not match"): Run.from_state(load(bpmn(tmp_path, "v2.bpmn", proc("p", start_end("b")))), st)

    nodes, flows, prev = '<bpmn:startEvent id="s"/>' + T("t", "Start work"), flow("f0", "s", "t"), "t"
    for i in range(12):
        nodes += f'<bpmn:parallelGateway id="fk{i}"/><bpmn:parallelGateway id="j{i}"/>'
        flows += flow(f"a{i}", prev, f"fk{i}") + flow(f"b{i}", f"fk{i}", f"j{i}") + flow(f"c{i}", f"fk{i}", f"j{i}"); prev = f"j{i}"
    nodes += T("z", "Last") + '<bpmn:endEvent id="e"/>'; flows += flow("fz", prev, "z") + flow("fe", "z", "e")
    r = Run(load(bpmn(tmp_path, "x.bpmn", proc("p", nodes + flows))))
    assert len(r.brief(r.active()[0]["id"])) < 2000


# nits --------------------------------------------------------------------------------------------------------------------------
def test_labels_unique_bool_data_and_load_checks(tmp_path):
    body = ('<bpmn:startEvent id="s"/>' + T("t", "Check") + '<bpmn:exclusiveGateway id="g"/>' + T("a", "A") + T("b", "B")
            + '<bpmn:endEvent id="e"/>' + flow("f0", "s", "t") + flow("f1", "t", "g") + flow("f2", "g", "a", "Done") + flow("f3", "g", "b", "done")
            + flow("e1", "a", "e") + flow("e2", "b", "e"))
    r = Run(load(bpmn(tmp_path, "u.bpmn", proc("p", body))))
    labs = [o["label"] for o in r.active()[0]["options"]]; assert len({x.lower() for x in labs}) == 2
    do(r, "Check", labs[1]); assert names(r) == ["B"]

    body = ('<bpmn:startEvent id="s"/><bpmn:exclusiveGateway id="g" default="fb"/>' + T("a", "Yes path") + T("b", "Default path")
            + '<bpmn:endEvent id="e"/>' + flow("f0", "s", "g") + flow("fa", "g", "a", cond='=ok = "true"') + flow("fb", "g", "b")
            + flow("f1", "a", "e") + flow("f2", "b", "e"))
    assert names(Run(load(bpmn(tmp_path, "rb.bpmn", proc("p", body))), data={"ok": True})) == ["Yes path"]

    with pytest.raises(ProcessError, match="two elements"):
        load(bpmn(tmp_path, "s2.bpmn", proc("p", '<bpmn:startEvent id="s"/>' + T("a") + T("a", "A again") + flow("f0", "s", "a"))))
    with pytest.raises(ProcessError, match="no catch event"):
        load(bpmn(tmp_path, "s3.bpmn", proc("p", '<bpmn:startEvent id="s"/><bpmn:intermediateThrowEvent id="lt"><bpmn:linkEventDefinition '
                                             'name="nowhere"/></bpmn:intermediateThrowEvent>' + flow("f0", "s", "lt"))))


# 22, 28, 29 --------------------------------------------------------------------------------------------------------------------
class FakeIndex:
    def __init__(self): self.log = []
    def search(self, q, page=1, session=None):
        return {"results": [{"pos": 1, "id": "a", "text": "Deploys run on Tuesday", "partial": False}], "abstain": False, "has_more": False, "page": page}
    def get(self, i): return None
    def log_event(self, r): self.log.append(r)


def test_report_counts_runs_and_tokens_once(tmp_path):
    f = bpmn(tmp_path, "t.bpmn", proc("p", start_end("a")))
    log, ix = [], FakeIndex(); ix.log = log
    calls = iter([{"content": [{"type": "tool_use", "id": "u1", "name": "memory_search", "input": {"query": "deploy"}}],
                   "usage": {"input_tokens": 600, "output_tokens": 20}},
                  {"content": [{"type": "tool_use", "id": "u2", "name": "process_complete", "input": {"outcome": "done", "summary": "x"}}],
                   "usage": {"input_tokens": 400, "output_tokens": 30}}])
    r = Run(load(f), log=log.append, session="s1")
    assert run_process(lambda m, t: next(calls), r, run_anthropic, tools=lambda s: [MemoryTools(ix, session="other")]) == "completed"
    for _ in range(2):
        r = Run(load(f), log=log.append); r.complete(r.active()[0]["id"])
    log.append({"type": "turn", "session": None, "llm_in": 50, "llm_out": 5})  # a plain Q&A conversation in the same log
    d = summary(log)
    assert d["llm_total"] == {"in": 1050, "out": 55}
    assert d["steps"]["processes"] == 3 and d["steps"]["repeated_in_run"] == 0


# 25 ----------------------------------------------------------------------------------------------------------------------------
def test_anthropic_stop_reasons():
    class Spy:
        names, ran = ["memory_search"], []
        def anthropic(self): return []
        def call(self, n, a): self.ran.append(a); return "ok", False
    seq = iter([{"stop_reason": "pause_turn", "content": [{"type": "text", "text": "…"}]},
                {"stop_reason": "max_tokens", "content": [{"type": "tool_use", "id": "u", "name": "memory_search", "input": {"query": "de"}}]},
                {"stop_reason": "refusal", "content": [{"type": "text", "text": "no"}]}])
    spy = Spy(); msgs = [{"role": "user", "content": "x"}]
    out, trace = run_anthropic(lambda m, t: next(seq), msgs, spy)
    assert out is None and spy.ran == [] and trace[0]["is_error"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "assistant", "user", "assistant"]
