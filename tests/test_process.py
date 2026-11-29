"""BPMN walk: the shipped examples, routing, scopes, instructions, the agent tool and the loop (fake model)."""
import json, os, pathlib, pytest
from bitskitten.process import load, Run, ProcessError, ProcessTools, run_process
from bitskitten.llm.tools import run_openai

from bitskitten.process import examples_dir
EX = pathlib.Path(examples_dir())
HEAD = ('<?xml version="1.0"?><bpmn:definitions xmlns:bpmn="http://www.omg.org/spec/BPMN/20100524/MODEL" '
        'xmlns:zeebe="http://camunda.org/schema/zeebe/1.0" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" id="d">')


def bpmn(tmp_path, name, *procs):
    f = tmp_path / name
    f.write_text(HEAD + "".join(procs) + "</bpmn:definitions>", encoding="utf-8"); return str(f)


def proc(pid, body, attrs='isExecutable="true"'):
    return f'<bpmn:process id="{pid}" {attrs}>{body}</bpmn:process>'


def flow(i, a, b, name="", cond=""):
    c = f'<bpmn:conditionExpression xsi:type="bpmn:tFormalExpression">{cond}</bpmn:conditionExpression>' if cond else ""
    return f'<bpmn:sequenceFlow id="{i}" name="{name}" sourceRef="{a}" targetRef="{b}">{c}</bpmn:sequenceFlow>'


def walk(run, *outcomes):
    """complete the first active step with each outcome in turn; -> names of the steps done"""
    names = []
    for o in outcomes:
        s = run.active()[0]; names.append(s["name"]); run.complete(s["id"], o)
    return names


def test_examples_load_and_every_link_resolves():
    for f in ("bug-fix.bpmn", "answer-from-memory.bpmn"):
        d = load(str(EX / f)); p = d.processes[d.main]
        assert p.instruction and "process decides" in p.instruction or "memory only" in p.instruction
        tasks = [n for n in p.nodes.values() if n["kind"] in ("task", "userTask", "sendTask")]
        assert tasks and all(n["instruction"] for n in tasks), [n["name"] for n in tasks if not n["instruction"]]
    d = load(str(EX))  # a folder: both processes
    assert set(d.processes) == {"bug_fix", "answer_from_memory"}


def test_bug_fix_happy_path_with_loops_and_parallel_join():
    run = Run(load(str(EX / "bug-fix.bpmn")))
    assert [o["label"] for o in run.active()[0]["options"]] == ["reproduced", "not reproduced"]
    ask = run.active()[0]; run.complete(ask["id"], "not reproduced")
    s = run.active()[0]
    assert s["name"] == "Ask the reporter" and [o["label"] for o in s["options"]] == ["details received", "timer: No reply in 3 days"]
    done = walk(run, "details received", "reproduced", "done", "done", "changes requested", "done", "approved")
    assert done == ["Ask the reporter", "Reproduce", "Find the cause", "Fix and add a test", "Review the fix", "Fix and add a test", "Review the fix"]
    assert sorted(x["name"] for x in run.active()) == ["Deploy", "Record the lesson"]
    lesson = next(x for x in run.active() if x["name"] == "Record the lesson"); run.complete(lesson["id"])
    assert not run.done and [x["name"] for x in run.active()] == ["Deploy"]
    run.complete(run.active()[0]["id"], "done")
    assert run.s["status"] == "completed" and run.s["ended"] == ["Fixed"] and run.active() == []


def test_bug_fix_error_boundary_terminates_the_parallel_branch():
    run = Run(load(str(EX / "bug-fix.bpmn")))
    walk(run, "reproduced", "done", "done", "approved")
    dep = next(x for x in run.active() if x["name"] == "Deploy")
    assert [o["label"] for o in dep["options"]] == ["done", "error: Deploy failed"]
    run.complete(dep["id"], "error: Deploy failed")
    assert {x["name"] for x in run.active()} == {"Record the lesson", "Roll back"}
    rb = next(x for x in run.active() if x["name"] == "Roll back"); run.complete(rb["id"])
    assert run.done and run.s["ended"] == ["Rolled back"] and run.active() == []   # terminate end took the lesson token too


def test_timer_outcome_and_numbers_as_outcomes():
    run = Run(load(str(EX / "bug-fix.bpmn")))
    run.complete(run.active()[0]["id"], 2)                     # 2 = "not reproduced"
    run.complete(run.active()[0]["id"], "Timer: no reply in 3 DAYS")
    assert run.done and run.s["ended"] == ["Closed: not reproduced"]
    with pytest.raises(ProcessError, match="no active step"): run.complete("t1", "done")


def test_conditions_set_data_default_flow_and_brief():
    run = Run(load(str(EX / "answer-from-memory.bpmn")))
    s = run.active()[0]
    assert [o["label"] for o in s["options"]] == ["clear", "unclear"]
    b = run.brief(s["id"])
    assert "Restate the question" in b and '"unclear" → next: userTask \'Clarify the question\', lane User' in b and "Whole process:" in b
    run.complete(s["id"], "unclear"); assert run.data["clarity"] == "unclear"
    c = run.active()[0]; assert c["kind"] == "userTask" and c["lane"] == "User"
    walk(run, "done", "clear")
    srch = run.active()[0]; assert [o["label"] for o in srch["options"]] == ["found", "not found"]
    run.complete(srch["id"], "found", summary="14 911 [03m-003]", data={"ids": ["03m-003"]})
    assert run.data == {"found": "found", "ids": ["03m-003"]}               # "clear" (default) dropped the stale clarity = "unclear"
    walk(run, "done"); assert run.s["ended"] == ["Answered"]
    with pytest.raises(ProcessError, match="allowed: found; not found"):
        r2 = Run(load(str(EX / "answer-from-memory.bpmn"))); walk(r2, "clear"); r2.complete(r2.active()[0]["id"], "maybe")


def test_state_round_trips_through_json_mid_run():
    d = load(str(EX / "bug-fix.bpmn"))
    a = Run(d); walk(a, "reproduced", "done", "done", "approved")
    b = Run.from_state(d, json.loads(json.dumps(a.state())))
    for r in (a, b):
        for x in sorted(r.active(), key=lambda x: x["name"]): r.complete(x["id"], "done")
    assert a.state() == b.state() and a.s["ended"] == ["Fixed"]


def test_gateway_routes_by_known_data_else_asks(tmp_path):
    body = ('<bpmn:startEvent id="s"/><bpmn:exclusiveGateway id="g" name="Which?"/><bpmn:task id="a" name="A"/><bpmn:task id="b" name="B"/>'
            '<bpmn:endEvent id="e"/>' + flow("f0", "s", "g") + flow("fa", "g", "a", cond='=x = "a"') + flow("fb", "g", "b", cond='=x = "b"')
            + flow("f1", "a", "e") + flow("f2", "b", "e"))
    d = load(bpmn(tmp_path, "g.bpmn", proc("p", body)))
    assert Run(d, data={"x": "b"}).active()[0]["name"] == "B"
    r = Run(d); s = r.active()[0]
    assert s["kind"] == "decision" and [o["label"] for o in s["options"]] == ["a", "b"]
    r.complete(s["id"], "a"); assert r.active()[0]["name"] == "A"


def test_gateway_chain_flattened(tmp_path):
    body = ('<bpmn:startEvent id="s"/><bpmn:task id="t" name="Check"/><bpmn:exclusiveGateway id="g1"/><bpmn:exclusiveGateway id="g2"/>'
            '<bpmn:task id="a" name="A"/><bpmn:task id="b" name="B"/><bpmn:task id="c" name="C"/><bpmn:endEvent id="e"/>'
            + flow("f0", "s", "t") + flow("f1", "t", "g1") + flow("f2", "g1", "a", "ok") + flow("f3", "g1", "g2", "problem")
            + flow("f4", "g2", "b", "small") + flow("f5", "g2", "c", "big") + "".join(flow(f"e{x}", x, "e") for x in "abc"))
    r = Run(load(bpmn(tmp_path, "c.bpmn", proc("p", body))))
    assert [o["label"] for o in r.active()[0]["options"]] == ["ok", "problem / small", "problem / big"]
    r.complete(r.active()[0]["id"], "problem / big"); assert r.active()[0]["name"] == "C"


def test_call_activity_across_files_and_error_end_to_boundary(tmp_path):
    child = proc("child", '<bpmn:startEvent id="cs"/><bpmn:task id="ct" name="Child work"/><bpmn:exclusiveGateway id="cg"/>'
                 '<bpmn:endEvent id="ce" name="ok"/><bpmn:endEvent id="cx" name="broken"><bpmn:errorEventDefinition/></bpmn:endEvent>'
                 + flow("c0", "cs", "ct") + flow("c1", "ct", "cg") + flow("c2", "cg", "ce", "fine") + flow("c3", "cg", "cx", "fail"), 'isExecutable="false"')
    parent = proc("parent", '<bpmn:startEvent id="s"/><bpmn:callActivity id="call" name="Do child"><bpmn:extensionElements>'
                  '<zeebe:calledElement processId="child"/></bpmn:extensionElements></bpmn:callActivity>'
                  '<bpmn:boundaryEvent id="err" attachedToRef="call"><bpmn:errorEventDefinition/></bpmn:boundaryEvent>'
                  '<bpmn:task id="after" name="After"/><bpmn:task id="fix" name="Handle error"/><bpmn:endEvent id="e"/>'
                  + flow("p0", "s", "call") + flow("p1", "call", "after") + flow("p2", "err", "fix") + flow("p3", "after", "e") + flow("p4", "fix", "e"))
    d = load(bpmn(tmp_path, "parent.bpmn", parent), bpmn(tmp_path, "child.bpmn", child))
    assert d.main == "parent"
    r = Run(d); s = r.active()[0]; assert (s["name"], s["depth"]) == ("Child work", 1)
    r.complete(s["id"], "fine"); assert r.active()[0]["name"] == "After"
    r = Run(d); r.complete(r.active()[0]["id"], "fail"); assert r.active()[0]["name"] == "Handle error"
    alone = Run(load(bpmn(tmp_path, "p2.bpmn", parent)))          # child not loaded: the call is one step
    assert alone.active()[0]["name"] == "Do child" and "not loaded" in alone.brief(alone.active()[0]["id"])


def test_embedded_subprocess_and_link_events(tmp_path):
    body = ('<bpmn:startEvent id="s"/><bpmn:subProcess id="sp" name="Inner"><bpmn:startEvent id="is"/><bpmn:task id="it" name="Inner task"/>'
            '<bpmn:endEvent id="ie"/>' + flow("i0", "is", "it") + flow("i1", "it", "ie") + '</bpmn:subProcess>'
            '<bpmn:intermediateThrowEvent id="lt"><bpmn:linkEventDefinition name="jump"/></bpmn:intermediateThrowEvent>'
            '<bpmn:intermediateCatchEvent id="lc"><bpmn:linkEventDefinition name="jump"/></bpmn:intermediateCatchEvent>'
            '<bpmn:task id="z" name="Last"/><bpmn:endEvent id="e"/>'
            + flow("f0", "s", "sp") + flow("f1", "sp", "lt") + flow("f2", "lc", "z") + flow("f3", "z", "e"))
    r = Run(load(bpmn(tmp_path, "sp.bpmn", proc("p", body))))
    assert r.active()[0]["name"] == "Inner task"
    assert r.active()[0]["options"][0]["to"] == "end of 'Inner', then task 'Last'"         # where the branch leads: through the subprocess end and the link
    r.complete(r.active()[0]["id"]); assert r.active()[0]["name"] == "Last"
    r.complete(r.active()[0]["id"]); assert r.done


def test_load_errors_name_the_element(tmp_path):
    with pytest.raises(ProcessError, match="inclusiveGateway g 'Any'"):
        load(bpmn(tmp_path, "i.bpmn", proc("p", '<bpmn:startEvent id="s"/><bpmn:inclusiveGateway id="g" name="Any"/>')))
    prop = lambda v: f'<bpmn:extensionElements><zeebe:properties><zeebe:property name="instruction" value="{v}"/></zeebe:properties></bpmn:extensionElements>'
    (tmp_path / "guide.md").write_text("# Other\ntext\n", encoding="utf-8")
    for v, msg in [("missing.md", "No such file"), ("guide.md#Nope", "no heading 'Nope'"), ("../x.md", "outside the folder")]:
        with pytest.raises(ProcessError, match=msg):
            load(bpmn(tmp_path, "l.bpmn", proc("p", f'<bpmn:startEvent id="s"/><bpmn:task id="t" name="Step">{prop(v)}</bpmn:task>')))


def test_process_tools_enum_errors_and_stop():
    run = Run(load(str(EX / "answer-from-memory.bpmn")))
    pt = ProcessTools(run, run.active()[0]["id"])
    assert pt.anthropic()[0]["input_schema"]["properties"]["outcome"]["enum"] == ["clear", "unclear"]
    t, err = pt.call("process_complete", {"outcome": "maybe", "summary": "x"}); assert err and '"clear"' in t and not pt.stop
    t, err = pt.call("process_complete", '{"outcome": "clear", "summary": "about index build time"}'); assert not err and pt.stop
    assert pt.call("process_complete", {"outcome": "clear", "summary": "again"})[1]


def test_run_process_with_fake_model_delegate_and_log(tmp_path):
    lines = []
    run = Run(load(str(EX / "answer-from-memory.bpmn")), log=lines.append)
    plan = iter(["unclear", "clear", "found", "done"]); briefs = []

    def send(messages, tools):  # a fake OpenAI-style model: always completes the step with the next planned outcome
        briefs.append(messages[0]["content"])
        args = json.dumps({"outcome": next(plan), "summary": "ok"})
        return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "process_complete", "arguments": args}}]}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10}}
    human = lambda step, run: ("done", "means the build on the VM") if step["lane"] == "User" else None
    assert run_process(send, run, run_openai, delegate=human) == "completed"
    assert run.s["ended"] == ["Answered"] and len(briefs) == 4                    # one model call per agent step: the loop stops on complete
    assert [(l["name"], l["outcome"], l["by"]) for l in lines] == [
        ("Understand the question", "unclear", "agent"), ("Clarify the question", "done", "delegate"),
        ("Understand the question", "clear", "agent"), ("Search memory", "found", "agent"), ("Answer with sources", "done", "agent")]
    assert lines[0]["llm_in"] == 100 and "means the build" in briefs[1]


def test_run_process_stuck_when_agent_never_completes():
    run = Run(load(str(EX / "answer-from-memory.bpmn")))
    send = lambda m, t: {"choices": [{"message": {"role": "assistant", "content": "I think it is clear."}}]}
    assert run_process(send, run, run_openai) == "stuck" and run.active()[0]["name"] == "Understand the question"


def test_gateway_cycle_without_steps_asks_instead_of_looping(tmp_path):
    body = ('<bpmn:startEvent id="s"/><bpmn:task id="t" name="Read"/><bpmn:exclusiveGateway id="g1" name="Found?"/>'
            '<bpmn:exclusiveGateway id="m"/><bpmn:exclusiveGateway id="g2" name="Edited?"/><bpmn:endEvent id="e"/>'
            + flow("f0", "s", "t") + flow("f1", "t", "m") + flow("f2", "m", "g1") + flow("f3", "g1", "e", cond='=x = "yes"')
            + flow("f4", "g1", "g2", cond='=x = "no"') + flow("f5", "g2", "m", cond='=y = "again"') + flow("f6", "g2", "e", cond='=y = "stop"'))
    r = Run(load(bpmn(tmp_path, "loop.bpmn", proc("p", body))), data={"x": "no", "y": "again"})
    r.complete(r.active()[0]["id"])          # Read; then Found? and Edited? route by data, and the loop comes back to Found?
    s = r.active()[0]                        # was: ProcessError "loops without reaching a step"
    assert s["kind"] == "decision" and s["name"] == "Found?"
    r.complete(s["id"], "yes"); assert r.done


def test_step_tools_property_loop_note_and_report():
    from bitskitten.llm.report import summary, render
    lines = []
    run = Run(load(str(EX / "answer-from-memory.bpmn")), log=lines.append)
    s = run.active()[0]; assert s["tools"] is None                      # the step does not say: the host decides
    run.complete(s["id"], "unclear"); run.complete(run.active()[0]["id"])
    again = run.active()[0]
    assert "done 1 time(s) before, outcomes: unclear" in run.brief(again["id"])
    run.complete(again["id"], "clear")
    assert run.active()[0]["tools"] == ["memory_search", "memory_get"]
    d = summary([dict(l, session="s") for l in lines])
    assert d["steps"]["n"] == 3 and d["steps"]["repeated_in_run"] == 1 and "process steps 3" in render(d)


def test_unresolved_calls_duplicate_ids_and_solo_complete(tmp_path):
    from bitskitten.process import Toolbox
    from bitskitten.llm.report import summary
    call = proc("p", '<bpmn:startEvent id="s"/><bpmn:callActivity id="c" name="Elsewhere" calledElement="nowhere"/>' + flow("f", "s", "c"))
    d = load(bpmn(tmp_path, "a.bpmn", call))
    assert d.unresolved() == {"nowhere": [("p", "c")]}
    with pytest.raises(ProcessError, match="already loaded"): load(bpmn(tmp_path, "a.bpmn", call), bpmn(tmp_path, "b.bpmn", call))
    run = Run(load(str(EX / "answer-from-memory.bpmn")))
    box = Toolbox(ProcessTools(run, run.active()[0]["id"]))
    box.new_turn(); box._turn.append("memory_search")                      # a search earlier in the same model turn
    t, err = box.call("process_complete", {"outcome": "clear", "summary": "x"}); assert err and "on its own" in t and not box.stop
    box.new_turn(); assert not box.call("process_complete", {"outcome": "clear", "summary": "x"})[1] and box.stop
    lines = [{"type": "step", "session": "a", "llm_in": 100, "llm_out": 10}, {"type": "step", "session": "a", "llm_in": 50, "llm_out": 5},
             {"type": "turn", "session": "a", "llm_in": 100, "llm_out": 10}, {"type": "turn", "session": "b", "llm_in": 7, "llm_out": 1}]
    assert summary(lines, price=(1e6, 1e6))["llm_total"] == {"in": 157, "out": 16, "cost": 173.0}   # steps cover session a, turns only b
