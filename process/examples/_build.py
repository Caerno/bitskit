"""Builds the example BPMN files (with diagram layout) from the specs below. Dev tool, not part of the package.
python process/examples/_build.py   — refuses to overwrite a file last saved by Camunda Modeler (edit that one in the Modeler)."""
import os, sys
from xml.sax.saxutils import quoteattr as qa, escape

HERE = os.path.dirname(os.path.abspath(__file__))
COL, X0, LANE_H, ROW = 160, 330, 260, (70, 165)
SIZE = {"event": (36, 36), "gateway": (50, 50), "task": (100, 80)}
KIND = {"start": ("startEvent", "event"), "end": ("endEvent", "event"), "xor": ("exclusiveGateway", "gateway"),
        "and": ("parallelGateway", "gateway"), "task": ("task", "task"), "user": ("userTask", "task"),
        "service": ("serviceTask", "task"), "send": ("sendTask", "task")}


def build(spec):
    lanes = spec["lanes"]; nodes = {n[0]: n for n in spec["nodes"]}
    box = {}
    for nid, kind, name, lane, col, row, *_ in spec["nodes"]:
        w, h = SIZE[KIND[kind][1]]
        cx = int(round(X0 + col * COL)); cy = 80 + lanes.index(lane) * LANE_H + ROW[row]
        box[nid] = (cx - w // 2, cy - h // 2, w, h)
    for nid, kind, name, lane, col, row, *extra in spec["nodes"]:
        if extra and extra[0].get("attached"):  # a boundary event sits on the host's bottom edge
            hx, hy, hw, hh = box[extra[0]["attached"]]; box[nid] = (hx + hw - 30, hy + hh - 18, 36, 36)
    width = int(X0 + (max(n[4] for n in spec["nodes"]) + 1) * COL)
    P = [f'<?xml version="1.0" encoding="UTF-8"?>',
         '<bpmn:definitions xmlns:bpmn="http://www.omg.org/spec/BPMN/20100524/MODEL" xmlns:bpmndi="http://www.omg.org/spec/BPMN/20100524/DI" '
         'xmlns:dc="http://www.omg.org/spec/DD/20100524/DC" xmlns:di="http://www.omg.org/spec/DD/20100524/DI" '
         'xmlns:zeebe="http://camunda.org/schema/zeebe/1.0" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
         f'id="Defs_{spec["id"]}" targetNamespace="http://bpmn.io/schema/bpmn" exporter="bitskitten examples" exporterVersion="1">',
         f'  <bpmn:collaboration id="Collab_{spec["id"]}">',
         f'    <bpmn:participant id="Pool_{spec["id"]}" name={qa(spec["name"])} processRef="{spec["id"]}" />',
         '  </bpmn:collaboration>',
         f'  <bpmn:process id="{spec["id"]}" name={qa(spec["name"])} isExecutable="true">']
    if spec.get("doc"): P.append(f'    <bpmn:documentation>{escape(spec["doc"])}</bpmn:documentation>')
    if spec.get("instruction"):
        P.append(f'    <bpmn:extensionElements><zeebe:properties><zeebe:property name="instruction" value={qa(spec["instruction"])} />'
                 '</zeebe:properties></bpmn:extensionElements>')
    P.append(f'    <bpmn:laneSet id="Lanes_{spec["id"]}">')
    for i, lane in enumerate(lanes):
        P.append(f'      <bpmn:lane id="Lane_{i}" name={qa(lane)}>' + "".join(f"<bpmn:flowNodeRef>{n[0]}</bpmn:flowNodeRef>"
                 for n in spec["nodes"] if n[3] == lane) + "</bpmn:lane>")
    P.append("    </bpmn:laneSet>")
    inn = {n: [] for n in nodes}; out = {n: [] for n in nodes}
    for f in spec["flows"]: out[f[1]].append(f[0]); inn[f[2]].append(f[0])
    for nid, kind, name, lane, col, row, *extra in spec["nodes"]:
        ex = extra[0] if extra else {}
        tag = KIND[kind][0]
        attrs = f' default="{ex["default"]}"' if ex.get("default") else ""
        if ex.get("attached"): tag = "boundaryEvent"; attrs += f' attachedToRef="{ex["attached"]}"'
        if ex.get("event") == "terminate": tag = "endEvent"
        body = []
        if ex.get("doc"): body.append(f"<bpmn:documentation>{escape(ex['doc'])}</bpmn:documentation>")
        ext = []
        if kind == "user": ext.append("<zeebe:userTask />")
        if ex.get("task_type"): ext.append(f'<zeebe:taskDefinition type="{ex["task_type"]}" />')
        props = [("instruction", ex.get("instruction")), ("tools", ex.get("tools"))]
        if any(v for _, v in props):
            ext.append("<zeebe:properties>" + "".join(f'<zeebe:property name="{k}" value={qa(v)} />' for k, v in props if v) + "</zeebe:properties>")
        if ext: body.append("<bpmn:extensionElements>" + "".join(ext) + "</bpmn:extensionElements>")
        body += [f"<bpmn:incoming>{f}</bpmn:incoming>" for f in inn[nid]] + [f"<bpmn:outgoing>{f}</bpmn:outgoing>" for f in out[nid]]
        ev = ex.get("event")
        if ev == "timer": body.append(f'<bpmn:timerEventDefinition id="{nid}_def"><bpmn:timeDuration xsi:type="bpmn:tFormalExpression">{ex.get("duration", "P3D")}</bpmn:timeDuration></bpmn:timerEventDefinition>')
        elif ev == "error": body.append(f'<bpmn:errorEventDefinition id="{nid}_def" />')
        elif ev == "terminate": body.append(f'<bpmn:terminateEventDefinition id="{nid}_def" />')
        P.append(f'    <bpmn:{tag} id="{nid}" name={qa(name)}{attrs}>' + "".join(body) + f"</bpmn:{tag}>")
    for fid, src, dst, name, *extra in spec["flows"]:
        ex = extra[0] if extra else {}
        cond = (f'<bpmn:conditionExpression xsi:type="bpmn:tFormalExpression">{escape(ex["cond"])}</bpmn:conditionExpression>'
                if ex.get("cond") else "")
        P.append(f'    <bpmn:sequenceFlow id="{fid}"' + (f" name={qa(name)}" if name else "") + f' sourceRef="{src}" targetRef="{dst}">{cond}</bpmn:sequenceFlow>'
                 if cond else f'    <bpmn:sequenceFlow id="{fid}"' + (f" name={qa(name)}" if name else "") + f' sourceRef="{src}" targetRef="{dst}" />')
    P.append("  </bpmn:process>")
    # diagram
    P += [f'  <bpmndi:BPMNDiagram id="Diagram_{spec["id"]}">', f'    <bpmndi:BPMNPlane id="Plane_{spec["id"]}" bpmnElement="Collab_{spec["id"]}">',
          f'      <bpmndi:BPMNShape id="Pool_{spec["id"]}_di" bpmnElement="Pool_{spec["id"]}" isHorizontal="true"><dc:Bounds x="100" y="80" width="{width}" height="{LANE_H * len(lanes)}" /></bpmndi:BPMNShape>']
    for i, _ in enumerate(lanes):
        P.append(f'      <bpmndi:BPMNShape id="Lane_{i}_di" bpmnElement="Lane_{i}" isHorizontal="true"><dc:Bounds x="130" y="{80 + i * LANE_H}" width="{width - 30}" height="{LANE_H}" /></bpmndi:BPMNShape>')
    for nid, (x, y, w, h) in box.items():
        ly = y - 30 if nodes[nid][1] in ("xor", "and") else y + h + 4  # gateway labels above: branches leave by the bottom
        bnd = len(nodes[nid]) > 6 and nodes[nid][6].get("attached")
        if bnd: x, ly = x - 70, y + h - 6  # boundary event: label to the left, clear of its outgoing flow
        lab = "" if nodes[nid][1] in ("task", "user", "service", "send") else f'<bpmndi:BPMNLabel><dc:Bounds x="{x - 30}" y="{ly}" width="{w + 60}" height="27" /></bpmndi:BPMNLabel>'
        x = box[nid][0]
        P.append(f'      <bpmndi:BPMNShape id="{nid}_di" bpmnElement="{nid}"><dc:Bounds x="{x}" y="{y}" width="{w}" height="{h}" />{lab}</bpmndi:BPMNShape>')
    for fid, src, dst, name, *extra in spec["flows"]:
        ex = extra[0] if extra else {}
        pts = route(box[src], box[dst], ex.get("via"))
        wp = "".join(f'<di:waypoint x="{x}" y="{y}" />' for x, y in pts)
        lab = ""
        if name:
            (x1, y1), (x2, y2) = pts[0], pts[1]
            lab = f'<bpmndi:BPMNLabel><dc:Bounds x="{min(x1, x2) + 6}" y="{min(y1, y2) - 22 if y1 == y2 else (y1 + y2) // 2 - 10}" width="80" height="14" /></bpmndi:BPMNLabel>'
        P.append(f'      <bpmndi:BPMNEdge id="{fid}_di" bpmnElement="{fid}">{wp}{lab}</bpmndi:BPMNEdge>')
    P += ["    </bpmndi:BPMNPlane>", "  </bpmndi:BPMNDiagram>", "</bpmn:definitions>", ""]
    return "\n".join(P)


def route(a, b, via=None):
    """orthogonal waypoints. via: None (right then down/up), "down"/"up" = leave by the bottom/top edge,
    ("below", y) / ("above", y) = a back edge through a free channel at y, entering the target from below/above"""
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    acx, acy, bcx, bcy = ax + aw // 2, ay + ah // 2, bx + bw // 2, by + bh // 2
    if isinstance(via, tuple):
        side, y = via
        sy, ty = (ay + ah, by + bh) if side == "below" else (ay, by)
        return [(acx, sy), (acx, y), (bcx, y), (bcx, ty)]
    if via == "left-up":  # back to an earlier column, entering the target from below
        return [(ax, acy), (bcx, acy), (bcx, by + bh)]
    if via in ("down", "up"):
        sy = ay + ah if via == "down" else ay
        if abs(acx - bcx) < 2: return [(acx, sy), (bcx, by if via == "down" else by + bh)]
        return [(acx, sy), (acx, bcy), (bx if bcx > acx else bx + bw, bcy)]
    if acy == bcy: return [(ax + aw, acy), (bx, bcy)]
    mx = (ax + aw + bx) // 2
    return [(ax + aw, acy), (mx, acy), (mx, bcy), (bx, bcy)]


BUG = {"id": "bug_fix", "name": "Fix a reported bug", "instruction": "bug-fix.md",
       "lanes": ["Agent", "Reviewer"],
       "nodes": [
           ("start", "start", "Bug reported", "Agent", -0.6, 0),
           ("m_repro", "xor", "", "Agent", 0.35, 0),
           ("reproduce", "task", "Reproduce", "Agent", 1, 0),
           ("g_repro", "xor", "Reproduced?", "Agent", 2, 0),
           ("ask", "send", "Ask the reporter", "Agent", 2, 1),
           ("ask_timer", "start", "No reply in 3 days", "Agent", 2, 1, {"attached": "ask", "event": "timer", "duration": "P3D"}),
           ("end_closed", "end", "Closed: not reproduced", "Agent", 3, 1),
           ("cause", "task", "Find the cause", "Agent", 3, 0, {"tools": "memory_search, memory_get"}),
           ("m_fix", "xor", "", "Agent", 4, 0),
           ("fix", "task", "Fix and add a test", "Agent", 4.8, 0),
           ("review", "user", "Review the fix", "Reviewer", 5.8, 0, {"instruction": "bug-fix.md#Review checklist"}),
           ("g_verdict", "xor", "Verdict", "Reviewer", 6.8, 0),
           ("fork", "and", "", "Agent", 7.8, 0),
           ("lesson", "task", "Record the lesson", "Agent", 8.8, 0, {"doc": "Save what was learned with memory_remember.", "tools": "memory_remember"}),
           ("deploy", "service", "Deploy", "Agent", 8.8, 1, {"task_type": "deploy"}),
           ("deploy_err", "start", "Deploy failed", "Agent", 8.8, 1, {"attached": "deploy", "event": "error"}),
           ("join", "and", "", "Agent", 9.8, 0),
           ("end_fixed", "end", "Fixed", "Agent", 10.8, 0),
           ("rollback", "service", "Roll back", "Agent", 10.8, 1, {"task_type": "rollback"}),
           ("end_rolled", "end", "Rolled back", "Agent", 11.8, 1, {"event": "terminate"}),
       ],
       "flows": [
           ("f1", "start", "m_repro", ""), ("f1m", "m_repro", "reproduce", ""), ("f2", "reproduce", "g_repro", ""),
           ("f3", "g_repro", "cause", "reproduced"), ("f4", "g_repro", "ask", "not reproduced", {"via": "down"}),
           ("f5", "ask", "m_repro", "details received", {"via": "left-up"}),
           ("f6", "ask_timer", "end_closed", ""),
           ("f7", "cause", "m_fix", ""), ("f7m", "m_fix", "fix", ""), ("f8", "fix", "review", ""), ("f9", "review", "g_verdict", ""),
           ("f10", "g_verdict", "fork", "approved"), ("f11", "g_verdict", "m_fix", "changes requested", {"via": ("below", 0)}),
           ("f12", "fork", "lesson", ""), ("f13", "fork", "deploy", "", {"via": "down"}),
           ("f14", "lesson", "join", ""), ("f15", "deploy", "join", ""), ("f16", "join", "end_fixed", ""),
           ("f17", "deploy_err", "rollback", "", {"via": ("below", 0)}), ("f18", "rollback", "end_rolled", ""),
       ]}

ASK = {"id": "answer_from_memory", "name": "Answer a question from team memory", "instruction": "answer-from-memory.md",
       "lanes": ["Agent", "User"],
       "nodes": [
           ("start", "start", "Question received", "Agent", -0.6, 0),
           ("m_understand", "xor", "", "Agent", 0.35, 0),
           ("understand", "task", "Understand the question", "Agent", 1, 0),
           ("g_clear", "xor", "Clear enough?", "Agent", 2, 0, {"default": "q_clear"}),
           ("clarify", "user", "Clarify the question", "User", 2, 0),
           ("search", "task", "Search memory", "Agent", 3, 0, {"tools": "memory_search, memory_get"}),
           ("g_found", "xor", "Found?", "Agent", 4, 0),
           ("answer", "task", "Answer with sources", "Agent", 5, 0),
           ("end_answered", "end", "Answered", "Agent", 6, 0),
           ("no_answer", "task", "Say it is not in memory", "Agent", 5, 1),
           ("end_unknown", "end", "Not in memory", "Agent", 6, 1),
       ],
       "flows": [
           ("q1", "start", "m_understand", ""), ("q1m", "m_understand", "understand", ""), ("q2", "understand", "g_clear", ""),
           ("q_clear", "g_clear", "search", "clear"),
           ("q_unclear", "g_clear", "clarify", "unclear", {"via": "down", "cond": '=clarity = "unclear"'}),
           ("q3", "clarify", "m_understand", "", {"via": "left-up"}),
           ("q4", "search", "g_found", ""),
           ("q_found", "g_found", "answer", "found", {"cond": '=found = "found"'}),
           ("q_none", "g_found", "no_answer", "not found", {"via": "down", "cond": '=found = "not found"'}),
           ("q5", "answer", "end_answered", ""), ("q6", "no_answer", "end_unknown", ""),
       ]}


def fix_channels(spec):
    """back edges: channel y between rows of the source lane (filled after layout constants are known)"""
    lanes = spec["lanes"]
    for f in spec["flows"]:
        ex = f[4] if len(f) > 4 else None
        if ex and isinstance(ex.get("via"), tuple):
            src = next(n for n in spec["nodes"] if n[0] == f[1]); dst = next(n for n in spec["nodes"] if n[0] == f[2])
            side = ex["via"][0]
            top = 80 + lanes.index((dst if side == "above" else src)[3]) * LANE_H
            low = ex.get("row1") or (src[5] == 1)  # from the lower row: the channel runs under it, near the lane's bottom
            ex["via"] = (side, top + 18) if side == "above" else (side, top + (LANE_H - 18 if low else (ROW[0] + ROW[1]) // 2 + 5))


def write(spec, name):
    path = os.path.join(HERE, name)
    if os.path.exists(path) and 'exporter="Camunda Modeler"' in open(path, encoding="utf-8").read() and not os.environ.get("FORCE"):
        print(f"skip {name}: saved from Camunda Modeler (FORCE=1 to overwrite)"); return
    fix_channels(spec)
    open(path, "w", encoding="utf-8").write(build(spec)); print("wrote", path)


if __name__ == "__main__":
    write(BUG, "bug-fix.bpmn"); write(ASK, "answer-from-memory.bpmn")
