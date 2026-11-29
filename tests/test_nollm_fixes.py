"""Fixes from the review of 0.5-0.8 (stuff/Projects/bitskit/11): the no-LLM bot, its delegate and the usage report.
Each test failed before its fix."""
import os
import pytest

pytest.importorskip("yaml")
from bitskitten.nollm import Bot, Session, Cards, as_delegate, examples_dir
from bitskitten.llm import MemoryTools
from bitskitten.llm.report import summary, render
from bitskitten.process import load, Run, run_process
from bitskitten.qa import Scenario, CallableUser, simulate
from test_process import bpmn, proc, flow

EXT = '<bpmn:extensionElements><zeebe:properties><zeebe:property name="executor" value="nollm"/></zeebe:properties></bpmn:extensionElements>'
ONE = '<bpmn:startEvent id="s"/>' + f'<bpmn:task id="a" name="Answer">{EXT}</bpmn:task><bpmn:endEvent id="e"/>' + flow("f1", "s", "a") + flow("f2", "a", "e")


@pytest.fixture(scope="module")
def bot():
    return Bot.from_yaml(os.path.join(examples_dir(), "support.yaml"))


def go(tmp_path, bot, q, body=ONE, **kw):
    run = Run(load(bpmn(tmp_path, "p.bpmn", proc("P", body))), data={"question": q})
    seen = []
    d = as_delegate(bot, then=lambda s, r: seen.append(s["name"]) or (s["options"][0]["label"], "AGENT"), **kw)
    assert run_process(None, run, None, delegate=d) == "completed"
    return run.history[0], seen


def test_session_keeps_state_slots_signals_in_qa_simulate(bot):
    sc = Scenario(id="s", name="s", persona="p", goal="g", initial_message="как вернуть товар", max_turns=1)
    run = simulate(sc, Session(bot, llm_up=False), CallableUser(lambda h: None))
    t = run.turns[0]
    assert t.state_after == "answer" and "faq" in t.signals and "llm_down" in t.signals


def test_cards_find_a_record_saved_as_plain_text(bot):
    cards = Cards.from_skill(bot.skill["faq"])
    text = "Курьер Иван доставляет заказы в Тверь по вторникам и четвергам."
    mt = MemoryTools(cards, writable=True)
    rid = mt.call("memory_remember", {"text": text})[0].split()[-1]
    r = cards.search(text)
    assert r["results"] and r["results"][0]["id"] == rid and not r["abstain"]
    assert cards.get(rid)["text"] == text


def test_delegate_summary_has_no_banner(tmp_path, bot):
    h, seen = go(tmp_path, bot, "как вернуть товар", llm_up=False)
    assert h["by"] == "delegate" and not seen and not h["summary"].startswith("Сейчас я работаю") and "14 дней" in h["summary"]


def test_delegate_summary_has_no_greeting(tmp_path, bot):
    h, seen = go(tmp_path, bot, "здравствуйте, как вернуть товар?")
    assert not seen and not h["summary"].startswith("Здравствуйте") and "14 дней" in h["summary"]


def test_delegate_takes_the_normal_outcome_beside_a_boundary_timer(tmp_path, bot):
    body = ('<bpmn:startEvent id="s"/>' + f'<bpmn:task id="a" name="Answer">{EXT}</bpmn:task>'
            '<bpmn:boundaryEvent id="t" name="2 days" attachedToRef="a" cancelActivity="true"><bpmn:timerEventDefinition/></bpmn:boundaryEvent>'
            '<bpmn:endEvent id="e"/><bpmn:endEvent id="e2"/>' + flow("f1", "s", "a") + flow("f2", "a", "e") + flow("f3", "t", "e2"))
    h, seen = go(tmp_path, bot, "как вернуть товар", body=body)
    assert not seen and h["outcome"] == "done" and "14 дней" in h["summary"]


def test_delegate_outcome_label_ignores_case(tmp_path, bot):
    body = ('<bpmn:startEvent id="s"/>' + f'<bpmn:task id="a" name="Answer">{EXT}</bpmn:task><bpmn:exclusiveGateway id="g"/>'
            '<bpmn:endEvent id="e"/><bpmn:endEvent id="e2"/>' + flow("f1", "s", "a") + flow("f2", "a", "g")
            + flow("f3", "g", "e", name="Answer") + flow("f4", "g", "e2", name="handoff"))
    h, seen = go(tmp_path, bot, "как вернуть товар", body=body)
    assert not seen and h["outcome"] == "Answer"


def test_report_emergency_turns_count_policies_not_the_banner():
    bt = lambda *s: {"type": "bot_turn", "action": "answer", "signals": list(s)}
    rep = summary([bt("emergency", "llm_down", "_banner", "faq"), bt("llm_down", "_policy", "closed:order"),
                   bt("llm_down", "_policy", "emergency:price"), bt("faq", 7, None)])["bot"]
    assert rep["emergency_turns"] == 2 and rep["llm_down_turns"] == 3


def test_bot_without_llm_by_design_is_not_down():
    b = Bot({"llm": {"mode": "none"}, "skills": [{"id": "faq", "type": "faq", "cards": [{"id": "h", "q": "Часы работы", "a": "С 9 до 18."}]}]})
    s = b.turn("часы работы")
    assert s.text == "С 9 до 18." and "llm_down" not in s.signals and "emergency" not in s.signals


def test_report_tokens_not_logged_are_not_zero():
    s = {"type": "search", "results": [[1, "a"]], "page": 1}
    d = summary([s, dict(s)])
    assert d["tokens_returned_sum"] is None and d["tokens_returned_median"] is None
    assert "tokens" not in render(d).split("\n")[1] or "not logged" in render(d)
    d = summary([dict(s, tokens_returned=10), s])
    assert d["tokens_returned_sum"] == 10 and d["tokens_returned_median"] == 10
