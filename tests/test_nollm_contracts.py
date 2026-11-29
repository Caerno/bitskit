"""Contracts between the no-LLM bot and the LLM side: the reference behind the search interface (MemoryTools works over
it), the bot as the executor of BPMN steps, its turns in the usage log."""
import os
import pytest
from bitskitten.nollm import Bot, Session, Cards, as_delegate, examples_dir
from bitskitten.llm import MemoryTools, run_anthropic
from bitskitten.llm.report import summary
from bitskitten.process import load, Run, run_process
from test_process import bpmn, proc, flow

pytest.importorskip("yaml")


@pytest.fixture(scope="module")
def bot():
    return Bot.from_yaml(os.path.join(examples_dir(), "support.yaml"))


def test_cards_search_interface(bot):
    cards = Cards.from_skill(bot.skill["faq"])
    r = cards.search("как вернуть товар")
    assert set(r) >= {"results", "abstain", "has_more", "page", "query_id"}
    assert not r["abstain"] and r["results"][0]["id"] == "return" and r["results"][0]["pos"] == 1
    assert "Возврат товара" in r["results"][0]["text"]
    assert cards.search("абракадабра зюзюка")["abstain"]
    assert cards.get("return")["meta"]["q"] == "Возврат товара" and cards.get("nope") is None
    recs = cards.records()
    assert {x["id"] for x in recs} >= {"return", "delivery_time"} and all(set(x) == {"id", "text", "meta"} for x in recs)


def test_cards_add_remove_and_paging():
    cards = Cards([{"id": str(i), "q": f"тариф номер {i}", "a": "описание тарифа"} for i in range(12)])
    p1, p2 = cards.search("тариф"), cards.search("тариф", page=2)
    assert [x["pos"] for x in p1["results"]] == [1, 2, 3, 4, 5] and p1["has_more"]
    assert [x["pos"] for x in p2["results"]] == [6, 7, 8, 9, 10] and not p2["has_more"]
    cards.add([{"id": "x", "text": "Склад работает по субботам"}])
    assert cards.search("когда работает склад")["results"][0]["id"] == "x"
    cards.remove(["x"]); assert cards.get("x") is None


def test_memory_tools_over_the_bots_reference(bot):
    calls = []

    def send(messages, tools):
        calls.append(1)
        if len(calls) == 1:
            return {"content": [{"type": "tool_use", "id": "t1", "name": "memory_search", "input": {"query": "как вернуть товар"}}],
                    "stop_reason": "tool_use", "usage": {"input_tokens": 10, "output_tokens": 5}}
        return {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "usage": {"input_tokens": 10, "output_tokens": 5}}

    log = []
    mt = MemoryTools(Cards.from_skill(bot.skill["faq"], log=log.append), session="s1")
    answer, trace = run_anthropic(send, [{"role": "user", "content": "как вернуть?"}], mt)
    assert answer == "ok" and "Возврат товара" in trace[0]["result"]
    assert [r["type"] for r in log] == ["search", "turn"] and log[0]["engine"] == "nollm"


def test_bot_as_executor_of_bpmn_steps(tmp_path, bot):
    ext = '<bpmn:extensionElements><zeebe:properties><zeebe:property name="executor" value="nollm"/></zeebe:properties></bpmn:extensionElements>'
    body = ('<bpmn:startEvent id="s"/>' + f'<bpmn:task id="a" name="Answer">{ext}</bpmn:task>' + '<bpmn:task id="h" name="Human"/>'
            '<bpmn:endEvent id="e"/>' + flow("f1", "s", "a") + flow("f2", "a", "h") + flow("f3", "h", "e"))
    run = Run(load(bpmn(tmp_path, "p.bpmn", proc("P", body))), data={"question": "как вернуть товар"})
    human = lambda step, run: ("done", "by a human")
    status = run_process(None, run, None, delegate=as_delegate(bot, then=human))   # no LLM call: send and loop are never used
    assert status == "completed"
    h = run.history
    assert [x["name"] for x in h] == ["Answer", "Human"] and h[1]["summary"] == "by a human"
    assert "вернуть" in h[0]["summary"].lower() or "возврат" in h[0]["summary"].lower()


def test_bot_leaves_what_it_cannot_close(tmp_path, bot):
    ext = '<bpmn:extensionElements><zeebe:properties><zeebe:property name="executor" value="nollm"/></zeebe:properties></bpmn:extensionElements>'
    body = '<bpmn:startEvent id="s"/>' + f'<bpmn:task id="a" name="Answer">{ext}</bpmn:task><bpmn:endEvent id="e"/>' + flow("f1", "s", "a") + flow("f2", "a", "e")
    run = Run(load(bpmn(tmp_path, "p.bpmn", proc("P", body))), data={"question": "абракадабра зюзюка"})
    seen = []
    d = as_delegate(bot, then=lambda step, run: seen.append(step["name"]) or ("done", "agent"))
    assert run_process(None, run, None, delegate=d) == "completed" and seen == ["Answer"]


def test_bot_turns_in_the_usage_log(bot):
    log = []
    b = Bot(bot.conf, base_dir=examples_dir(), log=log.append)
    s = Session(b, llm_up=False, session="u1")
    s("как вернуть товар"); s("хочу оставить заявку")
    assert [r["type"] for r in log] == ["bot_turn", "bot_turn"] and log[0]["session"] == "u1" and "llm_down" in log[0]["signals"]
    rep = summary(log)["bot"]
    assert rep["turns"] == 2 and rep["llm_down_turns"] == 2 and rep["emergency_turns"] >= 1


def test_policy_text_while_llm_down_does_not_close_a_step(tmp_path):
    info = Bot.from_yaml(os.path.join(examples_dir(), "info.yaml"))
    s = info.turn("гарантия на пылесос два года", None, False)
    assert s.action == "answer" and "_policy" in s.signals          # the canned "can't answer" text of emergency.unknown
    ext = '<bpmn:extensionElements><zeebe:properties><zeebe:property name="executor" value="nollm"/></zeebe:properties></bpmn:extensionElements>'
    body = '<bpmn:startEvent id="s"/>' + f'<bpmn:task id="a" name="Answer">{ext}</bpmn:task><bpmn:endEvent id="e"/>' + flow("f1", "s", "a") + flow("f2", "a", "e")
    run = Run(load(bpmn(tmp_path, "p.bpmn", proc("P", body))), data={"question": "гарантия на пылесос два года"})
    seen = []
    d = as_delegate(info, llm_up=False, then=lambda step, run: seen.append(step["name"]) or ("done", "agent"))
    assert run_process(None, run, None, delegate=d) == "completed" and seen == ["Answer"]
