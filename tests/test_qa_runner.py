"""End to end on the made-up library desk bot: a correct bot, a bot that loops,
a bot that crashes, a bot whose politeness depends on luck."""

import json
import random

import pytest

from bitskitten.qa import Scenario, ScriptedUser, TopicClassifier, format_report
from bitskitten.qa.judge import Checklist, Judge
from bitskitten.qa.runner import BotStep, Suite, simulate

CLASSIFY = TopicClassifier(
    markers={"done": ["your card is renewed"], "confirm": ["is that correct"],
             "ask_card": ["card number"], "greeting": ["hello"]},
    priority=["done", "confirm", "ask_card", "greeting"],
)


def make_user(sc, seed):
    return ScriptedUser(CLASSIFY, asks={"ask_card": "card_no"}, facts=sc.facts,
                        expected_asks=sc.expected_asks, done_topics={"done"},
                        confirm_topics={"confirm"}, seed=seed)


class GoodBot:
    def __init__(self):
        self.card = None

    def __call__(self, text):
        if self.card is None and text.startswith("LIB-"):
            self.card = text
            return BotStep(f"Card {text}, is that correct?", "confirming", {"card_no": text})
        if self.card and text.lower().startswith("yes"):
            return BotStep("Done, your card is renewed.", "renewed", {"card_no": self.card},
                           signals=["card_lookup"])
        return BotStep("Hello! Your card number, please?", "collecting_card_no")


class LoopBot:
    def __call__(self, text):
        return BotStep("Hello! Your card number, please?", "collecting_card_no")


class CrashBot(GoodBot):
    def __call__(self, text):
        if text.startswith("LIB-"):
            raise RuntimeError("db down")
        return super().__call__(text)


def renew(sid="renew", **kw):
    base = dict(id=sid, name="Renew", persona="reader", goal="renew the card",
                initial_message="Hi, my card expired", max_turns=6,
                expected={"state": "renewed", "slots_required": ["card_no"]},
                expected_signals=["card_lookup"],
                facts={"card_no": "LIB-4411"}, expected_asks=["card_no"])
    base.update(kw)
    return Scenario(**base)


GATES = {"collecting_states": {"collecting_card_no"}}


def test_simulate_good_bot():
    run = simulate(renew(), GoodBot(), make_user(renew(), 0))
    assert [t.user for t in run.turns] == ["Hi, my card expired", "LIB-4411", "Yes, that's right"]
    assert run.final_context == {"state": "renewed", "slots": {"card_no": "LIB-4411"}}
    assert run.turns[0].observed["answered"] == "card_no"


def test_simulate_truncates_and_records_errors():
    run = simulate(renew(max_turns=4), LoopBot(), make_user(renew(), 0))
    assert len(run.turns) == 4 and run.final_context["truncated"]
    run = simulate(renew(), CrashBot(), make_user(renew(), 0))
    assert run.status == "error" and "db down" in run.final_context["error"]
    assert len(run.turns) == 1


def test_run_once_gates_before_judge():
    calls = []
    judge = Judge(lambda p: calls.append(p) or "{}", Checklist.from_dicts([{"id": "polite", "description": "d"}]))
    suite = Suite([renew()], new_bot=lambda sc: LoopBot(), new_user=make_user, gates=GATES, judge=judge)
    out = suite.run_once(renew())
    assert out.passed is False and calls == []                  # judge never paid for
    assert {"gate:truncated", "gate:state", "gate:stuck_state", "gate:no_progress_loop",
            "gate:signal_missing:card_lookup"} <= set(out.run.items)
    assert any("repeated_ask:card_no" in r for r in out.reasons)


def test_run_once_judge_no_verdict_and_pass():
    cl = Checklist.from_dicts([{"id": "polite", "description": "d"}])
    unscored = Suite([renew()], lambda sc: GoodBot(), make_user, gates=GATES,
                     judge=Judge(lambda p: "not json", cl)).run_once(renew())
    assert unscored.passed is None and unscored.run.status == "unscored"
    ok = Suite([renew()], lambda sc: GoodBot(), make_user, gates=GATES,
               judge=Judge(lambda p: json.dumps({"items": {"polite": {"score": 1}}}), cl)).run_once(renew())
    assert ok.passed is True and ok.run.score == 1.0
    no_judge = Suite([renew(extra={"no_judge": True})], lambda sc: GoodBot(), make_user,
                     judge=Judge(lambda p: 1 / 0, cl)).run_once(renew(extra={"no_judge": True}))
    assert no_judge.passed is True


def test_suite_spends_budget_on_broken_scenario_and_groups_failures():
    def new_bot(sc):
        return {"renew": GoodBot, "loop": LoopBot, "crash": CrashBot}[sc.id]()

    scenarios = [renew("renew"), renew("loop"), renew("crash")]
    suite = Suite(scenarios, new_bot, make_user, gates=GATES)
    res = suite.run(budget=40, threshold=0.9, seed=1)
    verdict = {r["scenario"]: r["verdict"] for r in res.rows}
    assert verdict["loop"] == "fail" and verdict["crash"] == "fail"
    assert verdict["renew"] in ("pass", "undecided")
    runs = {r["scenario"]: r["runs"] for r in res.rows}
    assert runs["loop"] == runs["crash"] == 3                     # min_runs, then retired
    assert res.spent == sum(runs.values()) <= 40
    rep = res.failures
    assert rep.errors == 3 and rep.failing == 3
    assert rep.by_class()["gate"] == 3
    assert "gate" in format_report(rep)
    pd = pytest.importorskip("pandas")
    assert isinstance(res.report, pd.DataFrame) and list(res.report["scenario"]) == [r["scenario"] for r in res.rows]


def test_flaky_judge_scenario_gets_more_runs_than_stable():
    cl = Checklist.from_dicts([{"id": "polite", "description": "d"}])
    rng = random.Random(0)

    def flaky_model(prompt):
        s = 1 if ("flaky" not in prompt or rng.random() < 0.85) else 0
        return json.dumps({"items": {"polite": {"score": s}}})

    scenarios = [renew("stable", goal="renew"), renew("flaky", goal="renew flaky")]
    suite = Suite(scenarios, lambda sc: GoodBot(), make_user, gates=GATES,
                  judge=Judge(flaky_model, cl), judge_pass=1.0)
    # proving "passes >= 90 % at 95 %" takes >= 35 clean runs (0.025 ** (1/36) > 0.9),
    # so the stable scenario costs ~35 runs whatever the scheduler does. The flaky one
    # (0.85) sits near the threshold: without a cap it can eat the budget.
    for seed in range(4):
        res = suite.run(budget=120, threshold=0.9, seed=seed, max_runs=50)
        r = {d["scenario"]: (d["runs"], d["verdict"]) for d in res.rows}
        assert r["stable"][1] == "pass" and r["stable"][0] <= 40, (seed, r)
        assert r["flaky"][1] in ("fail", "undecided") and r["flaky"][0] <= 50, (seed, r)


def test_suite_rejects_duplicate_ids_and_bad_budget():
    with pytest.raises(ValueError):
        Suite([renew(), renew()], lambda sc: GoodBot(), make_user)
    with pytest.raises(ValueError):
        Suite([renew()], lambda sc: GoodBot(), make_user).run(budget=0)
