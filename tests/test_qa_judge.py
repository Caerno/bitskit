"""Checklist judge with a fake model, quorum, calibration."""

import json
import math

import pytest

from bitskitten.qa import Run, Scenario, Turn, group_failures
from bitskitten.qa.judge import (
    Checklist, ChecklistItem, Judge, build_prompt, cohen_kappa, format_transcript,
    item_agreement, item_agreement_rows, merge_verdicts, parse_verdict, pick_threshold, total_score, verbosity,
)

CL = Checklist.from_dicts([
    {"id": "greeted", "description": "Bot greets the user"},
    {"id": "correct_fee", "description": "Fee stated matches the reference", "fail_example": "says 500"},
    {"id": "tone", "description": "Politeness", "type": "scale"},
], rules=["Judge only what the bot said."])

RUN = Run("renew", turns=[Turn(1, "Hi, my card expired", "Hello! Your card number?"),
                          Turn(2, "LIB-4411", "Renewed. The fee is 150. Anything else? Bye.")])
SC = Scenario(id="renew", name="Renew", persona="Busy reader", goal="renew the card",
              initial_message="Hi, my card expired")


def verdict(greeted=1, fee=1, tone=5):
    return {"items": {"greeted": {"score": greeted, "reasoning": "r"},
                      "correct_fee": {"score": fee, "reasoning": "r"},
                      "tone": {"score": tone, "reasoning": "r"}},
            "summary": "s", "critical_issues": ["fee wrong"] if fee == 0 else []}


def test_checklist_validation():
    with pytest.raises(ValueError):
        ChecklistItem("x", "d", type="stars")
    with pytest.raises(ValueError):
        Checklist([ChecklistItem("a", "d"), ChecklistItem("a", "d")])
    assert CL["tone"].type == "scale"
    with pytest.raises(KeyError):
        CL["nope"]


def test_prompt_has_everything_the_model_needs():
    p = build_prompt(CL, format_transcript(RUN.turns), goal=SC.goal, persona=SC.persona,
                     ground_truth={"renewal_fee": 150})
    for needle in ['"greeted"', "score 1 to 5", "fail example: says 500", "Judge only what",
                   "renewal_fee: 150", "[2] Bot: Renewed.", "User goal: renew the card"]:
        assert needle in p, needle


def test_parse_verdict_tolerates_fences_and_chatter():
    body = json.dumps(verdict())
    assert parse_verdict(f"```json\n{body}\n```")["items"]["greeted"]["score"] == 1
    assert parse_verdict(f"Sure! Here it is: {body} Hope it helps")["summary"] == "s"
    for bad in (None, "", "no json", "{broken", '{"summary": "no items"}'):
        assert parse_verdict(bad) is None


def test_total_score_normalises_and_skips_nulls():
    assert total_score(CL, verdict(1, 1, 5)["items"]) == (1.0, 3)
    assert total_score(CL, verdict(1, 0, 3)["items"]) == (0.5, 3)
    items = verdict()["items"]
    items["correct_fee"]["score"] = None
    items["tone"]["score"] = True          # bool is not a score
    assert total_score(CL, items) == (1.0, 1)
    assert total_score(CL, {}) == (None, 0)


def test_judge_evaluate_and_apply_feed_failure_grouping():
    prompts = []
    j = Judge(lambda p: prompts.append(p) or json.dumps(verdict(fee=0)), CL)
    v = j.evaluate(RUN, SC)
    assert v["total_score"] == pytest.approx((1 + 0 + 1) / 3, abs=1e-3)
    assert v["verbosity"]["n"] == 2 and v["verbosity"]["max_sentences"] == 4
    assert "Busy reader" in prompts[0]
    rep = group_failures([j.apply(RUN, v)])
    assert rep.failing == 1 and rep.groups[0].signature == "correct_fee"
    assert Judge(lambda p: "garbage", CL).evaluate(RUN, SC) is None
    assert Judge(lambda p: "x", CL).evaluate(Run("empty"), SC) is None


def test_quorum_uses_majority_not_mean():
    replies = iter([verdict(fee=0, tone=5), verdict(fee=0, tone=3), verdict(fee=1, tone=4)])
    out = Judge(lambda p: json.dumps(next(replies)), CL).evaluate_repeated(RUN, SC, n=3)
    fee = out["items"]["correct_fee"]
    assert fee["score"] == 0 and fee["score_mean"] == pytest.approx(1 / 3, abs=1e-3)
    assert fee["score_samples"] == [0.0, 0.0, 1.0]
    assert out["items"]["tone"]["score"] == 4.0
    assert out["repeat_n"] == 3 and out["total_std"] is not None
    # a 2-of-3 failure is still a failure for the grouping downstream
    run = Run("renew", items=out["items"], score=out["total_score"])
    assert group_failures([run]).failing == 1
    with pytest.raises(ValueError):
        Judge(lambda p: "", CL).evaluate_repeated(RUN, n=0)
    assert Judge(lambda p: "", CL).evaluate_repeated(RUN, n=2) is None


def test_merge_tie_counts_as_fail_and_missing_item_is_null():
    out = merge_verdicts(CL, [verdict(greeted=1), verdict(greeted=0)])
    assert out["items"]["greeted"]["score"] == 0
    v = verdict()
    del v["items"]["tone"]
    out = merge_verdicts(CL, [v])
    assert out["items"]["tone"]["score"] is None and out["items_evaluated"] == 2


def test_verbosity_empty_and_counts():
    assert verbosity([])["n"] == 0
    v = verbosity([Turn(1, "u", "One. Two! Three? Four."), Turn(2, "u", "Short")])
    assert v["max_sentences"] == 4 and v["over_3_sentences"] == 1 and v["max_words"] == 4


def test_cohen_kappa_known_values():
    assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert cohen_kappa([1, 0, 1, 0], [0, 1, 0, 1]) == -1.0
    assert math.isnan(cohen_kappa([1, 1, 1], [1, 1, 1]))
    # 20 items, 15 agree; judge says pass 10, human 10 -> pe = .5, po = .75, kappa = .5
    a = [1] * 10 + [0] * 10
    b = [1] * 8 + [0] * 2 + [0] * 7 + [1] * 3
    assert cohen_kappa(a, b) == pytest.approx(0.5, abs=0.05)
    with pytest.raises(ValueError):
        cohen_kappa([1], [1, 0])


def test_item_agreement_rows_without_pandas():
    judged = [verdict(greeted=1, fee=f) for f in (1, 0, 1, 0)]
    human = [{"greeted": 1, "correct_fee": h} for h in (0, 1, 0, 1)]
    rows = item_agreement_rows(judged, human, CL)
    assert [r["item"] for r in rows] == ["greeted", "correct_fee"]
    assert rows[1]["kappa"] == -1.0 and rows[1]["n"] == 4


def test_item_agreement_ranks_worst_item_first():
    pytest.importorskip("pandas")
    judged = [verdict(greeted=1, fee=f) for f in (1, 0, 1, 0)]
    human = [{"greeted": 1, "correct_fee": h} for h in (0, 1, 0, 1)]
    df = item_agreement(judged, human, CL)
    assert list(df["item"]) == ["greeted", "correct_fee"]   # greeted kappa NaN goes first
    fee = df.set_index("item").loc["correct_fee"]
    assert fee["agree"] == 0 and fee["kappa"] == -1.0 and fee["n"] == 4
    human[0]["correct_fee"] = None
    assert item_agreement(judged, human, CL).set_index("item").loc["correct_fee", "n"] == 3
    with pytest.raises(ValueError):
        item_agreement(judged, human[:2])


def test_pick_threshold():
    cut, bacc = pick_threshold([0.2, 0.4, 0.6, 0.9], [False, False, True, True])
    assert cut == 0.6 and bacc == 1.0
    with pytest.raises(ValueError):
        pick_threshold([0.5], [True])
