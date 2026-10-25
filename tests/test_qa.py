"""Tests for bitskitten.qa on a made-up domain: a library desk bot that renews
cards and books reading-room seats. Nothing here comes from a real deployment."""

import re

import pytest

from bitskitten.qa import (
    Run, Scenario, Turn, Vocabulary,
    check_grounded_numbers, check_no_progress_loop, check_run, check_script_adherence,
    check_slot_validity, check_stuck_state, classify_items, format_report, group_failures,
    validate_run, validate_scenarios,
)

VOCAB = Vocabulary(
    states=frozenset({"collecting_card_no", "collecting_date", "renewed", "booked", "idle"}),
    slots=frozenset({"card_no", "date", "seat"}),
    tags=frozenset({"renew", "seat", "info", "regression"}),
)

RENEW = {
    "id": "renew", "name": "Renew a card", "persona": "Reader with an expired card",
    "goal": "renew the card", "initial_message": "Hi, my card expired",
    "expected": {"state": "renewed", "slots_required": ["card_no"]},
    "engine": "scripted", "facts": {"card_no": "LIB-4411"}, "expected_asks": ["card_no"],
    "tags": ["renew"],
}


def _turn(n, user, bot, state=None, slots=None, signals=None, observed=None):
    return Turn(n, user, bot, state_after=state, slots_after=slots or {},
                signals=signals or [], observed=observed or {})


# -- scenario validation ----------------------------------------------------

def test_valid_scenario_has_no_issues():
    assert validate_scenarios([RENEW], VOCAB) == []


def test_scenario_issues_are_collected_not_raised():
    bad = dict(RENEW, id="dup", initial_message="", tags=["renew", "nope"],
               expected={"state": "flying", "forbid_state": "flying", "bogus": 1},
               facts={}, engine="scripted", max_turns=0, typo_field=True)
    issues = validate_scenarios([bad, dict(RENEW, id="dup")], VOCAB)
    kinds = {(i.kind, i.message.split()[0]) for i in issues}
    assert ("missing_field", "initial_message") in kinds
    assert ("unknown_field", "unknown") in kinds
    assert ("invalid_value", "tag") in kinds
    assert ("invalid_value", "expected.state='flying'") in kinds
    assert ("inconsistent", "expected.state") in kinds
    assert ("inconsistent", "scripted") in kinds
    assert ("invalid_value", "max_turns") in kinds
    assert any(i.kind == "duplicate_id" for i in issues)
    assert any("bogus" in i.message for i in issues)


def test_absolute_dates_are_flagged_unless_allowed():
    s = dict(RENEW, initial_message="Book me a seat on 20 June", facts={"card_no": "1"})
    assert any("absolute date" in i.message for i in validate_scenarios([s], VOCAB))
    s2 = dict(s, allow_absolute_dates=True)
    assert validate_scenarios([s2], VOCAB) == []
    s3 = dict(RENEW, facts={"card_no": "1", "date_of_birth": "12.03.1990"})
    assert validate_scenarios([s3], Vocabulary()) == []   # birth dates do not expire


def test_scenario_from_dict_keeps_unknown_keys_in_extra():
    sc = Scenario.from_dict(dict(RENEW, custom_flag=True))
    assert sc.id == "renew" and sc.extra == {"custom_flag": True}
    assert sc.max_turns == 12


# -- outcome validation -----------------------------------------------------

def test_validate_run_passes_on_matching_outcome():
    sc = Scenario.from_dict(RENEW)
    run = Run("renew", turns=[
        _turn(1, "Hi, my card expired", "Your card number?", "collecting_card_no"),
        _turn(2, "LIB-4411", "Renewed until next year.", "renewed", {"card_no": "LIB-4411"}),
    ], final_context={"state": "renewed", "slots": {"card_no": "LIB-4411"}})
    assert validate_run(run, sc) == validate_run(run, sc)
    assert validate_run(run, sc).passed


def test_validate_run_collects_every_failure():
    sc = Scenario.from_dict(dict(RENEW, max_turns=1,
                                 expected={"state": "renewed", "slots_required": ["card_no"],
                                           "forbid_state": "booked",
                                           "requires_slot_change": "card_no"},
                                 expected_signals=["card_lookup"],
                                 forbidden_signals=["silent_accept"]))
    run = Run("renew", turns=[
        _turn(1, "Hi", "", "collecting_card_no"),
        _turn(2, "LIB-4411", "Seat booked.", "booked", {"card_no": "LIB-4411"},
              signals=["silent_accept"]),
    ], final_context={"state": "booked", "slots": {}})
    f = validate_run(run, sc).failures
    joined = "\n".join(f)
    for needle in ("empty bot reply", "exceeds max_turns", "state: expected 'renewed'",
                   "'booked' reached but forbidden", "required slot 'card_no'",
                   "never changed value", "expected signal 'card_lookup'",
                   "forbidden signal 'silent_accept'"):
        assert needle in joined, needle
    assert len(f) == 8


def test_validate_run_falls_back_to_last_turn_when_no_final_context():
    sc = Scenario.from_dict(RENEW)
    run = Run("renew", turns=[_turn(1, "x", "y", "renewed", {"card_no": "1"})])
    assert validate_run(run, sc).passed
    assert validate_run(Run("renew"), sc).failures[0] == "no turns recorded"


# -- trace invariants -------------------------------------------------------

def test_stuck_state_needs_same_state_and_same_slots():
    t = [_turn(i, "hm", f"r{i}", "collecting_date") for i in range(1, 5)]
    v = check_stuck_state(t, {"collecting_date"}, limit=3)
    assert [x.turn for x in v] == [3, 4]
    t[2].slots_after = {"date": "tomorrow"}      # slot changed: progress
    assert check_stuck_state(t, {"collecting_date"}, limit=3) == []
    assert check_stuck_state(t, {"idle"}) == []  # not a collecting state


def test_no_progress_loop_is_verbatim_only():
    t = [_turn(i, "u", "Please give your card number.") for i in range(1, 4)]
    assert [v.turn for v in check_no_progress_loop(t)] == [3]
    t[1].bot = "Please give your card number!"
    assert check_no_progress_loop(t) == []
    t2 = [_turn(1, "u", ""), _turn(2, "u", ""), _turn(3, "u", "")]
    assert check_no_progress_loop(t2) == []      # empty replies are not a loop


def test_slot_validity_uses_application_validators():
    t = [_turn(1, "u", "b", slots={"date": "25.25.2026", "card_no": "LIB-1"}),
         _turn(2, "u", "b", slots={"date": "25.10.2026", "card_no": ""})]
    v = check_slot_validity(t, {"date": lambda d: not d.startswith("25.25"),
                                "card_no": lambda c: c.startswith("LIB")})
    assert [(x.turn, x.invariant) for x in v] == [(1, "slot_validity")]


def test_grounded_numbers_with_currency_anchor():
    t = [_turn(1, "u", "The fine is 150 ₽, call 495 123 45 67 before 10:30."),
         _turn(2, "u", "Or 1 200 ₽ for a lost card.")]
    rub = re.compile(r"(\d[\d  ]{2,}\d|\d{3,})\s*(?:₽|руб)", re.IGNORECASE)
    v = check_grounded_numbers(t, {150}, rub)
    assert [(x.turn, "1200" in x.detail) for x in v] == [(2, True)]
    assert check_grounded_numbers(t, None, rub) == []
    assert len(check_grounded_numbers(t, {150})) >= 2   # default pattern: phone fragments match


def test_script_adherence_rolls_up_missing_asks():
    t = [_turn(1, "u", "Card number?", observed={"answered": "card_no"}),
         _turn(2, "u", "Card number again?", observed={"deviations": ["repeated_ask:card_no"]})]
    v = check_script_adherence(t, expected_asks=["card_no", "date"])
    assert [x.detail for x in v] == ["repeated_ask:card_no", "missing_ask:date (agent never asked)"]
    assert check_script_adherence([_turn(1, "u", "b")], ["date"]) == []   # no observations


def test_check_run_bundles_by_enabled_arguments():
    t = [_turn(i, "u", "Card number?", "collecting_card_no") for i in range(1, 4)]
    v = check_run(t, collecting_states={"collecting_card_no"})
    assert {x.invariant for x in v} == {"no_progress_loop", "stuck_state"}
    assert {x.invariant for x in check_run(t)} == {"no_progress_loop"}


# -- failure grouping -------------------------------------------------------

ITEM_CLASS = {"no_hallucination": "hallucination", "correct_fee": "accuracy",
              "greeted": "greeting", "closed": "closing"}
PRIORITY = ["hallucination", "accuracy", "greeting", "closing"]


def _run(rid, sid, items=None, status="finished", score=None, issues=()):
    return Run(sid, run_id=rid, status=status, items=items, score=score,
               critical_issues=list(issues))


def test_classify_items_signature_and_priority():
    items = {"greeted": {"score": 0}, "correct_fee": {"score": 0}, "closed": {"score": 1}}
    assert classify_items(items, ITEM_CLASS, PRIORITY) == ("correct_fee|greeted", "accuracy")
    assert classify_items({"closed": {"score": 1}}, ITEM_CLASS, PRIORITY) == ("pass", "pass")
    assert classify_items({"weird": {"score": 0}}, ITEM_CLASS, PRIORITY) == ("weird", "unknown")


def test_group_failures_counts_and_groups():
    runs = [
        _run("1", "renew", {"greeted": {"score": 0}}, score=0.8, issues=["no hello"]),
        _run("2", "seat", {"greeted": {"score": 0}}, score=0.6, issues=["no hello", "x"]),
        _run("3", "seat", {"no_hallucination": {"score": 0}, "closed": {"score": 0}}, score=0.2),
        _run("4", "renew", {"closed": {"score": 1}}, score=1.0),
        _run("5", "renew", status="error"),
        _run("6", "renew", status="aborted"),
    ]
    rep = group_failures(runs, ITEM_CLASS, PRIORITY)
    assert (rep.total, rep.passing, rep.failing, rep.errors, rep.nonverdict) == (6, 1, 3, 1, 1)
    assert [g.signature for g in rep.groups][:2] == ["greeted", "closed|no_hallucination"]
    top = rep.groups[0]
    assert top.count == 2 and top.scenarios == {"renew", "seat"}
    assert top.avg_score == pytest.approx(0.7)
    assert top.examples == ["no hello", "x"]
    assert rep.by_class() == {"greeting": 2, "hallucination": 1, "error": 1}
    text = format_report(rep)
    assert "greeting" in text and "__error__" in text and "-> no hello" in text
    assert "no failure groups" in format_report(group_failures([runs[3]], ITEM_CLASS, PRIORITY))
