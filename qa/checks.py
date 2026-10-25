"""Judge-free checks over a recorded run.

Two layers:

* `validate_run(run, scenario)` — did the outcome match what the scenario
  asked for (terminal state, slots, forbidden state, signals, turn budget)?
  Collects every failure, not just the first.
* `check_*` invariants over the turn trace — things that are wrong in any
  scenario: the agent stuck in one collecting state with no slot change, the
  same reply repeated verbatim, an invalid value written into a slot, a number
  stated that is not in the allowed set, a scripted user's observations of
  re-asks. `check_run()` bundles them.

Everything is a pure function; the application supplies what only it knows
(which states are "collecting", how to validate a slot, which numbers are
allowed) as arguments.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Pattern, Set

from .scenario import Run, Scenario, Turn

__all__ = [
    "ValidatorResult", "Violation", "validate_run", "check_run",
    "check_stuck_state", "check_no_progress_loop", "check_slot_validity",
    "check_grounded_numbers", "check_script_adherence",
]


@dataclass
class ValidatorResult:
    """``failures`` are human-readable; ``codes`` are the same failures as
    stable keys (``state``, ``slot_missing:card_no`` …) for grouping."""

    passed: bool
    failures: List[str] = field(default_factory=list)
    codes: List[str] = field(default_factory=list)


@dataclass
class Violation:
    invariant: str
    turn: Optional[int]
    detail: str


# -- outcome against scenario ------------------------------------------------

def validate_run(run: Run, scenario: Scenario) -> ValidatorResult:
    """Every way the run's outcome differs from `scenario.expected`."""
    found: List[tuple] = []
    add = lambda code, msg: found.append((code, msg))  # noqa: E731

    if not run.turns:
        add("no_turns", "no turns recorded")
    for t in run.turns:
        if not (t.user or "").strip():
            add("empty_user", f"turn {t.n}: empty user message")
        if not (t.bot or "").strip():
            add("empty_bot", f"turn {t.n}: empty bot reply")
    if len(run.turns) > scenario.max_turns:
        add("max_turns", f"turn count {len(run.turns)} exceeds max_turns {scenario.max_turns}")

    ctx = run.final_context or {}
    if ctx.get("truncated"):
        add("truncated", f"user was not done after max_turns {scenario.max_turns}")
    exp = scenario.expected or {}
    final_state = (ctx.get("state") or (run.turns[-1].state_after if run.turns else None) or "")
    states_seen = {t.state_after for t in run.turns if t.state_after} | ({final_state} if final_state else set())

    want = exp.get("state")
    if want and final_state != want:
        add("state", f"state: expected {want!r}, got {final_state or 'unknown'!r}")

    forbid = exp.get("forbid_state")
    if forbid and forbid in states_seen:
        add("forbid_state", f"state {forbid!r} reached but forbidden by the scenario")

    slots = ctx.get("slots")
    if slots is None and run.turns:
        slots = run.turns[-1].slots_after
    slots = slots or {}
    for s in exp.get("slots_required") or []:
        if not slots.get(s):
            add(f"slot_missing:{s}", f"required slot {s!r} not filled")

    rsc = exp.get("requires_slot_change")
    if rsc:
        values = {str(t.slots_after.get(rsc)) for t in run.turns
                  if t.slots_after and t.slots_after.get(rsc) is not None}
        if len(values) < 2:
            add(f"slot_unchanged:{rsc}",
                f"slot {rsc!r} never changed value; correction scenario ran as a happy path")

    fired = run.signals
    for s in scenario.expected_signals:
        if s not in fired:
            add(f"signal_missing:{s}", f"expected signal {s!r} did not fire")
    for s in scenario.forbidden_signals:
        if s in fired:
            add(f"signal_forbidden:{s}", f"forbidden signal {s!r} fired")

    return ValidatorResult(passed=not found, failures=[m for _, m in found], codes=[c for c, _ in found])


# -- trace invariants --------------------------------------------------------

def check_stuck_state(turns: Iterable[Turn], collecting_states: Set[str],
                      limit: int = 3) -> List[Violation]:
    """Same collecting state for `limit` consecutive turns with no slot change
    is a stuck loop (the "thanks, I'll think about it" -> re-ask class)."""
    out: List[Violation] = []
    turns = list(turns)
    run_len = 1
    for i in range(1, len(turns)):
        prev, cur = turns[i - 1], turns[i]
        same_state = cur.state_after in collecting_states and cur.state_after == prev.state_after
        if same_state and (cur.slots_after or {}) == (prev.slots_after or {}):
            run_len += 1
            if run_len >= limit:
                out.append(Violation("stuck_state", cur.n,
                                     f"stuck in {cur.state_after} for {run_len} turns with no slot change"))
        else:
            run_len = 1
    return out


def check_no_progress_loop(turns: Iterable[Turn], limit: int = 3) -> List[Violation]:
    """`limit` consecutive verbatim-identical bot replies. Exact match after
    strip: a dialogue that actually advances never repeats itself verbatim, so
    this has no false positives and needs no knowledge of the state machine."""
    out: List[Violation] = []
    turns = list(turns)
    run_len = 1
    for i in range(1, len(turns)):
        prev = (turns[i - 1].bot or "").strip()
        cur = (turns[i].bot or "").strip()
        if cur and cur == prev:
            run_len += 1
            if run_len >= limit:
                out.append(Violation("no_progress_loop", turns[i].n,
                                     f"identical bot reply repeated {run_len} times"))
        else:
            run_len = 1
    return out


def check_slot_validity(turns: Iterable[Turn],
                        validators: Dict[str, Callable[[Any], bool]]) -> List[Violation]:
    """Each slot in `validators` must hold a value its validator accepts, on
    every turn where it is set. Catches "25.25.2026" in a date slot and
    "Thanks" in a name slot — the application knows what a valid value is."""
    out: List[Violation] = []
    for t in turns:
        for slot, ok in validators.items():
            v = (t.slots_after or {}).get(slot)
            if v not in (None, "") and not ok(v):
                out.append(Violation("slot_validity", t.n, f"invalid value in slot {slot!r}: {v!r}"))
    return out


_DEFAULT_NUMBER = re.compile(r"(\d[\d  ]{2,}\d|\d{3,})")


def check_grounded_numbers(turns: Iterable[Turn], allowed: Optional[Set[int]],
                           pattern: Optional[Pattern[str]] = None) -> List[Violation]:
    """Every number the bot states (matched by `pattern`, group 1 = digits)
    must be in `allowed`. Pass a pattern anchored on a currency marker so that
    phone fragments and times do not match. `allowed` None/empty -> skip:
    nothing to ground against."""
    if not allowed:
        return []
    pattern = pattern or _DEFAULT_NUMBER
    out: List[Violation] = []
    for t in turns:
        for m in pattern.finditer(t.bot or ""):
            digits = re.sub(r"\D", "", m.group(1))
            if digits and int(digits) not in allowed:
                out.append(Violation("grounded_numbers", t.n,
                                     f"number {int(digits)} stated but not in the allowed set"))
    return out


def check_script_adherence(turns: Iterable[Turn],
                           expected_asks: Optional[List[str]] = None) -> List[Violation]:
    """Scripted-user invariant: deviations the user observed per turn
    (`observed["deviations"]`), plus a roll-up of expected slots the agent never
    asked for. No-op when no turn carries observations (non-scripted engines)."""
    out: List[Violation] = []
    answered: Set[str] = set()
    saw = False
    for t in turns:
        obs = t.observed or {}
        if not obs:
            continue
        saw = True
        for dev in obs.get("deviations") or []:
            out.append(Violation("script_adherence", t.n, str(dev)))
        if obs.get("answered"):
            answered.add(obs["answered"])
    if saw and expected_asks:
        for s in expected_asks:
            if s not in answered:
                out.append(Violation("script_adherence", None, f"missing_ask:{s} (agent never asked)"))
    return out


def check_run(turns: Iterable[Turn], *,
              collecting_states: Optional[Set[str]] = None,
              stuck_limit: int = 3,
              repeat_limit: int = 3,
              slot_validators: Optional[Dict[str, Callable[[Any], bool]]] = None,
              allowed_numbers: Optional[Set[int]] = None,
              number_pattern: Optional[Pattern[str]] = None,
              expected_asks: Optional[List[str]] = None) -> List[Violation]:
    """All trace invariants; empty list = clean. Each check is enabled by the
    argument that gives it something to check against."""
    turns = list(turns)
    out = check_no_progress_loop(turns, repeat_limit)
    if collecting_states:
        out += check_stuck_state(turns, collecting_states, stuck_limit)
    if slot_validators:
        out += check_slot_validity(turns, slot_validators)
    out += check_grounded_numbers(turns, allowed_numbers, number_pattern)
    out += check_script_adherence(turns, expected_asks)
    return out
