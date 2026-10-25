"""Scenario and run records, plus a structural validator for scenario files.

The vocabulary (which states, slots, tags, engines exist) belongs to the
application, not to this package: pass a `Vocabulary` and the validator checks
scenarios against it. Loud, narrow failures are the point — a scenario that
drifts from what the runner understands should fail validation, not run.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, List, Optional

__all__ = ["Scenario", "Turn", "Run", "Vocabulary", "Issue", "validate_scenarios"]


@dataclass
class Scenario:
    """What the simulated user wants and what the agent must end up with.

    expected : outcome assertions, all optional —
        ``state``            terminal state the agent must reach;
        ``forbid_state``     a state the run must never reach (e.g. "confirmed"
                             for a scenario where the user only asks a question);
        ``slots_required``   slot names that must be filled at the end;
        ``requires_slot_change`` a slot that must take two distinct values
                             during the run (a correction scenario that never
                             corrects anything has silently become a happy path).
    expected_signals / forbidden_signals : names of application signals
        (heuristics, guards, handlers) that must / must not fire anywhere in the
        run. A forbidden signal is not the mirror of an expected one: for a rule
        like "unknown item is never silently accepted" the allowed outcomes are
        several and depend on the data, the forbidden one is always the same.
    engine : which simulated-user engine drives the run ("scripted", "markov",
        "llm" or anything the application registers).
    facts : what the scripted user knows (slot -> value).
    expected_asks : slots the agent is expected to ask the scripted user for.
    """

    id: str
    name: str
    persona: str
    goal: str
    initial_message: str
    description: str = ""
    max_turns: int = 12
    expected: Dict[str, Any] = field(default_factory=dict)
    expected_signals: List[str] = field(default_factory=list)
    forbidden_signals: List[str] = field(default_factory=list)
    engine: str = "scripted"
    facts: Dict[str, str] = field(default_factory=dict)
    expected_asks: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    tier: str = "regular"
    status: str = "active"
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Scenario":
        """Build from a plain mapping (YAML/JSON); unknown keys land in `extra`."""
        known = {f for f in cls.__dataclass_fields__ if f != "extra"}
        kw = {k: v for k, v in d.items() if k in known}
        extra = {k: v for k, v in d.items() if k not in known}
        return cls(extra=extra, **kw)


@dataclass
class Turn:
    """One exchange plus the agent's state after it.

    signals  : application signals that fired on this turn.
    observed : what a scripted user noticed (``answered``: slot it answered,
               ``deviations``: list of strings such as "repeated_ask:card_no").
    """

    n: int
    user: str
    bot: str
    state_after: Optional[str] = None
    slots_after: Dict[str, Any] = field(default_factory=dict)
    signals: List[str] = field(default_factory=list)
    observed: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Run:
    """A recorded run of one scenario."""

    scenario_id: str
    turns: List[Turn] = field(default_factory=list)
    final_context: Dict[str, Any] = field(default_factory=dict)
    status: str = "finished"   # finished | error | aborted
    run_id: Optional[str] = None
    items: Optional[Dict[str, Any]] = None   # judge checklist: item_id -> {"score": 0|1, ...}
    score: Optional[float] = None
    critical_issues: List[str] = field(default_factory=list)

    @property
    def signals(self) -> FrozenSet[str]:
        out = set()
        for t in self.turns:
            out.update(t.signals or [])
        return frozenset(out)


@dataclass
class Vocabulary:
    """What the application understands; the validator checks scenarios against it."""

    states: FrozenSet[str] = frozenset()
    slots: FrozenSet[str] = frozenset()
    tags: FrozenSet[str] = frozenset()
    engines: FrozenSet[str] = frozenset({"scripted", "markov", "llm"})
    tiers: FrozenSet[str] = frozenset({"smoke", "regular", "weekly"})
    statuses: FrozenSet[str] = frozenset({"active", "wip", "disabled"})


@dataclass(frozen=True)
class Issue:
    scenario_id: str
    kind: str   # missing_field | unknown_field | invalid_value | duplicate_id | inconsistent
    message: str


_REQUIRED = ("id", "name", "persona", "goal", "initial_message")
_EXPECTED_KEYS = frozenset({"state", "forbid_state", "slots_required", "requires_slot_change"})
# "20 June" is fine in June and past the booking horizon by August: the agent
# re-asks forever and the run dies in a loop. Day-month patterns, two scripts.
_ABSOLUTE_DATE = re.compile(
    r"\b\d{1,2}\s+(?:янв|фев|мар|апр|ма[яй]|июн|июл|авг|сен|окт|ноя|дек|"
    r"jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-zа-я]*\b|"
    r"\b\d{1,2}[./]\d{1,2}[./]\d{2,4}\b",
    re.IGNORECASE,
)


def _nonempty_str(v: Any) -> bool:
    return isinstance(v, str) and bool(v.strip())


def validate_scenarios(scenarios: Iterable[Dict[str, Any]],
                       vocab: Optional[Vocabulary] = None,
                       *, forbid_absolute_dates: bool = True) -> List[Issue]:
    """Structural check of scenario mappings; returns issues instead of raising,
    so the caller (test, CI gate, admin page) decides what blocks."""
    vocab = vocab or Vocabulary()
    known = set(Scenario.__dataclass_fields__) - {"extra"} | {"allow_absolute_dates"}
    issues: List[Issue] = []
    seen: Dict[str, int] = {}
    for d in scenarios:
        sid = str(d.get("id", "?"))
        seen[sid] = seen.get(sid, 0) + 1
        if seen[sid] == 2:
            issues.append(Issue(sid, "duplicate_id", f"id {sid!r} appears more than once"))
        for f in _REQUIRED:
            if not _nonempty_str(d.get(f)):
                issues.append(Issue(sid, "missing_field", f"{f} is required"))
        for k in d:
            if k not in known:
                issues.append(Issue(sid, "unknown_field", f"unknown field {k!r}"))
        mt = d.get("max_turns", 12)
        if not isinstance(mt, int) or mt <= 0:
            issues.append(Issue(sid, "invalid_value", f"max_turns must be a positive int, got {mt!r}"))

        exp = d.get("expected") or {}
        if not isinstance(exp, dict):
            issues.append(Issue(sid, "invalid_value", "expected must be a mapping"))
            exp = {}
        for k in exp:
            if k not in _EXPECTED_KEYS:
                issues.append(Issue(sid, "unknown_field", f"expected.{k} is not a known assertion"))
        for k in ("state", "forbid_state"):
            v = exp.get(k)
            if v is not None and vocab.states and v not in vocab.states:
                issues.append(Issue(sid, "invalid_value", f"expected.{k}={v!r} is not a known state"))
        if exp.get("state") and exp.get("state") == exp.get("forbid_state"):
            issues.append(Issue(sid, "inconsistent", "expected.state equals expected.forbid_state"))
        for s in exp.get("slots_required") or []:
            if vocab.slots and s not in vocab.slots:
                issues.append(Issue(sid, "invalid_value", f"slot {s!r} is not a known slot"))
        rsc = exp.get("requires_slot_change")
        if rsc and vocab.slots and rsc not in vocab.slots:
            issues.append(Issue(sid, "invalid_value", f"requires_slot_change={rsc!r} is not a known slot"))

        for t in d.get("tags") or []:
            if vocab.tags and t not in vocab.tags:
                issues.append(Issue(sid, "invalid_value", f"tag {t!r} is not in the vocabulary"))
        for fld, allowed in (("engine", vocab.engines), ("tier", vocab.tiers), ("status", vocab.statuses)):
            v = d.get(fld)
            if v is not None and allowed and v not in allowed:
                issues.append(Issue(sid, "invalid_value", f"{fld}={v!r} is not one of {sorted(allowed)}"))

        facts = d.get("facts") or {}
        for s in list(facts) + list(d.get("expected_asks") or []):
            if vocab.slots and s not in vocab.slots:
                issues.append(Issue(sid, "invalid_value", f"{s!r} in facts/expected_asks is not a known slot"))
        if d.get("engine") == "scripted" and not facts:
            issues.append(Issue(sid, "inconsistent", "scripted engine needs facts to answer with"))

        if forbid_absolute_dates and not d.get("allow_absolute_dates"):
            for fld in ("persona", "goal", "initial_message"):
                txt = d.get(fld) or ""
                if isinstance(txt, str) and _ABSOLUTE_DATE.search(txt):
                    issues.append(Issue(sid, "invalid_value",
                                        f"{fld} contains an absolute date; it will expire"))
            for s, v in facts.items():
                if isinstance(v, str) and _ABSOLUTE_DATE.search(v) and "birth" not in s:
                    issues.append(Issue(sid, "invalid_value",
                                        f"facts.{s} contains an absolute date; it will expire"))
    return issues
