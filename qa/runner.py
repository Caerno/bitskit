"""Run scenarios against a bot: simulate, gate, judge, schedule.

    suite = Suite(scenarios, new_bot=lambda sc: MyBot(), new_user=make_user,
                  gates={"collecting_states": {"collecting_card_no"}},
                  judge=Judge(model, checklist))
    result = suite.run(budget=60, threshold=0.9, seed=0)
    print(result.report)                       # per scenario: runs, mean, interval, verdict
    print(format_report(result.failures))      # what broke, grouped

Order of checks inside one run, cheapest first: the outcome against the
scenario and the trace invariants need no model; the judge is called only when
both are clean. A run that fails a gate is a failure for the scheduler and
shows up in the failure report under ``gate:<code>``; a run the judge could
not score is *no verdict* — it spends budget but does not move the posterior.

The bot is ``bot(user_text) -> str | BotStep``; return a ``BotStep`` to expose
state, slots and fired signals so the invariants have something to check.
``new_bot(scenario)`` is called once per run, so every run starts clean.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Union


from ..bandit import ThompsonScheduler
from .checks import check_run, validate_run
from .failures import FailureReport, group_failures
from .judge import Judge
from .scenario import Run, Scenario, Turn

__all__ = ["BotStep", "Outcome", "SuiteResult", "Suite", "simulate"]


@dataclass
class BotStep:
    text: str
    state: Optional[str] = None
    slots: Dict[str, Any] = field(default_factory=dict)
    signals: List[str] = field(default_factory=list)


Bot = Callable[[str], Union[str, BotStep]]


def simulate(scenario: Scenario, bot: Bot, user: Any, *, run_id: Optional[str] = None) -> Run:
    """Play one dialogue: the scenario's initial message, then the user reacts
    to every bot reply until it returns ``None`` or ``max_turns`` is reached
    (then ``final_context["truncated"]`` is set). A bot exception ends the run
    with status "error"; the turns so far are kept."""
    run = Run(scenario.id, run_id=run_id)
    if hasattr(user, "start"):
        user.start(scenario.initial_message)
    msg: Optional[str] = scenario.initial_message
    state, slots = None, {}
    for n in range(1, scenario.max_turns + 1):
        try:
            step = bot(msg)
        except Exception as e:  # noqa: BLE001 — the bot's failure is the finding
            run.status = "error"
            run.final_context = {"state": state, "slots": slots, "error": f"{type(e).__name__}: {e}"}
            return run
        if not isinstance(step, BotStep):  # a str, or any object with text (and state, slots, signals: nollm.Step)
            step = (BotStep(str(step.text), getattr(step, "state", None), dict(getattr(step, "slots", None) or {}),
                            list(getattr(step, "signals", None) or [])) if hasattr(step, "text") else BotStep(str(step)))
        state = step.state if step.state is not None else state
        slots = dict(step.slots) if step.slots else slots
        turn = Turn(n, msg, step.text, state_after=state, slots_after=dict(slots),
                    signals=list(step.signals))
        run.turns.append(turn)
        msg, observed = user.next_message(step.text)
        turn.observed = observed or {}
        if msg is None:
            run.final_context = {"state": state, "slots": slots}
            return run
    run.final_context = {"state": state, "slots": slots, "truncated": True}
    return run


@dataclass
class Outcome:
    run: Run
    passed: Optional[bool]          # None = no verdict (judge could not score)
    reasons: List[str] = field(default_factory=list)
    verdict: Optional[Dict[str, Any]] = None


@dataclass(init=False)
class SuiteResult:
    rows: List[Dict[str, Any]]      # ThompsonScheduler.rows(): one dict per scenario, worst first
    outcomes: List[Outcome]
    failures: FailureReport
    spent: int

    def __init__(self, rows=None, outcomes=None, failures=None, spent=0, report=None):
        """rows; or, as before 0.5.0, report = a DataFrame of them (also accepted in place of rows)"""
        if report is None and hasattr(rows, "to_dict"): rows, report = None, rows
        self._report = report
        self.rows = report.to_dict("records") if rows is None and report is not None else list(rows or [])
        self.outcomes, self.failures, self.spent = list(outcomes or []), failures, spent

    @property
    def report(self):
        """`rows` as a pandas DataFrame (needs pandas); built once"""
        if self._report is None:
            from .._deps import need
            self._report = need("pandas", "SuiteResult.report").DataFrame(self.rows)
        return self._report


@dataclass
class Suite:
    scenarios: Sequence[Scenario]
    new_bot: Callable[[Scenario], Bot]
    new_user: Callable[[Scenario, int], Any]
    gates: Mapping[str, Any] = field(default_factory=dict)   # kwargs for check_run
    judge: Optional[Judge] = None
    judge_repeat: int = 1
    judge_pass: float = 0.8          # total score a judged run must reach
    item_class: Mapping[str, str] = field(default_factory=dict)
    priority: Sequence[str] = ()

    def __post_init__(self):
        ids = [s.id for s in self.scenarios]
        if len(set(ids)) != len(ids):
            raise ValueError("scenario ids must be unique")
        self._by_id = {s.id: s for s in self.scenarios}

    def run_once(self, scenario: Scenario, seed: int = 0) -> Outcome:
        run = simulate(scenario, self.new_bot(scenario), self.new_user(scenario, seed),
                       run_id=f"{scenario.id}#{seed}")
        if run.status == "error":
            run.items = None
            return Outcome(run, False, [f"bot error: {run.final_context.get('error')}"])

        res = validate_run(run, scenario)
        kw = dict(self.gates)
        kw.setdefault("expected_asks", scenario.expected_asks or None)
        violations = check_run(run.turns, **kw)
        codes = res.codes + [v.invariant for v in violations]
        if codes:
            run.items = {f"gate:{c}": {"score": 0} for c in codes}
            run.critical_issues = (res.failures + [v.detail for v in violations])[:2]
            return Outcome(run, False, res.failures + [v.detail for v in violations])

        if self.judge is None or scenario.extra.get("no_judge"):
            run.items = {}
            return Outcome(run, True)
        v = (self.judge.evaluate_repeated(run, scenario, n=self.judge_repeat) if self.judge_repeat > 1
             else self.judge.evaluate(run, scenario))
        if v is None or v.get("total_score") is None:
            run.status = "unscored"
            return Outcome(run, None, ["judge returned no verdict"])
        self.judge.apply(run, v)
        ok = v["total_score"] >= self.judge_pass
        return Outcome(run, ok, [] if ok else [f"judge score {v['total_score']} < {self.judge_pass}"], v)

    def run(self, *, budget: int, threshold: float = 0.9, seed: int = 0,
            **scheduler_kw) -> SuiteResult:
        """Spend up to ``budget`` runs where the scheduler expects failures;
        stops early when every scenario is decided."""
        if budget <= 0:
            raise ValueError("budget must be positive")
        sched = ThompsonScheduler([s.id for s in self.scenarios], threshold=threshold,
                                  seed=seed, **scheduler_kw)
        outcomes: List[Outcome] = []
        spent = 0
        while spent < budget and not sched.done():
            sid = sched.pick()
            out = self.run_once(self._by_id[sid], seed=seed * 100_003 + spent)
            outcomes.append(out)
            spent += 1
            if out.passed is not None:
                sched.update(sid, out.passed)
        return SuiteResult(sched.rows(), outcomes, self.failure_report(outcomes), spent)

    def failure_report(self, outcomes: Sequence[Outcome]) -> FailureReport:
        gate_items = {k for o in outcomes for k in (o.run.items or {}) if k.startswith("gate:")}
        item_class = {**{k: "gate" for k in gate_items}, **self.item_class}
        priority = ["gate", *[p for p in self.priority if p != "gate"]]
        return group_failures([o.run for o in outcomes], item_class, priority)
