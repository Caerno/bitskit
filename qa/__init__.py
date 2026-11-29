"""Judge-free regression testing for dialogue agents.

A `Scenario` says what a simulated user wants and what the agent must end up
with; a `Run` is what actually happened, turn by turn, with the agent's state
after each turn. Everything in this package is plain arithmetic over those two
records — no model calls, no I/O — so it can gate a pull request in seconds:

    from bitskitten.qa import Scenario, Run, Turn, validate_run, check_run

    scenario = Scenario(id="renew", name="Renew a library card", persona="...",
                        goal="renew the card", initial_message="Hi, my card expired",
                        expected={"state": "renewed", "slots_required": ["card_no"]})
    run = Run(scenario_id="renew", turns=[Turn(1, "Hi, my card expired", "Card number?",
                                                state_after="collecting_card_no")],
              final_context={"state": "renewed", "slots": {"card_no": "123"}})
    validate_run(run, scenario).failures   # [] when the outcome matches
    check_run(run.turns, collecting_states={"collecting_card_no"})   # loop / repeat invariants

Around that: simulated users (`ScriptedUser`, `MarkovUsers`, `CallableUser`),
a checklist `Judge` over any ``model(prompt) -> str`` with majority quorum and
calibration against human labels, and `Suite`, which lets `ThompsonScheduler`
pick the next scenario, runs the cheap gates first and calls the judge only on
runs that pass them. `group_failures` tells you what broke, grouped by signature.
"""

from .scenario import Issue, Run, Scenario, Turn, Vocabulary, validate_scenarios
from .checks import (
    ValidatorResult,
    Violation,
    check_grounded_numbers,
    check_no_progress_loop,
    check_run,
    check_script_adherence,
    check_slot_validity,
    check_stuck_state,
    validate_run,
)
from .failures import FailureGroup, FailureReport, classify_items, format_report, group_failures
from .users import CallableUser, MarkovUser, MarkovUsers, ScriptedUser, TopicClassifier
from .judge import Checklist, ChecklistItem, Judge, item_agreement, item_agreement_rows, pick_threshold
from .runner import BotStep, Suite, SuiteResult, simulate

__all__ = [
    "Scenario", "Turn", "Run", "Vocabulary", "Issue", "validate_scenarios",
    "ValidatorResult", "Violation", "validate_run", "check_run",
    "check_stuck_state", "check_no_progress_loop", "check_slot_validity",
    "check_grounded_numbers", "check_script_adherence",
    "FailureGroup", "FailureReport", "classify_items", "group_failures", "format_report",
    "ScriptedUser", "TopicClassifier", "MarkovUsers", "MarkovUser", "CallableUser",
    "Checklist", "ChecklistItem", "Judge", "item_agreement", "item_agreement_rows", "pick_threshold",
    "BotStep", "Suite", "SuiteResult", "simulate",
]
