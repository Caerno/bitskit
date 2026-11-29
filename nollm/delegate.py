"""The no-LLM bot as the executor of BPMN steps: `run_process(..., delegate=as_delegate(bot))`.
The same graph, a different executor: a step the bot can close it closes with no LLM call; the rest goes to the LLM agent."""

import re

DONE = ("answer", "done")  # bot actions that close a step; ask / offer / handoff / close / llm leave it to the agent


def answered(bot_step):
    """a real answer: answer / done from a skill, not the canned text of an emergency policy (_policy, emergency:<function>)"""
    return bot_step.action in DONE and not any(x == "_policy" or x.startswith("emergency:") for x in bot_step.signals)


def _norm(s):
    return re.sub(r"\s+", " ", str(s).strip().lower())


def _outcome(step, bot_step):
    """the option named like the bot's action (case and spaces aside), else the step's only normal outcome: boundary and
    event-subprocess outcomes (timer, error, message) are what happens instead of the step, not its result"""
    opts = step.get("options") or []
    hit = [o["label"] for o in opts if _norm(o["label"]) == _norm(bot_step.action)]
    if hit: return hit[0]
    normal = [o["label"] for o in opts if not o.get("boundary") and not o.get("event_sub")]
    return normal[0] if len(normal) == 1 else None


def as_delegate(bot, when=None, text=None, outcome=None, llm_up=None, then=None):
    """-> delegate(step, run) for bitskitten.process.run_process.
    when(step) -> bool: which steps the bot takes (default: extension property executor = "nollm").
    text(step, run) -> the bot's input (default: run.data["question"], else the step name).
    outcome(step, bot_step) -> an outcome label or None (default: the step's only outcome, or the one named like the bot's
    action, else the step's only outcome besides boundary events). The bot's reply without its banner and greeting becomes
    the step summary and its slots go to the run data.
    A bot action outside answer / done, a canned emergency-policy text, or no outcome -> None: the step goes on to `then`
    (another delegate) or the LLM agent."""
    when = when or (lambda step: (step.get("props") or {}).get("executor") == "nollm")
    text = text or (lambda step, run: str(run.data.get("question") or step["name"]))
    outcome = outcome or _outcome

    def delegate(step, run):
        if when(step):
            s = bot.turn(text(step, run), None, llm_up)
            body = s.text if getattr(s, "body", None) is None else s.body  # without the banner and the greeting
            label = outcome(step, s) if answered(s) and body else None
            if label is not None:
                return (label, body, dict(s.slots)) if s.slots else (label, body)
        return then(step, run) if then else None

    return delegate
