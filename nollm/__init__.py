"""A bot with no LLM at run time, set up by one YAML: skills propose a move (reference cards, catalog matching, forms,
phrases, reflective listening), a judge picks one, an emergency policy decides what to do with LLM functions while the
LLM is down. State is JSON kept by the caller.

    from bitskitten.nollm import Bot, Session, examples_dir
    bot = Bot.from_yaml(f"{examples_dir()}/support.yaml")     # pip install 'bitskitten[nollm]' for YAML
    step = bot.turn("как вернуть товар?", state=None)          # step.text, step.action, step.memory -> next turn
    Session(bot)("привет")                                       # keeps the state itself; a BotStep for bitskitten.qa

Shared with the LLM side: `Cards` (the reference behind the search interface of bitskitten.search.Index, for
bitskitten.llm.MemoryTools), `as_delegate` (the bot as the executor of BPMN steps in bitskitten.process.run_process),
`Bot(log=...)` (one "bot_turn" line per turn in the usage log, counted by `python -m bitskitten.llm.report`).
"""
import os

from .bot import Bot, Session, Step
from .delegate import as_delegate
from .gateway import Gateway
from .memory import Cards


def examples_dir():
    """folder with five example configs: support, sales, info, hr, psychologist (data made up)"""
    return os.path.join(os.path.dirname(__file__), "examples")


__all__ = ["Bot", "Session", "Step", "Gateway", "Cards", "as_delegate", "examples_dir"]
