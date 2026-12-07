'''bitskitten - small tools for data work and for LLM bots and agents.

    from bitskitten import imperfection, NanFixer, Digitalize      # pip install 'bitskitten[eda,ml]'
    from bitskitten import ThompsonScheduler                        # numpy only
    from bitskitten.qa import Scenario, Suite                       # numpy only
    from bitskitten.llm import MemoryTools, run_anthropic           # numpy only: memory tools for LLM agents
    from bitskitten.process import load, Run, run_process           # numpy only: an agent walking a BPMN process
    from bitskitten.search import Index, Memory, fetch_model        # pip install 'bitskitten[search]'; Memory = on SQLite
    from bitskitten.facts import Facts                               # standard library: facts with a time window, on SQLite
    python -m bitskitten.mcp_server --db memory.db                  # pip install 'bitskitten[mcp]'; the above as an MCP server
    from bitskitten.nollm import Bot, Cards, as_delegate             # a bot with no LLM; 'bitskitten[nollm]' for YAML configs

One distribution, independent parts: a name is imported only when you use it, so `import bitskitten` and the
light parts (qa, bandit, metrics, input, llm, process, codegraph, nollm, facts) do not load pandas, scikit-learn or matplotlib. A part whose extra is
not installed says which one to install. Submodules stay importable on their own (`from bitskitten import output`).
'''
import importlib
import importlib.util

from ._deps import missing as _missing

__version__ = "0.8.3"

_EXPORTS = {
    "ThompsonScheduler": "bandit", "pass_power": "bandit",
    "Digitalize": "classes", "Encoder": "classes", "FeatureTrans": "classes", "NanFixer": "classes",
    "SlowPolyLinearReg": "classes",
    "number": "input",
    "harmonic_from_confusion": "metrics", "harmonic_score": "metrics", "harmonic_scorer": "metrics",
    "text_imperfection": "text",
    "imperfection": "output", "informer": "output", "informer_print": "output", "multicolumn": "output",
    "plot_conf_map": "output", "plot_some_scatters": "output", "img_squeeze": "output", "img_framaker": "output",
    "Index": "search", "Memory": "search", "fetch_model": "search",
    "MemoryTools": "llm", "FactTools": "llm", "Facts": "facts", "run_anthropic": "llm", "run_openai": "llm",
    "load_process": "process", "Run": "process", "run_process": "process",
}
_SUBMODULES = {"bandit", "classes", "input", "metrics", "text", "output", "qa", "search", "llm", "process", "codegraph", "nollm", "facts"}

_MODULE_EXTRA = {"classes": "ml", "metrics": "ml", "output": "eda", "text": "eda", "search": "search"}
_NEEDS = {"classes": ("pandas", "sklearn"), "output": ("pandas", "matplotlib", "seaborn"), "text": ("pandas",),
          "harmonic_scorer": ("sklearn",)}


def _found(p):
    try:
        return importlib.util.find_spec(p) is not None
    except (ImportError, ValueError):
        return False


def _have(name):
    return all(_found(p) for p in _NEEDS.get(_EXPORTS[name], ()) + _NEEDS.get(name, ()))


__all__ = [n for n in _EXPORTS if _have(n)]  # `from bitskitten import *` takes what the installed extras allow


_ALIAS = {"load_process": "load"}


def __getattr__(name):
    mod = _EXPORTS.get(name) or (name if name in _SUBMODULES else None)
    if mod is None:
        raise AttributeError(f"module 'bitskitten' has no attribute {name!r}")
    try:
        m = importlib.import_module(f".{mod}", __name__)
    except ModuleNotFoundError as e:
        if e.name and e.name.split(".")[0] != __name__:
            raise _missing(e.name, f"bitskitten.{name}", _MODULE_EXTRA.get(mod)) from e
        raise
    value = m if name == mod else getattr(m, _ALIAS.get(name, name))
    globals()[name] = value
    return value


def __dir__():  # names whose extra is missing are left out, so help() and other walkers of dir() do not fail on them
    return sorted(set(globals()) | set(__all__) | {m for m in _SUBMODULES if all(_found(p) for p in _NEEDS.get(m, ()))})
