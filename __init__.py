'''bitskitten - small tools for data work and for LLM bots and agents.

    from bitskitten import imperfection, NanFixer, Digitalize      # pip install 'bitskitten[eda,ml]'
    from bitskitten import ThompsonScheduler                        # numpy only
    from bitskitten.qa import Scenario, Suite                       # numpy only

One distribution, independent parts: a name is imported only when you use it, so `import bitskitten` and the
light parts (qa, bandit, metrics, input) do not load pandas, scikit-learn or matplotlib. A part whose extra is
not installed says which one to install. Submodules stay importable on their own (`from bitskitten import output`).
'''
import importlib

from ._deps import hint as _hint

__version__ = "0.5.0"

_EXPORTS = {
    "ThompsonScheduler": "bandit", "pass_power": "bandit",
    "Digitalize": "classes", "Encoder": "classes", "FeatureTrans": "classes", "NanFixer": "classes",
    "SlowPolyLinearReg": "classes",
    "number": "input",
    "harmonic_from_confusion": "metrics", "harmonic_score": "metrics", "harmonic_scorer": "metrics",
    "text_imperfection": "text",
    "imperfection": "output", "informer": "output", "informer_print": "output", "multicolumn": "output",
    "plot_conf_map": "output", "plot_some_scatters": "output", "img_squeeze": "output", "img_framaker": "output",
}
_SUBMODULES = {"bandit", "classes", "input", "metrics", "text", "output", "qa"}

__all__ = list(_EXPORTS)


_MODULE_EXTRA = {"classes": "ml", "metrics": "ml", "output": "eda", "text": "eda"}


def __getattr__(name):
    mod = _EXPORTS.get(name) or (name if name in _SUBMODULES else None)
    if mod is None:
        raise AttributeError(f"module 'bitskitten' has no attribute {name!r}")
    try:
        m = importlib.import_module(f".{mod}", __name__)
    except ModuleNotFoundError as e:
        if e.name and e.name.split(".")[0] != __name__:
            raise ImportError(_hint(e.name, f"bitskitten.{name}", _MODULE_EXTRA.get(mod))) from e
        raise
    value = m if name == mod else getattr(m, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS) | _SUBMODULES)
