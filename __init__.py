'''bitskitten - small helpers for EDA, plotting and feature encoding.

    from bitskitten import imperfection, NanFixer, Digitalize

Submodules stay importable on their own (`from bitskitten import output`),
which is also how the zipped drop-in build is used: `from classes import NanFixer`.
'''

__version__ = "0.4.0"

from .bandit import ThompsonScheduler, pass_power
from .classes import Digitalize, Encoder, FeatureTrans, NanFixer, SlowPolyLinearReg
from .input import number
from .metrics import harmonic_from_confusion, harmonic_score, harmonic_scorer
from .text import text_imperfection
from .output import (
    imperfection,
    img_framaker,
    img_squeeze,
    informer,
    informer_print,
    multicolumn,
    plot_conf_map,
    plot_some_scatters,
)

__all__ = [
    "ThompsonScheduler", "pass_power",
    "Digitalize", "Encoder", "FeatureTrans", "NanFixer", "SlowPolyLinearReg",
    "number",
    "harmonic_from_confusion", "harmonic_score", "harmonic_scorer",
    "text_imperfection",
    "imperfection", "informer", "informer_print", "multicolumn",
    "plot_conf_map", "plot_some_scatters", "img_squeeze", "img_framaker",
]
