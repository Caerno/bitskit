"""Thompson-sampling scheduler for stochastic test scenarios.

Regression suites for LLM applications are expensive and flaky: one run of a
scenario is a coin flip with an unknown pass rate. `ThompsonScheduler` keeps a
Beta posterior per scenario, spends the next run where it is most likely to
find a failure (Thompson sampling on the failure probability) and tells you
when to stop: every scenario is *decided* against the pass threshold, or its
posterior interval is narrow enough, or the budget is gone.

    sched = ThompsonScheduler(["happy_path", "reschedule", "angry"],
                              threshold=0.9, seed=0)
    while not sched.done(budget=60):
        name = sched.pick()
        sched.update(name, passed=run_once(name))
    print(sched.report())

What a verdict costs is set by the threshold, not by the scheduler: proving
"passes at least 90 % of the time" at 95 % credibility under a flat prior takes
35 clean runs in a row (0.025 ** (1/36) > 0.9). Lower `threshold` or `level`
when that is too expensive; spending is where Thompson sampling helps.

Decided scenarios are retired from `pick()`: otherwise a scenario known to be
broken keeps winning the draw (its failure probability is ~1) and the budget
never reaches the ones still in doubt.

No LLM, no I/O: `update()` takes a bool, everything else is arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

__all__ = ["Arm", "ThompsonScheduler", "pass_power", "beta_interval"]


@dataclass
class Arm:
    """Posterior state of one scenario: Beta(alpha, beta) over its pass rate."""

    name: str
    alpha: float = 1.0
    beta: float = 1.0
    runs: int = 0
    passes: int = 0
    history: List[bool] = field(default_factory=list)
    _interval: Optional[Tuple[float, float]] = field(default=None, repr=False)

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def variance(self) -> float:
        n = self.alpha + self.beta
        return self.alpha * self.beta / (n * n * (n + 1))


def pass_power(alpha: float, beta: float, k: int) -> float:
    """E[p^k] under Beta(alpha, beta): probability of k consecutive passes.

    Closed form: prod_{i<k} (alpha + i) / (alpha + beta + i). This is the
    tau-bench pass^k statistic with the posterior integrated out.
    """
    if k < 0:
        raise ValueError("k must be >= 0")
    out = 1.0
    for i in range(k):
        out *= (alpha + i) / (alpha + beta + i)
    return out


def beta_interval(alpha: float, beta: float, level: float = 0.95, *,
                  rng: Optional[np.random.Generator] = None,
                  draws: int = 20_000) -> Tuple[float, float]:
    """Equal-tailed credible interval of Beta(alpha, beta) by Monte Carlo.

    numpy has no Beta quantile function and scipy is not a dependency; with
    20 000 draws the quantile error is ~0.005, below any decision threshold
    one would set on a pass rate.
    """
    if not 0 < level < 1:
        raise ValueError("level must be in (0, 1)")
    rng = np.random.default_rng(0) if rng is None else rng
    sample = rng.beta(alpha, beta, size=draws)
    lo, hi = np.quantile(sample, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


class ThompsonScheduler:
    """Allocate scenario runs by Thompson sampling on the failure probability.

    Parameters
    ----------
    scenarios : names of the scenarios (arms).
    threshold : pass rate a scenario must clear; a scenario is *decided* once
        its credible interval lies entirely above or below it.
    level : credibility of the interval (0.95 = 95 %).
    width : optional; a scenario whose interval is already narrower than this
        is also retired — paying for more runs would not change the verdict.
    max_runs : optional cap per scenario. A scenario whose true pass rate sits
        right at the threshold (0.87 against 0.9) cannot be decided in any
        affordable number of runs, and Thompson sampling keeps feeding it — on
        one seed it took 101 of 120 runs and left a perfect scenario without a
        verdict. The cap retires it as 'undecided' and frees the budget.
        (`width` is a poor substitute: an all-pass scenario's interval stays
        wide until it is proven, so `width` retires it unproven.)
    min_runs : no scenario is retired before this many runs. Under a flat
        prior a single failure already puts the 95 % interval below 0.9, so
        without a floor 5 % of genuinely good scenarios would be branded
        'fail' on their first run.
    prior : (alpha, beta) of the Beta prior on the pass rate; (1, 1) is flat.
        Per-scenario priors: pass a dict name -> (alpha, beta).
    seed : seed for the sampler; same seed + same updates = same picks.
    """

    def __init__(self, scenarios: Iterable[str], *, threshold: float = 0.9,
                 level: float = 0.95, width: Optional[float] = None,
                 min_runs: int = 3, max_runs: Optional[int] = None,
                 prior=(1.0, 1.0),
                 seed: Optional[int] = None):
        names = list(scenarios)
        if not names:
            raise ValueError("at least one scenario is required")
        if len(set(names)) != len(names):
            raise ValueError("scenario names must be unique")
        if not 0 < threshold < 1:
            raise ValueError("threshold must be in (0, 1)")
        if not 0 < level < 1:
            raise ValueError("level must be in (0, 1)")
        if width is not None and width <= 0:
            raise ValueError("width must be positive")
        if min_runs < 0:
            raise ValueError("min_runs must be >= 0")
        if max_runs is not None and max_runs < max(1, min_runs):
            raise ValueError("max_runs must be >= min_runs and >= 1")
        self.min_runs = min_runs
        self.max_runs = max_runs
        self.threshold = threshold
        self.level = level
        self.width = width
        self.rng = np.random.default_rng(seed)
        self._irng = np.random.default_rng(seed)  # intervals, apart from picks
        self.arms: Dict[str, Arm] = {}
        for name in names:
            a, b = prior[name] if isinstance(prior, dict) else prior
            if a <= 0 or b <= 0:
                raise ValueError("prior parameters must be positive")
            self.arms[name] = Arm(name, float(a), float(b))

    # -- posterior summaries -----------------------------------------------

    def interval(self, name: str) -> Tuple[float, float]:
        """Credible interval of the scenario's pass rate (cached per update)."""
        arm = self.arms[name]
        if arm._interval is None:
            arm._interval = beta_interval(arm.alpha, arm.beta, self.level,
                                          rng=self._irng)
        return arm._interval

    def status(self, name: str) -> str:
        """'pass' if the whole interval is above the threshold, 'fail' if it is
        below, else 'undecided'."""
        lo, hi = self.interval(name)
        if lo >= self.threshold:
            return "pass"
        if hi < self.threshold:
            return "fail"
        return "undecided"

    def active(self) -> List[str]:
        """Scenarios still worth a run: under `min_runs`, or undecided and
        not yet narrow enough."""
        out = []
        for name, arm in self.arms.items():
            if self.max_runs is not None and arm.runs >= self.max_runs:
                continue
            if arm.runs < self.min_runs:
                out.append(name)
                continue
            if self.status(name) != "undecided":
                continue
            if self.width is not None:
                lo, hi = self.interval(name)
                if hi - lo <= self.width:
                    continue
            out.append(name)
        return out

    @property
    def total_runs(self) -> int:
        return sum(a.runs for a in self.arms.values())

    # -- allocation ---------------------------------------------------------

    def pick(self) -> Optional[str]:
        """Scenario to run next, or None when nothing is left to learn.

        Argmax of the sampled failure probability over active scenarios.
        Sampling from the posterior (rather than taking the mean) is what
        keeps rarely-run scenarios in play: a wide posterior sometimes draws
        a high failure probability and gets its turn.
        """
        best, best_fail = None, -1.0
        for name in self.active():
            arm = self.arms[name]
            fail = 1.0 - self.rng.beta(arm.alpha, arm.beta)
            if fail > best_fail:
                best, best_fail = name, fail
        return best

    def update(self, name: str, passed: bool) -> None:
        arm = self.arms[name]
        arm.runs += 1
        arm.history.append(bool(passed))
        if passed:
            arm.passes += 1
            arm.alpha += 1
        else:
            arm.beta += 1
        arm._interval = None

    def done(self, *, budget: Optional[int] = None) -> bool:
        """True when the budget is spent or no scenario is active."""
        if budget is not None and self.total_runs >= budget:
            return True
        return not self.active()

    # -- reporting ----------------------------------------------------------

    def rows(self, *, k: int = 3) -> List[dict]:
        """One dict per scenario: runs, passes, posterior mean, interval,
        pass^k and the verdict against the threshold. Sorted worst first.
        Plain Python: no pandas needed."""
        rows = []
        for name, arm in self.arms.items():
            lo, hi = self.interval(name)
            rows.append({
                "scenario": name,
                "runs": arm.runs,
                "passes": arm.passes,
                "mean": arm.mean,
                "lo": lo,
                "hi": hi,
                f"pass^{k}": pass_power(arm.alpha, arm.beta, k),
                "verdict": self.status(name),
            })
        return sorted(rows, key=lambda r: (r["mean"], r["runs"]))

    def report(self, *, k: int = 3):
        """`rows()` as a pandas DataFrame (needs pandas)."""
        try: from ._deps import need
        except ImportError: from _deps import need  # flat drop-in: bandit.py and _deps.py side by side
        return need("pandas", "ThompsonScheduler.report").DataFrame(self.rows(k=k))

    def run(self, run_once, *, budget: int, k: int = 3):
        """Drive the loop: pick -> run_once(name) -> update, until `done()`.

        `run_once(name)` must return a truthy value for a pass. Returns the
        final `rows(k)`, worst scenario first; `report(k)` gives the same as a
        DataFrame. Raising inside `run_once` aborts the loop; the state
        collected so far stays on the scheduler.
        """
        if budget <= 0:
            raise ValueError("budget must be positive")
        while not self.done(budget=budget):
            name = self.pick()
            self.update(name, bool(run_once(name)))
        return self.rows(k=k)
