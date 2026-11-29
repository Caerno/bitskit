import numpy as np
import pytest

from bitskitten.bandit import ThompsonScheduler, beta_interval, pass_power


def _coin(rates, seed=0):
    rng = np.random.default_rng(seed)
    return lambda name: rng.random() < rates[name]


def test_pass_power_matches_brute_force():
    a, b, k = 7.0, 3.0, 4
    rng = np.random.default_rng(1)
    mc = np.mean(rng.beta(a, b, size=200_000) ** k)
    assert pass_power(a, b, k) == pytest.approx(mc, abs=0.003)
    assert pass_power(a, b, 0) == 1.0
    assert pass_power(a, b, 1) == pytest.approx(a / (a + b))


def test_beta_interval_brackets_mean_and_shrinks():
    lo, hi = beta_interval(2, 2)
    assert lo < 0.5 < hi
    lo2, hi2 = beta_interval(200, 200)
    assert hi2 - lo2 < hi - lo
    assert 0.45 < lo2 and hi2 < 0.55


def test_bad_inputs():
    with pytest.raises(ValueError):
        ThompsonScheduler([])
    with pytest.raises(ValueError):
        ThompsonScheduler(["a", "a"])
    with pytest.raises(ValueError):
        ThompsonScheduler(["a"], prior=(0, 1))
    with pytest.raises(ValueError):
        ThompsonScheduler(["a"], threshold=1.0)
    with pytest.raises(ValueError):
        ThompsonScheduler(["a"], width=0)
    with pytest.raises(ValueError):
        pass_power(1, 1, -1)
    with pytest.raises(ValueError):
        ThompsonScheduler(["a"]).run(lambda n: True, budget=0)


def test_update_bookkeeping():
    s = ThompsonScheduler(["a"], seed=0)
    s.update("a", True)
    s.update("a", False)
    arm = s.arms["a"]
    assert (arm.runs, arm.passes, arm.alpha, arm.beta) == (2, 1, 2.0, 2.0)
    assert arm.history == [True, False]
    assert arm.mean == 0.5
    assert s.total_runs == 2


def test_borderline_scenario_gets_more_runs_than_solid():
    rates = {"solid": 0.995, "flaky": 0.6, "borderline": 0.88}
    runs = {n: 0 for n in rates}
    for seed in range(5):
        s = ThompsonScheduler(rates, threshold=0.9, seed=seed)
        s.run(_coin(rates, seed=seed), budget=150)
        for n, a in s.arms.items():
            runs[n] += a.runs
        assert s.status("flaky") == "fail"
    assert runs["borderline"] > runs["solid"] > runs["flaky"]


def test_min_runs_floor():
    s = ThompsonScheduler(["a"], threshold=0.9, min_runs=3, seed=0)
    s.update("a", False)
    assert s.status("a") == "fail" and s.active() == ["a"]  # not retired yet
    s.update("a", False)
    s.update("a", False)
    assert s.active() == []
    with pytest.raises(ValueError):
        ThompsonScheduler(["a"], min_runs=-1)


def test_decided_scenario_is_retired_so_others_get_budget():
    rates = {"good": 1.0, "bad": 0.0}
    s = ThompsonScheduler(rates, threshold=0.9, seed=0)
    rep = s.run(_coin(rates), budget=10_000)
    assert s.total_runs < 60
    assert s.arms["bad"].runs == 3          # min_runs, then retired
    verdict = {r["scenario"]: r["verdict"] for r in rep}
    assert verdict == {"good": "pass", "bad": "fail"}
    assert [r["scenario"] for r in rep] == ["bad", "good"]  # worst first
    assert s.pick() is None and s.done()


def test_width_criterion_retires_undecidable_arm():
    rates = {"coin": 0.9}  # sits on the threshold: never decided
    s = ThompsonScheduler(rates, threshold=0.9, width=0.2, seed=0)
    s.run(_coin(rates), budget=5_000)
    assert s.total_runs < 5_000
    assert s.status("coin") == "undecided"
    assert s.active() == []


def test_seed_makes_picks_reproducible():
    picks = []
    for _ in range(2):
        s = ThompsonScheduler(["a", "b", "c"], threshold=0.5, seed=42)
        seq = []
        for i in range(30):
            n = s.pick()
            seq.append(n)
            s.update(n, i % 3 != 0)
        picks.append(seq)
    assert picks[0] == picks[1]


def test_rows_are_plain_dicts_worst_first():
    s = ThompsonScheduler(["a", "b"], threshold=0.5, min_runs=0,
                          prior={"a": (1, 1), "b": (9, 1)}, seed=0)
    rows = s.rows(k=2)
    assert [r["scenario"] for r in rows] == ["a", "b"]
    assert set(rows[1]) == {"scenario", "runs", "passes", "mean", "lo", "hi", "pass^2", "verdict"}
    assert rows[1]["verdict"] == "pass" and rows[1]["mean"] == pytest.approx(0.9)


def test_per_scenario_prior_and_report_columns():
    pytest.importorskip("pandas")
    s = ThompsonScheduler(["a", "b"], threshold=0.5, min_runs=0,
                          prior={"a": (1, 1), "b": (9, 1)}, seed=0)
    rep = s.report(k=2)
    assert set(rep.columns) == {"scenario", "runs", "passes", "mean", "lo", "hi",
                                "pass^2", "verdict"}
    row = rep.set_index("scenario").loc["b"]
    assert row["mean"] == pytest.approx(0.9)
    assert row["pass^2"] == pytest.approx(pass_power(9, 1, 2))
    assert row["verdict"] == "pass"
    assert s.active() == ["a"]


def test_max_runs_frees_budget_from_threshold_sitter():
    rates = {"sitter": 0.87, "perfect": 1.0}
    s = ThompsonScheduler(rates, threshold=0.9, max_runs=50, seed=1)
    s.run(_coin(rates, seed=1), budget=120)
    assert s.arms["sitter"].runs <= 50
    assert s.status("perfect") == "pass"
    with pytest.raises(ValueError):
        ThompsonScheduler(["a"], min_runs=3, max_runs=2)
