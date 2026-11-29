"""Fixes from the review of 0.5-0.8 (stuff/Projects/bitskit/11, No 10 and 17). Each test failed before its fix."""
import os, shutil, subprocess, sys
import numpy as np
import pytest
from bitskitten.metrics import confusion, harmonic_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BAD = {  # inputs sklearn.metrics.confusion_matrix refuses
    "one-hot": (np.eye(3)[[0, 1, 2, 0]], np.eye(3)[[0, 1, 1, 0]]),
    "probabilities as predictions": ([0, 1, 1, 0], [0.2, 0.7, 0.9, 0.1]),
    "numbers against strings": ([0, 1, 1, 0], ["0", "1", "1", "0"]),
    "NaN": ([0, 1, np.nan, 0], [0, 1, 1, 0]),
    "None": (["a", "b", None], ["a", "b", "a"]),
    "empty": ([], []),
}
GOOD = {"column": (np.array([[0], [1], [1]]), [0, 1, 1]), "float labels": ([0., 1., 1.], [0, 1, 1]),
        "bool": ([True, False], [True, True])}


@pytest.mark.parametrize("case", sorted(BAD))
def test_confusion_refuses_what_sklearn_refuses(case):
    with pytest.raises(ValueError):
        harmonic_score(*BAD[case])


def test_labels_none_of_which_is_in_y_true():
    with pytest.raises(ValueError):
        confusion([0, 1], [0, 1], labels=[5, 6])


@pytest.mark.parametrize("case", sorted(GOOD))
def test_confusion_still_takes_what_sklearn_takes(case):
    skm = pytest.importorskip("sklearn.metrics")
    a, b = GOOD[case]
    assert confusion(a, b).tolist() == skm.confusion_matrix(a, b).tolist()


def test_flat_drop_in(tmp_path):
    pytest.importorskip("sklearn"); pytest.importorskip("pandas")
    for f in ("metrics.py", "bandit.py", "_deps.py"):
        shutil.copy(os.path.join(ROOT, f), tmp_path / f)
    code = ("import metrics, bandit; metrics.harmonic_scorer; s = bandit.ThompsonScheduler(['a']); s.update('a', True); "
            "print(len(s.report()))")
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": ""})
    assert r.returncode == 0 and r.stdout.strip() == "1", r.stderr
