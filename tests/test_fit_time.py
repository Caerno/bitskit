'''Statistics are learned at fit and applied at transform; sklearn conventions hold.'''

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.utils.estimator_checks import check_estimator
from sklearn.utils.validation import check_is_fitted

from bitskitten import Digitalize, FeatureTrans, NanFixer, harmonic_score, harmonic_scorer, text_imperfection
from bitskitten import output as O
from bitskitten.metrics import harmonic_from_confusion
from bitskitten.text import CHECKS


@pytest.fixture
def train():
    # a: 1 NaN of 5 = 20 % < lim -> plain mean (2.0); c: "x" = 60 % -> mode
    return pd.DataFrame({"a": [1.0, 2.0, 3.0, 2.0, np.nan], "c": ["x", "x", "x", "y", None], "k": [1, 2, 3, 1, 2]})


# ---------------- NanFixer

def test_nanfixer_uses_fit_statistics(train):
    nf = NanFixer().fit(train)
    out = nf.transform(pd.DataFrame({"a": [100.0, np.nan], "c": [None, "z"], "k": [1, 1]}))
    assert out["a"].tolist() == [100.0, 2.0]          # mean of the fit data, not of this batch
    assert out["c"].tolist() == ["x", "z"]             # mode of the fit data


def test_nanfixer_single_row_with_nan_is_filled(train):
    out = NanFixer().fit(train).transform(pd.DataFrame({"a": [np.nan], "c": ["x"], "k": [1]}))
    assert out["a"].tolist() == [2.0]


def test_nanfixer_refit_resets_plan(train):
    nf = NanFixer().fit(train)
    nf.fit(train[["a"]])
    assert list(nf.plan_) == ["a"]


def test_nanfixer_fuzzy_is_reproducible():
    X = pd.DataFrame({"a": [1.0, 2, 3, 4, 5] + [np.nan] * 5})
    a = NanFixer(random_state=0).fit_transform(X)
    b = NanFixer(random_state=0).fit_transform(X)
    c = NanFixer(random_state=1).fit_transform(X)
    assert a.equals(b) and not a.equals(c)
    assert a["a"].between(1, 5).all()


def test_nanfixer_fuzzy_draws_from_fit_distribution():
    fit = pd.DataFrame({"a": [10.0, 11, 12, 9, 10] + [np.nan] * 5})
    new = pd.DataFrame({"a": [1000.0] + [np.nan] * 9})
    out = NanFixer(random_state=0).fit(fit).transform(new)
    assert out["a"].iloc[1:].between(9, 12).all()


# ---------------- Digitalize

def test_digitalize_columns_do_not_depend_on_batch(train):
    dg = Digitalize().fit(train)
    full = dg.transform(train)
    part = dg.transform(train.iloc[:1])
    assert list(full.columns) == list(part.columns) == list(dg.get_feature_names_out())
    unseen = dg.transform(pd.DataFrame({"a": [7.0], "c": ["zzz"], "k": [9]}))
    assert list(unseen.columns) == list(full.columns)
    assert unseen.filter(like="c_").sum(axis=1).tolist() == [0]   # unseen category -> all zeros


def test_digitalize_bins_from_fit():
    fit = pd.DataFrame({"x": np.arange(100.0)})
    dg = Digitalize(mode="cut", ncut=5).fit(fit)
    assert dg.transform(pd.DataFrame({"x": [0.0, 1.0, 2.0]}))["x_cut5"].tolist() == [0, 0, 0]
    assert dg.transform(pd.DataFrame({"x": [99.0, 1e9]}))["x_cut5"].tolist() == [4, 4]   # clipped


def test_digitalize_qcut_from_fit():
    fit = pd.DataFrame({"x": np.r_[np.zeros(50), np.arange(50.0)]})
    dg = Digitalize(mode="qcut", ncut=4).fit(fit)
    out = dg.fit_transform(fit)
    assert out["x_qcut4"].nunique() <= 4


def test_digitalize_ranks_from_fit():
    fit = pd.DataFrame({"c": list("aaaabbbcdefghijkl")})
    dg = Digitalize(alim=3, ncut=3).fit(fit)
    out = dg.transform(pd.DataFrame({"c": ["z", "z", "z", "a", "b", "c", "d"]}))
    assert out["c_top3"].tolist() == [3, 3, 3, 1, 2, 3, 3]


def test_pipeline_predicts_on_batch_missing_a_category():
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame({"fare": rng.exponential(30, n), "pclass": rng.choice([1, 2, 3], n)})
    y = (X["fare"] > 30).astype(int)
    pipe = Pipeline([("nan", NanFixer()), ("dig", Digitalize()),
                     ("clf", RandomForestClassifier(n_estimators=10, random_state=0))]).fit(X, y)
    pred = pipe.predict(pd.DataFrame({"fare": [10.0, 50.0], "pclass": [1, 2]}))
    assert pred.tolist() == [0, 1]
    assert cross_val_score(pipe, X, y, cv=3).min() > 0.9


# ---------------- sklearn conventions

@pytest.mark.parametrize("est", [NanFixer(), Digitalize()])
def test_check_is_fitted_convention(est, train):
    with pytest.raises(NotFittedError):
        check_is_fitted(est)
    est.fit(train)
    check_is_fitted(est)


def test_set_output_pandas(train):
    dg = Digitalize().set_output(transform="pandas").fit(train)
    out = dg.transform(train)
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == list(dg.get_feature_names_out())


def test_feature_name_mismatch_raises(train):
    nf = NanFixer().fit(train)
    with pytest.raises(ValueError, match="feature names"):
        nf.transform(train.rename(columns={"a": "b"}))


def test_numpy_input(train):
    arr = train[["a", "k"]].to_numpy()
    out = NanFixer().fit(arr).transform(arr)
    assert isinstance(out, np.ndarray)                 # array in, array out; frame in, frame out
    assert out.shape == arr.shape and not np.isnan(out.astype(float)).any()
    assert isinstance(Digitalize().fit_transform(arr), np.ndarray)
    assert isinstance(Digitalize().set_output(transform="pandas").fit_transform(arr), pd.DataFrame)


@pytest.mark.parametrize("est", [NanFixer(), Digitalize()])
def test_check_estimator(est):
    check_estimator(est)


# ---------------- FeatureTrans

def test_log1p_domain_and_signed_fallback():
    ok = FeatureTrans.math(pd.Series([-0.5, 1.0], name="v"), "log1p")
    assert np.allclose(ok, np.log1p([-0.5, 1.0]))                 # inside the domain: exact
    neg = FeatureTrans.math(pd.Series([-3.0, 0.0, 3.0], name="v"), "log1p")
    assert neg.iloc[0] == -neg.iloc[2] and neg.iloc[1] == 0       # outside: odd extension
    assert np.isfinite(FeatureTrans.math(pd.Series([-3.0, 0.0, 3.0], name="v"), "ln")).all()


# ---------------- metrics

def test_harmonic_score():
    assert harmonic_score([0, 1, 1], [0, 1, 1]) == 1.0
    assert harmonic_score([0, 1, 1], [0, 0, 0]) == 0.0           # class 1 never predicted
    hm, p, r = harmonic_from_confusion([[5, 0], [0, 5]])
    assert hm == 1.0 and p.tolist() == [1, 1] and r.tolist() == [1, 1]
    y = [0, 0, 1, 1, 2, 2]
    conf_based = O.plot_conf_map(np.array([[2, 0, 0], [1, 1, 0], [0, 0, 2]]), blind=True)[0]
    assert np.isclose(conf_based, harmonic_score(y, [0, 0, 0, 1, 2, 2]))
    assert 0 < harmonic_score(y, [0, 0, 0, 1, 2, 2]) < 1


@pytest.mark.parametrize("y, p, labels", [
    ([0, 1, 2, 2, 1], [0, 2, 2, 1, 1], None),
    (["b", "a", "c", "a"], ["a", "a", "c", "b"], None),
    ([0, 1, 1, 3], [0, 1, 2, 3], [3, 1, 0]),          # given order, label 2 not counted
    ([0, 1, 1], [0, 1, 1], [0, 1, 5]),                # a label nobody has
])
def test_confusion_matches_sklearn(y, p, labels):
    from sklearn.metrics import confusion_matrix
    from bitskitten.metrics import confusion
    assert (confusion(y, p, labels) == confusion_matrix(y, p, labels=labels)).all()


def test_harmonic_scorer_in_cv():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(120, 3)))
    y = (X[0] > 0).astype(int)
    scores = cross_val_score(RandomForestClassifier(n_estimators=10, random_state=0), X, y,
                             cv=3, scoring=harmonic_scorer)
    assert scores.min() > 0.5


# ---------------- text

def test_text_imperfection():
    texts = ["", "ok", "see http://x.y/z now", "aaaaaaa", "the the the end", "кот cat", "кoт",
             "<b>bold</b>", "A" * 50, "12345 67890", "same text here", "same text here", None,
             "fine long normal sentence about cats and dogs"]
    t = text_imperfection(texts, min_chars=5)
    assert t.loc["empty", "Count"] == 2                 # "" and None
    assert t.loc["url", "Count"] == 1
    assert t.loc["duplicate", "Count"] == 2
    assert t.loc["repeated word", "Count"] == 1
    assert t.loc["mixed script", "Count"] == 1         # "кoт" (latin o); "кот cat" are separate words
    assert t.loc["html tag", "Count"] == 1
    assert t.loc["base64-like", "Count"] == 1
    assert (t["Share"].diff().dropna() <= 0).all()      # sorted by share
    assert t["Examples"].map(len).max() <= 3
    clean = ["a clean sentence about cats and dogs", "another clean sentence about birds"]
    assert text_imperfection(clean).empty
    assert len(text_imperfection(clean, no_clean=False)) == len(CHECKS)


def test_informer_regression():
    df = pd.DataFrame({"y": np.r_[np.random.default_rng(0).random(50), [np.nan] * 10]})
    info = O.informer(df, "y")
    assert info["classes"] is None and info["n_cls"] == 0 and info["target"]["count"] == 50
    O.informer_print(info)


def test_plot_some_scatters_dataframe():
    O.plot_some_scatters(pd.DataFrame(np.random.default_rng(0).random((10, 3))), np.zeros(10))
