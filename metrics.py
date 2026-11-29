"""Class-agnostic classification quality as plain functions (and a scorer). numpy only; `harmonic_scorer`
loads scikit-learn when first used."""
import numpy as np


def confusion(y_true, y_pred, labels=None):
    '''Square confusion matrix, rows = true class, columns = predicted, as `sklearn.metrics.confusion_matrix`:
    classes = sorted union of both, or `labels` in the given order (samples with other labels are not counted).'''
    yt, yp = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"y_true and y_pred differ in length: {yt.shape[0]} and {yp.shape[0]}")
    if labels is None:
        labs, inv = np.unique(np.concatenate([yt, yp]), return_inverse=True)
        q, n = len(labs), len(yt)
        inv = inv.ravel()
        return np.bincount(inv[:n] * q + inv[n:], minlength=q * q).reshape(q, q)
    labs = list(np.asarray(labels).ravel().tolist())
    if not labs:
        raise ValueError("labels is empty")
    idx = {v: i for i, v in enumerate(labs)}
    i = np.array([idx.get(v, -1) for v in yt.tolist()]); j = np.array([idx.get(v, -1) for v in yp.tolist()])
    ok = (i >= 0) & (j >= 0)
    q = len(labs)
    return np.bincount(i[ok] * q + j[ok], minlength=q * q).reshape(q, q)


def harmonic_from_confusion(conf):
    '''(harmonic mean of every per-class precision and recall, precision[], recall[]) from a square confusion matrix.

    No class is "the positive one": the mean runs over all 2q numbers, so one class that is
    never predicted (precision 0) or never recovered (recall 0) pulls the score to 0.
    '''
    conf = np.asarray(conf, dtype=float)
    q = conf.shape[0]
    conf = conf.reshape(q, q)
    hits = np.diag(conf)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(conf.sum(axis=0) > 0, hits / conf.sum(axis=0), 0.0)
        recall = np.where(conf.sum(axis=1) > 0, hits / conf.sum(axis=1), 0.0)
    rates = np.r_[precision, recall]
    if (rates <= 0).any():
        hm = 0.0
    else:
        hm = len(rates) / np.sum(1.0 / rates)
    return float(hm), precision, recall


def harmonic_score(y_true, y_pred, labels=None):
    '''Harmonic mean of all per-class precisions and recalls; 1.0 = perfect, 0.0 if any class is lost.

    `labels` fixes the class set (as in `confusion_matrix`); without it classes absent from both
    `y_true` and `y_pred` are not counted.
    '''
    return harmonic_from_confusion(confusion(y_true, y_pred, labels=labels))[0]



def __getattr__(name):
    if name == "harmonic_scorer":  # a scikit-learn scorer: built on first use, so the module stays numpy-only
        from ._deps import need
        scorer = need("sklearn.metrics", "harmonic_scorer").make_scorer(harmonic_score)
        globals()[name] = scorer
        return scorer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
