"""Class-agnostic classification quality as plain functions (and a scorer)."""
import numpy as np
from sklearn.metrics import confusion_matrix, make_scorer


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
    return harmonic_from_confusion(confusion_matrix(y_true, y_pred, labels=labels))[0]


harmonic_scorer = make_scorer(harmonic_score)
