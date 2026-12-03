"""Classification metrics in NumPy. Spam is the positive class (label 1)."""
import numpy as np


def confusion_matrix(y, pred):
    """[[TN, FP], [FN, TP]]"""
    y, pred = np.asarray(y), np.asarray(pred)
    tn = int(((y == 0) & (pred == 0)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum()); tp = int(((y == 1) & (pred == 1)).sum())
    return np.array([[tn, fp], [fn, tp]])


def accuracy(y, pred):
    return float((np.asarray(y) == np.asarray(pred)).mean())


def precision(y, pred):
    (_, fp), (_, tp) = confusion_matrix(y, pred)
    return float(tp / (tp + fp)) if tp + fp else 0.0


def recall(y, pred):
    (_, _), (fn, tp) = confusion_matrix(y, pred)
    return float(tp / (tp + fn)) if tp + fn else 0.0


def f1(y, pred):
    p, r = precision(y, pred), recall(y, pred)
    return 2 * p * r / (p + r) if p + r else 0.0


def roc_curve(y, score):
    """False/true positive rates for every distinct score threshold (ties handled)."""
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    order = np.argsort(-score, kind="mergesort")
    y, score = y[order], score[order]
    last = np.r_[np.where(np.diff(score) != 0)[0], len(score) - 1]     # last index of each distinct score
    tps = np.cumsum(y)[last]
    fps = (last + 1) - tps
    tpr = np.r_[0.0, tps / max(tps[-1], 1)]
    fpr = np.r_[0.0, fps / max(fps[-1], 1)]
    return fpr, tpr


def roc_auc(y, score):
    fpr, tpr = roc_curve(y, score)
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0))
