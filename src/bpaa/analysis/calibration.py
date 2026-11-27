"""calibration calculations."""
from __future__ import annotations
import numpy as np
from itertools import combinations
from scipy.stats import rankdata
EPS = 1e-06

def upper_pixels(n: int, min_distance: int) -> tuple[np.ndarray, np.ndarray]:
    """Get upper-triangle indices for |i - j| >= min_distance."""
    return np.triu_indices(n, k=max(int(min_distance), 1))

def counts_over_thresholds(scores: np.ndarray, gt: np.ndarray, thresholds: Sequence[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute pixel tp, fp, fn counts across thresholds."""
    thresholds_arr = np.asarray(thresholds, dtype=np.float64)
    n_heads = scores.shape[0]
    n_true = int(gt.sum())
    order = np.argsort(-scores, axis=-1, kind='stable')
    s_desc = np.take_along_axis(scores, order, axis=-1)
    cum_tp = np.cumsum(gt[order], axis=-1)
    tp = np.zeros((n_heads, len(thresholds_arr)), dtype=np.int64)
    k_all = np.zeros_like(tp)
    for h in range(n_heads):
        k = np.searchsorted(-s_desc[h], -thresholds_arr, side='right')
        k_all[h] = k
        tp[h] = np.where(k > 0, cum_tp[h, np.clip(k - 1, 0, None)], 0)
    fp = k_all - tp
    fn = n_true - tp
    return (tp, fp, fn)

def counts_at_thresholds(scores: np.ndarray, gt: np.ndarray, thresh_per_head: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute pixel tp, fp, fn per head at fixed thresholds."""
    pred = scores >= np.asarray(thresh_per_head, dtype=np.float64)[:, None]
    tp = (pred & gt[None]).sum(axis=-1)
    fp = pred.sum(axis=-1) - tp
    fn = int(gt.sum()) - tp
    return (tp, fp, fn)

def f1_from_counts(tp, fp, fn) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute F1, precision, recall from count arrays."""
    tp_arr = np.asarray(tp, dtype=np.float64)
    prec = tp_arr / (tp_arr + fp + EPS)
    rec = tp_arr / (tp_arr + fn + EPS)
    f1 = 2 * prec * rec / (prec + rec + EPS)
    return (f1, prec, rec)

def default_thresholds(step: float=0.001) -> np.ndarray:
    n = int(round(1.0 / step)) + 1
    return np.round(np.linspace(0.0, 1.0, n), 10)
