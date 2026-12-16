"""Full-sequence correction followed by observed-residue evaluation."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from .scores import apc, sigmoid
from .calibration import f1_from_counts


def attention_scores(attention, record=None):
    attention = np.asarray(attention)
    corrected = apc(attention + attention.swapaxes(-1, -2))
    if record is not None:
        observed = record['observed_indices']
        corrected = corrected[..., observed, :][..., observed]
    return corrected


def pixels(record, minimum_distance=4):
    i, j = np.triu_indices(len(record['contact']), k=minimum_distance)
    return i, j, record['contact'][i, j]


def scoreable(record, require_canonical=False):
    _, _, truth = pixels(record)
    return len(truth) > 0 and truth.any() and not truth.all() and (not require_canonical or set(record['sequence']) <= set('ACGU'))


def screening_counts(attention, record, thresholds):
    i, j, truth = pixels(record)
    values = sigmoid(attention_scores(attention, record))[..., i, j].reshape(-1, len(i))
    pred = values >= np.asarray(thresholds).reshape(-1, 1)
    tp = (pred & truth).sum(-1)
    return tp, pred.sum(-1) - tp, truth.sum() - tp


def greedy_metrics(continuous, record, probability_threshold=.5, stable=True):
    observed = record['observed_indices']
    values = np.asarray(continuous)[np.ix_(observed, observed)]
    i, j, truth = pixels(record)
    values = values[i, j]
    candidates = np.flatnonzero(sigmoid(values) > probability_threshold)
    order = candidates[np.argsort(-values[candidates], kind='stable' if stable else 'quicksort')]
    used, chosen = set(), []
    for edge in order:
        if int(i[edge]) not in used and int(j[edge]) not in used:
            chosen.append(edge)
            used.update((int(i[edge]), int(j[edge])))
    tp = int(truth[chosen].sum())
    n_pred, n_true = len(chosen), int(truth.sum())
    return dict(greedy_f1=2 * tp / (n_pred + n_true) if n_pred + n_true else 0.,
                greedy_precision=tp / n_pred if n_pred else 0., greedy_recall=tp / n_true if n_true else 0.,
                greedy_inf=tp / np.sqrt(n_pred * n_true) if n_pred * n_true else 0.)


def legacy_intervention_metrics(raw, record, already_apc=False):
    continuous = .5 * (np.asarray(raw) + np.asarray(raw).T)
    if not already_apc:
        continuous = apc(continuous)
    observed = record['observed_indices']
    i, j, truth = pixels(record)
    values = continuous[np.ix_(observed, observed)][i, j]
    if not np.isfinite(values).all() or not scoreable(record):
        raise ValueError('A contact map must have finite scores and both label classes.')
    pred = sigmoid(values) > .5
    tp = int((pred & truth).sum())
    result = dict(ap=float(average_precision_score(truth, values)), auroc=float(roc_auc_score(truth, values)),
                  fixed_05_pixel_f1=2 * tp / (pred.sum() + truth.sum()))
    result.update(greedy_metrics(continuous, record))
    return result


def calibrated_pixel_metrics(attention, record, threshold):
    tp, fp, fn = screening_counts(attention[None, None], record, [threshold])
    f1, precision, recall = f1_from_counts(tp, fp, fn)
    return dict(pixel_f1=float(f1[0]), pixel_precision=float(precision[0]), pixel_recall=float(recall[0]), tp=int(tp[0]), fp=int(fp[0]), fn=int(fn[0]))


READOUT_METHODS = frozenset({'REDIAL', 'JAC', 'NDA', 'Attention', 'FixedAttention'})


def _readout_values(raw, record, method, additive_attention=True):
    if method not in READOUT_METHODS:
        raise ValueError(f'Unknown contact readout: {method}')
    raw = np.asarray(raw)
    if raw.ndim != 2 or raw.shape[0] != raw.shape[1] or not np.isfinite(raw).all():
        raise ValueError('A readout must be a finite square full-sequence matrix.')
    if 'sequence' in record and raw.shape != (len(record['sequence']),) * 2:
        raise ValueError('Readout and full input sequence lengths differ.')
    observed = np.asarray(record['observed_indices'])
    if (observed.ndim != 1 or not np.issubdtype(observed.dtype, np.integer)
            or not len(observed) or observed.min() < 0 or observed.max() >= len(raw)
            or np.any(np.diff(observed) <= 0)
            or np.asarray(record['contact']).shape != (len(observed),) * 2):
        raise ValueError('Invalid observed-residue coordinates or reference shape.')
    continuous = raw + raw.T
    if method not in {'Attention', 'FixedAttention'} or not additive_attention:
        continuous = .5 * continuous
    # REDIAL/JAC caches already contain their full-input APC correction.
    if method not in {'REDIAL', 'JAC'}:
        continuous = apc(continuous)
    i, j, truth = pixels(record)
    values = continuous[np.ix_(observed, observed)][i, j]
    if not np.isfinite(values).all() or not scoreable(record):
        raise ValueError('A readout requires finite scores and both label classes.')
    return values, truth.astype(bool)


def readout_probabilities(raw, record, method):
    """Publication pixel scores: full-input correction, then observed pixels."""
    values, _ = _readout_values(raw, record, method)
    return sigmoid(values)


def intervention_metrics(raw, record, *, method, threshold):
    """Score a readout at its frozen VL40 threshold without greedy matching.

    Attention uses APC(A+A.T). Mutation maps use arithmetic symmetrization;
    REDIAL/JAC are not APC-corrected twice. Continuous AP/AUROC retain the
    historical arithmetic-symmetrization path independently of pixel scoring.
    """
    threshold = float(threshold)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('A frozen probability threshold must lie in [0, 1].')
    values, truth = _readout_values(raw, record, method)
    predicted = sigmoid(values) >= threshold
    tp = int(np.count_nonzero(predicted & truth))
    fp = int(predicted.sum()) - tp
    fn = int(truth.sum()) - tp
    f1, precision, recall = f1_from_counts(tp, fp, fn)
    continuous, _ = _readout_values(raw, record, method, additive_attention=False)
    return dict(ap=float(average_precision_score(truth, continuous)),
                auroc=float(roc_auc_score(truth, continuous)),
                pixel_f1=float(f1), pixel_precision=float(precision),
                pixel_recall=float(recall), tp=tp, fp=fp, fn=fn,
                threshold=threshold)
