"""Fixed-threshold greedy pairing."""
import numpy as np
from .scores import apc, sigmoid
def fixed_greedy(attention, observed, contact):
    """Independent boolean matching state; same float32 probabilities and tie order."""
    symmetric = (attention + attention.T) * 0.5
    corrected = symmetric - symmetric.sum(-1, keepdims=True) * symmetric.sum(-2, keepdims=True) / (symmetric.sum((-1, -2), keepdims=True) + 1e-12)
    probability = 1 / (1 + np.exp(-np.clip(corrected, -50, 50)))
    observed_probability = probability[np.ix_(observed, observed)]
    i, j = np.triu_indices(len(observed), 4)
    values = observed_probability[i, j]
    candidates = np.flatnonzero(values > 0.5)
    order = candidates[np.argsort(-values[candidates])]
    used = np.zeros(len(observed), dtype=bool)
    true_positive, predicted = (0, 0)
    for index in order:
        left, right = (i[index], j[index])
        if not used[left] and (not used[right]):
            used[left] = used[right] = True
            predicted += 1
            true_positive += int(contact[left, right] > 0)
    n_true = int(np.count_nonzero(contact[i, j]))
    if not predicted:
        return dict(f1=0.0, precision=0.0, recall=0.0)
    return dict(f1=(4 * true_positive + 1e-12) / (2 * predicted + 2 * n_true + 1e-12), precision=(2 * true_positive + 1e-12) / (2 * predicted + 1e-12), recall=(2 * true_positive + 1e-12) / (2 * n_true + 1e-12))
