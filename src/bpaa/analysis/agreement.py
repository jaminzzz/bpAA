"""agreement calculations."""
import numpy as np
from itertools import combinations
from scipy.stats import rankdata

def pairwise_correlation(vectors, rank=False):
    """Mean pairwise Pearson/Spearman; constant vectors yield undefined values."""
    x = np.asarray(vectors, dtype=np.float64)
    if x.ndim != 2 or len(x) < 2:
        raise ValueError('Need at least two heads with vectorized scores')
    if rank:
        x = np.array([rankdata(row) for row in x])
    x = x - x.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(x, axis=1)
    values = [float(np.clip(x[a] @ x[b] / (norm[a] * norm[b]), -1, 1)) if norm[a] > 0 and norm[b] > 0 else np.nan for a, b in combinations(range(len(x)), 2)]
    return (float(np.mean(values)), np.array(values))

def pairwise_jaccard(binary):
    values = []
    for a, b in combinations(np.asarray(binary, dtype=bool), 2):
        union = np.count_nonzero(a | b)
        values.append(np.count_nonzero(a & b) / union if union else np.nan)
    return (float(np.mean(values)), np.asarray(values))
