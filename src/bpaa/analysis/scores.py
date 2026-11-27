"""scores calculations."""
import numpy as np
from itertools import combinations
from scipy.stats import rankdata

def apc(x: np.ndarray) -> np.ndarray:
    """Average Product Correction (APC) over the last two axes."""
    a1 = x.sum(axis=-1, keepdims=True)
    a2 = x.sum(axis=-2, keepdims=True)
    a12 = x.sum(axis=(-1, -2), keepdims=True)
    return x - a1 * a2 / (a12 + 1e-12)

def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))
