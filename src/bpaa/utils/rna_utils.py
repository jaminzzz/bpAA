import numpy as np
from .constants import BASES
_BRACKET_PAIRS = {')': '(', ']': '[', '}': '{', '>': '<'}
_OPEN_BRACKETS = set(_BRACKET_PAIRS.values())

def parse_dot_bracket(ss_simple):
    """Parse dot-bracket notation into a pair map array."""
    stacks = {opener: [] for opener in _OPEN_BRACKETS}
    pair_map = np.full(len(ss_simple), -1, dtype=np.int64)
    for idx, ch in enumerate(ss_simple):
        if ch in _OPEN_BRACKETS:
            stacks[ch].append(idx)
        elif ch in _BRACKET_PAIRS:
            stack = stacks[_BRACKET_PAIRS[ch]]
            if stack:
                left = stack.pop()
                pair_map[left] = idx
                pair_map[idx] = left
    return pair_map

def average_product_correction(contact, epsilon=1e-12):
    """Apply Average Product Correction (APC) to a square contact score matrix."""
    contact = np.asarray(contact)
    if contact.ndim != 2 or contact.shape[0] != contact.shape[1]:
        raise ValueError(f'contact map must be square, got {contact.shape}')
    if not np.isfinite(contact).all():
        raise ValueError('contact map contains NaN or infinity')
    if epsilon <= 0:
        raise ValueError('epsilon must be positive')
    row_sum = contact.sum(axis=1, keepdims=True)
    col_sum = contact.sum(axis=0, keepdims=True)
    total = contact.sum()
    return contact - row_sum * col_sum / (total + epsilon)
