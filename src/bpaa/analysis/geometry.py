"""Multiscale attention descriptors."""
import numpy as np
SCALES = (2, 4, 8)
DIRS = {'parallel': 1, 'anti': -1, 'vertical': 0}
NAMES = [f'{d}_{k}' for d in DIRS for k in SCALES] + ['positive_excess_mass', 'entropy_deficit', 'column_js_support']
DIAGNOSTICS = ['valid_query_fraction', 'mean_rna_mass', 'choice_query_fraction'] + [f'{d}_{k}_{stat}' for d in DIRS for k in SCALES for stat in ('nonzero_fraction', 'q90')]

def describe(raw, support):
    """Compute twelve descriptors for each native attention head."""
    raw = np.asarray(raw, dtype=np.float64)
    h, n, _ = raw.shape
    sizes = support.sum(1)
    mass = raw.sum(-1)
    valid = (mass > 1e-08) & (sizes[None, :] > 0)
    nv = valid.sum(1)
    p = np.divide(raw, mass[..., None], out=np.zeros_like(raw), where=valid[..., None])
    u = np.divide(support, sizes[:, None], out=np.zeros((n, n)), where=sizes[:, None] > 0)
    r = np.maximum(p - u, 0)
    r *= support
    data, diag = ({}, {})
    diag['valid_query_fraction'] = valid.mean(1)
    diag['mean_rna_mass'] = mass.mean(1)
    diag['choice_query_fraction'] = (valid & (sizes > 1)).mean(1)
    for direction, step in DIRS.items():
        prev, windows, prev_k = (r, valid, 1)
        for k in SCALES:
            if step == 1:
                current = np.minimum(prev[:, :-prev_k, :-prev_k], prev[:, prev_k:, prev_k:])
            elif step == -1:
                current = np.minimum(prev[:, :-prev_k, prev_k:], prev[:, prev_k:, :-prev_k])
            else:
                current = np.minimum(prev[:, :-prev_k, :], prev[:, prev_k:, :])
            windows = windows[:, :-prev_k] & windows[:, prev_k:]
            response = current.sum(2)
            nw = windows.sum(1)
            data[f'{direction}_{k}'] = np.divide(np.where(windows, response, 0).sum(1), nw, out=np.full(h, np.nan), where=nw > 0)
            diag[f'{direction}_{k}_nonzero_fraction'] = np.divide(((response > 1e-10) & windows).sum(1), nw, out=np.full(h, np.nan), where=nw > 0)
            diag[f'{direction}_{k}_q90'] = np.nanquantile(np.where(windows, response, np.nan), 0.9, axis=1)
            prev, prev_k = (current, k)
    data['positive_excess_mass'] = np.divide(r.sum((1, 2)), nv, out=np.full(h, np.nan), where=nv > 0)
    choices = valid & (sizes > 1)
    entropy = -(p * np.log(np.maximum(p, 1e-300))).sum(2)
    deficit = 1 - np.divide(entropy, np.log(np.maximum(sizes, 2)), out=np.zeros_like(entropy), where=sizes > 1)
    data['entropy_deficit'] = np.divide(np.where(choices, deficit, 0).sum(1), choices.sum(1), out=np.full(h, np.nan), where=choices.sum(1) > 0)
    q = np.divide(p.sum(1), nv[:, None], out=np.zeros((h, n)), where=nv[:, None] > 0)
    q0 = np.divide(np.einsum('hi,ij->hj', valid.astype(float), u), nv[:, None], out=np.zeros((h, n)), where=nv[:, None] > 0)
    mix = (q + q0) / 2

    def kl(a):
        return np.where(a > 0, a * np.log(np.maximum(a, 1e-300) / np.maximum(mix, 1e-300)), 0).sum(1)
    data['column_js_support'] = (kl(q) + kl(q0)) / (2 * np.log(2))
    values = np.stack([data[name] for name in NAMES], 1)
    values[nv == 0] = np.nan
    return (values, np.stack([diag[name] for name in DIAGNOSTICS], 1))
