"""Attention morphology extraction, fitting, and frozen projection."""
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from bpaa.analysis.geometry import describe, NAMES, DIAGNOSTICS
from bpaa.io import save_table, save_json


def extract(records, cache, output, causal=False):
    values, diagnostics, quality = [], [], []
    for record in records:
        attention = cache.get(record)
        n = len(record['sequence'])
        if n < 8:
            raise ValueError('Multiscale morphology needs sequence length >=8.')
        support = np.tril(np.ones((n, n), bool)) if causal else np.ones((n, n), bool)
        if causal and np.max(attention[..., ~support], initial=0) > 1e-7:
            raise ValueError('Causal attention has mass outside its support.')
        v, d = zip(*(describe(layer, support) for layer in attention))
        v, d = np.stack(v), np.stack(d)
        values.append(v)
        diagnostics.append(d)
        quality.append((d[..., 0] >= .95) & np.isfinite(v).all(-1))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, values=values, diagnostics=diagnostics, quality=quality, ids=[r['id'] for r in records], lengths=[len(r['sequence']) for r in records], names=NAMES, diagnostic_names=DIAGNOSTICS, causal=causal)


def aggregate(path):
    with np.load(path, allow_pickle=False) as saved:
        if list(saved['names']) != NAMES:
            raise ValueError('Descriptor schema mismatch.')
        shape = saved['values'].shape[1:3]
        quality = saved['quality'].reshape(len(saved['ids']), -1)
        values = saved['values'].reshape(len(saved['ids']), -1, len(NAMES))
        mean = np.nanmean(np.where(quality[..., None], values, np.nan), axis=0)
        return mean, quality.mean(0), shape


def project(features, reference, out):
    raw, availability, shape = aggregate(features)
    with np.load(reference, allow_pickle=False) as fit:
        x = (raw - fit['mu']) / fit['scale'] / fit['div']
        centres = fit['centres']
        cluster_ids = fit['cluster_ids'] if 'cluster_ids' in fit.files else np.arange(1, len(centres) + 1)
        cluster_names = fit['cluster_names'] if 'cluster_names' in fit.files else np.full(len(centres), '')
    distances = ((x[:, None] - centres) ** 2).sum(-1)
    order = np.argsort(distances, axis=1, kind='stable')
    eligible = (availability >= .8) & np.isfinite(x).all(-1)
    rows = []
    for index in range(len(x)):
        rows.append(dict(layer=index // shape[1] + 1, head=index % shape[1] + 1, availability=float(availability[index]), eligible=bool(eligible[index]), cluster=int(cluster_ids[order[index, 0]]) if eligible[index] else None, cluster_name=str(cluster_names[order[index, 0]]) if eligible[index] else '', distance=float(np.sqrt(distances[index, order[index, 0]])) if eligible[index] else None, centroid_margin=float(np.sqrt(distances[index, order[index, 1]]) - np.sqrt(distances[index, order[index, 0]])) if eligible[index] else None, **dict(zip(NAMES, raw[index]))))
    save_table(out, rows)
    return rows


def fit(feature_paths, output, k=10, seed=20261027):
    arrays, weights = [], []
    for path in feature_paths:
        raw, availability, _ = aggregate(path)
        raw = raw[(availability >= .8) & np.isfinite(raw).all(-1)]
        if len(raw) == 0:
            raise ValueError(f'No eligible heads in {path}')
        arrays.append(raw)
        weights.append(np.full(len(raw), 1 / len(raw)))
    raw, weights = np.concatenate(arrays), np.concatenate(weights)
    scaler = StandardScaler().fit(raw, sample_weight=weights)
    div = np.sqrt([9] * 9 + [3] * 3)
    x = (raw - scaler.mean_) / scaler.scale_ / div
    model = KMeans(n_clusters=k, random_state=seed, n_init=50).fit(x, sample_weight=weights)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, centres=model.cluster_centers_, mu=scaler.mean_, scale=scaler.scale_, div=div)


def compare(first, second, out):
    import pandas as pd
    a, b = pd.read_csv(first), pd.read_csv(second)
    merged = a.merge(b, on=['layer', 'head'], suffixes=('_first', '_second'))
    valid = merged.eligible_first & merged.eligible_second
    merged['retained'] = merged.cluster_first.eq(merged.cluster_second) & valid
    save_table(Path(out) / 'transfer.csv', merged)
    save_json(Path(out) / 'summary.json', dict(n_native_heads=len(merged), n_comparable_heads=int(valid.sum()), retention=float(merged.loc[valid, 'retained'].mean()), adjusted_rand_index=float(adjusted_rand_score(merged.loc[valid, 'cluster_first'], merged.loc[valid, 'cluster_second'])) if valid.any() else None))
