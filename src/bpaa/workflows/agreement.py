"""Structure-free bpAA with a validation-frozen predictor."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from bpaa.analysis.agreement import pairwise_correlation
from bpaa.analysis.contact import attention_scores, calibrated_pixel_metrics, scoreable
from bpaa.analysis.scores import apc
from bpaa.identity import freeze
from bpaa.io import save_json, save_table, sequence_key


def select_heads(calibration, cutoff=.1, maximum=3):
    table = pd.read_csv(calibration).sort_values(['max_f1', 'layer', 'head'], ascending=[False, True, True], kind='stable')
    qualified = table[table.max_f1 >= cutoff]
    chosen = qualified.iloc[:maximum]
    return dict(n_qualified=len(qualified), applicable=len(chosen) >= 2, heads=[dict(layer=int(r.layer), head=int(r.head), threshold=float(r.thresh), vl40_pooled_f1=float(r.max_f1)) for r in chosen.itertuples()])


def bpaa(attention, minimum_distance=4):
    attention = np.asarray(attention)
    if attention.ndim != 3 or len(attention) < 2 or not np.isfinite(attention).all() or np.any(attention < 0):
        raise ValueError('bpAA requires at least two finite nonnegative RNA attention maps.')
    i, j = np.triu_indices(attention.shape[-1], k=minimum_distance)
    if not len(i):
        raise ValueError('No eligible long-range pairs.')
    return pairwise_correlation(attention_scores(attention)[:, i, j])[0]


def evaluate(records, cache, selection, out, decoder='pixel'):
    if decoder not in {'pixel', 'greedy'}:
        raise ValueError(f'Unknown decoder: {decoder}')
    records = list(records)
    out = Path(out)
    if (out / 'per_rna.csv').exists() and not (out / 'protocol.json').exists():
        raise ValueError('Existing unversioned agreement results: choose a new output directory.')
    references = [dict(id=r['id'], sequence_sha256=sequence_key(r['sequence']),
        observed_indices=np.asarray(r['observed_indices']).tolist(),
        contact_sha256=hashlib.sha256(np.asarray(r['contact'], dtype=np.uint8).tobytes()).hexdigest())
        for r in records]
    freeze(out / 'protocol.json', dict(decoder=decoder,
        metric='pixel_f1' if decoder == 'pixel' else 'greedy_f1',
        threshold_source='frozen VL40 per-head calibration' if decoder == 'pixel' else 'legacy fixed 0.5',
        selection=selection, references=references,
        numerical_state_sha256=getattr(cache, 'index', {}).get('numerical_state_sha256')))
    save_json(out / 'selection.json', selection)
    if not selection['applicable']:
        save_json(out / 'status.json', dict(applicable=False, reason='Fewer than two VL40-qualified heads.'))
        return []
    selected = selection['heads']
    rows = []
    for record in records:
        attention = cache.get(record)
        chosen = np.stack([attention[h['layer'] - 1, h['head'] - 1] for h in selected])
        score = bpaa(chosen)
        sequence = record['sequence']
        row = dict(id=record['id'], pdb=record['id'].split('_')[0].upper() if 'family' not in record else '', family=record.get('family', ''), length=len(sequence), gc=(sequence.count('G') + sequence.count('C')) / len(sequence), sequence_sha256=sequence_key(sequence), bpAA=score, n_heads=len(chosen))
        if scoreable(record, require_canonical=record.get('family') is not None):
            if decoder == 'pixel':
                row.update(calibrated_pixel_metrics(chosen[0], record, selected[0]['threshold']))
            else:
                from bpaa.analysis.fixed_decoder import fixed_greedy
                metrics = fixed_greedy(chosen[0], record['observed_indices'], record['contact'])
                row.update({'greedy_' + name: value for name, value in metrics.items()})
        else:
            row['exclusion'] = 'no_eligible_label_classes_or_noncanonical_sequence'
        rows.append(row)
    save_table(out / 'per_rna.csv', rows)
    return rows


def statistics(table, out, metric='pixel_f1', replicates=2000, seed=20261001, bootstrap_unit='auto'):
    frame = pd.read_csv(table)
    if metric not in frame:
        raise ValueError(f'Missing outcome column {metric!r}; use pixel evaluation or request the legacy metric explicitly.')
    valid = np.isfinite(frame.bpAA) & np.isfinite(frame[metric])
    frame = frame.loc[valid].copy()
    if len(frame) < 3:
        raise ValueError('Need at least three scorable RNAs with defined bpAA.')
    x, y = frame.bpAA.to_numpy(), frame[metric].to_numpy()
    rho = float(spearmanr(x, y).statistic)
    covariates = np.c_[np.ones(len(frame)), rankdata(frame.length), rankdata(frame.gc), pd.get_dummies(frame.get('family', pd.Series('', index=frame.index)).fillna(''), drop_first=True).to_numpy(dtype=float)]
    rx, ry = rankdata(x), rankdata(y)
    rx -= covariates @ np.linalg.lstsq(covariates, rx, rcond=None)[0]
    ry -= covariates @ np.linalg.lstsq(covariates, ry, rcond=None)[0]
    partial = float(np.corrcoef(rx, ry)[0, 1])
    if bootstrap_unit == 'auto':
        bootstrap_unit = 'pdb' if 'pdb' in frame and frame.pdb.notna().all() and frame.pdb.astype(str).str.len().gt(0).all() else 'sequence'
    column = 'pdb' if bootstrap_unit == 'pdb' else 'sequence_sha256'
    if column not in frame or frame[column].isna().any():
        raise ValueError(f'Missing bootstrap grouping field: {column}')
    groups = [np.flatnonzero(frame[column].to_numpy() == group) for group in sorted(frame[column].unique())]
    rng = np.random.default_rng(seed)
    bootstrap = []
    for _ in range(replicates):
        indices = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        bootstrap.append(float(spearmanr(x[indices], y[indices]).statistic))
    save_json(Path(out) / 'statistics.json', dict(metric=metric, n=len(frame), n_bootstrap_groups=len(groups), bootstrap_unit=bootstrap_unit, spearman_rho=rho, rho_ci95=np.nanquantile(bootstrap, [.025, .975]).tolist(), partial_spearman_family_length_gc=partial, mean_f1=float(y.mean()), bootstrap_replicates=replicates, seed=seed, n_excluded=int((~valid).sum())))
    # Average errors within confidence ties before accumulating risk.
    ordered = frame.sort_values('bpAA', ascending=False, kind='stable').copy()
    ordered['error'] = 1 - ordered[metric]
    errors = ordered.groupby('bpAA').error.transform('mean').to_numpy()
    save_table(Path(out) / 'risk_coverage.csv', dict(coverage=np.arange(1, len(errors) + 1) / len(errors), risk=np.cumsum(errors) / np.arange(1, len(errors) + 1)))
