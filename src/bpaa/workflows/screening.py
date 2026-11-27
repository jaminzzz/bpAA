"""All-head threshold calibration and frozen evaluation."""
from pathlib import Path
import numpy as np
import pandas as pd
from bpaa.analysis.calibration import counts_over_thresholds, default_thresholds, f1_from_counts
from bpaa.analysis.contact import attention_scores, pixels, scoreable, screening_counts
from bpaa.analysis.scores import sigmoid
from bpaa.io import save_table, save_json


def threshold_counts(attention, record, grid, chunk_size=32):
    i, j, truth = pixels(record)
    values = sigmoid(attention_scores(attention, record)).reshape(-1, len(record['contact']), len(record['contact']))
    result = []
    for start in range(0, len(values), chunk_size):
        result.append(np.stack(counts_over_thresholds(values[start:start + chunk_size, i, j], truth, grid)))
    return np.concatenate(result, axis=1)


def export_calibration(counts, shape, grid, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    f1, _, _ = f1_from_counts(*counts)
    best = f1.argmax(-1)
    maximum = f1[np.arange(len(best)), best]
    table = pd.DataFrame(dict(layer=np.repeat(np.arange(1, shape[0] + 1), shape[1]), head=np.tile(np.arange(1, shape[1] + 1), shape[0]), max_f1=maximum, thresh=grid[best]))
    table['head_name'] = ['L%dH%d' % (l, h) for l, h in zip(table.layer, table['head'])]
    table.to_csv(out / 'val_allheads.csv', index=False)
    np.savez_compressed(out / 'calibration.npz', thresholds=grid[best].reshape(shape), max_f1=maximum.reshape(shape), grid=grid, counts=counts)
    selected = int(maximum.argmax())
    save_json(out / 'selection.json', dict(layer=int(table.iloc[selected].layer), head=int(table.iloc[selected]['head']), threshold=float(table.iloc[selected].thresh), vl40_pooled_f1=float(maximum[selected])))
    return table


def calibrate(records, cache, out, step=.001):
    grid = default_thresholds(step)
    pooled = None
    included = []
    for record in records:
        if not scoreable(record):
            raise ValueError(f"Unscorable calibration RNA: {record['id']}")
        attention = cache.get(record)
        counts = threshold_counts(attention, record, grid)
        pooled = counts if pooled is None else pooled + counts
        included.append(record['id'])
    if pooled is None:
        raise ValueError('Calibration set is empty.')
    table = export_calibration(pooled, attention.shape[:2], grid, out)
    save_json(Path(out) / 'calibration_ids.json', included)
    return table


def evaluate(records, cache, calibration, out):
    table = pd.read_csv(calibration).sort_values(['layer', 'head'], kind='stable')
    selected = int(table.max_f1.to_numpy().argmax())
    rows, all_counts = [], []
    for record in records:
        if not scoreable(record):
            rows.append(dict(id=record['id'], exclusion='no_eligible_label_classes'))
            continue
        attention = cache.get(record)
        if attention.shape[0] * attention.shape[1] != len(table):
            raise ValueError('Calibration and native head grid disagree.')
        counts = screening_counts(attention, record, table.thresh.to_numpy())
        metrics = f1_from_counts(*counts)
        rows.append(dict(id=record['id'], head_name=table.iloc[selected].head_name, f1=float(metrics[0][selected]), precision=float(metrics[1][selected]), recall=float(metrics[2][selected]), tp=int(counts[0][selected]), fp=int(counts[1][selected]), fn=int(counts[2][selected])))
        all_counts.append(np.stack(counts))
    if not all_counts:
        raise ValueError('No scorable evaluation RNAs.')
    data = np.stack(all_counts)
    f1, precision, recall = f1_from_counts(data[:, 0], data[:, 1], data[:, 2])
    summary = table.copy()
    for key, values in [('f1', f1), ('precision', precision), ('recall', recall)]:
        summary[key + '_mean'] = values.mean(0)
    save_table(Path(out) / 'test_per_rna.csv', rows)
    save_table(Path(out) / 'test_allheads.csv', summary)
    np.savez_compressed(Path(out) / 'test_counts.npz', ids=[r['id'] for r in rows if 'exclusion' not in r], counts=data)
    return rows


def lofo(records, cache, out, step=.001):
    records = [r for r in records if scoreable(r, require_canonical=True)]
    families = sorted({r['family'] for r in records})
    if len(families) < 2:
        raise ValueError('LOFO requires at least two families.')
    grid = default_thresholds(step)
    pooled = {}
    for record in records:
        attention = cache.get(record)
        counts = threshold_counts(attention, record, grid)
        family = record['family']
        pooled[family] = pooled.get(family, 0) + counts
    total = sum(pooled.values())
    plans = {}
    for family in families:
        table = export_calibration(total - pooled[family], attention.shape[:2], grid, Path(out) / 'folds' / family)
        row = table.iloc[int(table.max_f1.to_numpy().argmax())]
        plans[family] = dict(family=family, layer=int(row.layer), head=int(row['head']), threshold=float(row.thresh), train_pooled_f1=float(row.max_f1))
    rows = []
    for record in records:
        plan = plans[record['family']]
        array = cache.get(record)[plan['layer'] - 1, plan['head'] - 1]
        counts = screening_counts(array[None, None], record, [plan['threshold']])
        metrics = f1_from_counts(*counts)
        rows.append(dict(id=record['id'], **plan, f1=float(metrics[0][0]), precision=float(metrics[1][0]), recall=float(metrics[2][0])))
    save_table(Path(out) / 'lofo_folds.csv', plans.values())
    save_table(Path(out) / 'lofo_per_rna.csv', rows)
    return rows
