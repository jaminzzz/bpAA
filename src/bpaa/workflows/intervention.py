"""Frozen structural-head interventions with intact-VL40 pixel calibration."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from bpaa.analysis.perturbation import intervene, anchored_msa, all_maps
from bpaa.analysis.contact import (
    intervention_metrics, legacy_intervention_metrics, readout_probabilities,
    scoreable, pixels,
)
from bpaa.analysis.calibration import default_thresholds, counts_over_thresholds, f1_from_counts
from bpaa.io import save_json, save_table, sequence_key
from bpaa.identity import freeze, numerical_state_sha256

SEEDS = (20261004, 20261005, 20261006)
PROTOCOL = 'intact_vl40_frozen_pixel_v1'


def make_plan(calibration, cutoff=.1):
    table = pd.read_csv(calibration).sort_values(['max_f1', 'layer', 'head'], ascending=[False, True, True], kind='stable')
    coordinates = table[['layer', 'head']].to_numpy(dtype=float)
    if not np.isfinite(coordinates).all() or np.any(coordinates < 1) or np.any(coordinates != np.floor(coordinates)):
        raise ValueError('Native layer/head coordinates must be positive integers.')
    ranked = [(int(r.layer), int(r.head)) for r in table.itertuples()]
    if table.empty or table.duplicated(['layer', 'head']).any():
        raise ValueError('Head calibration must contain unique native heads.')
    if not np.isfinite(table[['max_f1', 'thresh']]).all().all() or not table.thresh.between(0, 1).all():
        raise ValueError('Head calibration requires finite scores and thresholds in [0, 1].')
    structural = [(int(r.layer), int(r.head)) for r in table[table.max_f1 >= cutoff].itertuples()]
    n = len(structural)
    doses = list(range(n + 1)) if n <= 10 else sorted({0, 1, 2, 3, 5, 10, n, *[int(np.ceil(n * q)) for q in [.25, .5, .75]]})
    conditions = {'original': dict(heads=[], kind='original', dose=0)}
    for dose in doses[1:]:
        conditions[f'structural_{dose:03d}'] = dict(heads=structural[:dose], kind='structural', dose=dose)
    unavailable = []
    if 0 < n < 10:
        counts = Counter(layer for layer, _ in structural)
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            pools = {int(layer): list(rng.permutation(sorted(int(h) for h in part.loc[part.max_f1 < cutoff, 'head']))) for layer, part in table.groupby('layer')}
            if any(len(pools.get(layer, [])) < count for layer, count in counts.items()):
                unavailable.append(dict(seed=seed, reason='insufficient same-layer nonstructural heads'))
                continue
            used, selected = Counter(), []
            for layer, _ in structural:
                selected.append((layer, int(pools[layer][used[layer]])))
                used[layer] += 1
            conditions[f'control_{seed}_{n:03d}'] = dict(heads=selected, kind='control', dose=n, seed=seed)
    canonical = {}
    for name, condition in conditions.items():
        signature = tuple(sorted(tuple(h) for h in condition['heads']))
        condition['cache_condition'] = canonical.setdefault(signature, name)
        condition['attention_head'] = next((head for head in ranked if head not in [tuple(h) for h in condition['heads']]), None)
        condition['fixed_attention_head'] = ranked[0]
    return dict(cutoff=cutoff, structural_heads=structural, n_structural_heads=n,
                doses=doses, conditions=conditions, unavailable_controls=unavailable,
                head_thresholds={f'L{int(r.layer)}H{int(r.head)}': float(r.thresh) for r in table.itertuples()},
                head_calibration_sha256=hashlib.sha256(Path(calibration).read_bytes()).hexdigest())


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _cache_design(plan):
    # Thresholds do not affect raw maps; archived plans may lack the new fields.
    return {name: {k: condition[k] for k in ('heads', 'cache_condition', 'attention_head', 'fixed_attention_head')}
            for name, condition in plan['conditions'].items()}


def _cache_identity(root, model, key, plan):
    path = root / 'identity.json'
    stored = json.loads(path.read_text()) if path.exists() else None
    if model is None:
        if stored is None:
            raise ValueError('Cache-only requires an existing identity.json and raw map cache.')
        state = stored['numerical_state_sha256']
    else:
        state = numerical_state_sha256(model)
    descriptor = dict(model=key, numerical_state_sha256=state, plan=plan)
    if stored is not None:
        if (stored['model'] != key or stored['numerical_state_sha256'] != state
                or _digest(_cache_design(stored['plan'])) != _digest(_cache_design(plan))):
            raise ValueError('Raw map cache has a different model or head-intervention design.')
    else:
        save_json(path, descriptor)
    return state


def _maps(record, condition, root, model, key, batch_size):
    sequence = record['sequence']
    cache = root / 'maps' / condition['cache_condition'] / (sequence_key(sequence) + '.npz')
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            return {method: saved[method].copy() for method in saved.files}
    if model is None:
        raise FileNotFoundError(f'Missing cached maps for {record["id"]}: {cache}')
    native_key = 'in_house' if key.startswith('in_house/') else key
    model._resolve_head_specs(condition['heads'])
    with anchored_msa(model, native_key, sequence), intervene(model, native_key, condition['heads']):
        maps, _ = all_maps(model, native_key, sequence, batch_size)
        attention = model.get_attention(sequence)
        if condition['attention_head'] is not None:
            l, h = condition['attention_head']
            maps['Attention'] = attention[l - 1, h - 1]
        l, h = condition['fixed_attention_head']
        maps['FixedAttention'] = attention[l - 1, h - 1]
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **maps)
    temporary.replace(cache)
    return maps


def _check_records(records):
    if not records or len({r['id'] for r in records}) != len(records):
        raise ValueError('Expected nonempty records with unique identifiers.')
    for record in records:
        if not scoreable(record):
            raise ValueError(f'Unscorable RNA: {record["id"]}')


def _record_identity(record):
    return dict(id=record['id'], sequence_sha256=sequence_key(record['sequence']),
                observed_indices=np.asarray(record['observed_indices']).tolist(),
                contact_sha256=hashlib.sha256(np.asarray(record['contact'], dtype=np.uint8).tobytes()).hexdigest())


def calibrate_readouts(records, model, key, plan, out, batch_size=1, threshold_step=.001, map_cache=None):
    """Fit one pooled-pixel threshold per intact-model mutation readout on VL40."""
    records = list(records)
    _check_records(records)
    if threshold_step != .001:
        raise ValueError('The publication protocol uses the fixed 0.001 threshold grid.')
    out = Path(out)
    root = Path(map_cache) if map_cache is not None else out
    state = _cache_identity(root, model, key, plan)
    original = plan['conditions'].get('original')
    if original is None or original['heads'] or original['kind'] != 'original':
        raise ValueError('Calibration must use the intact original condition.')
    thresholds = default_thresholds(.001)
    tp_sum, predicted_sum, n_true, methods = {}, {}, 0, None
    for record in records:
        maps = _maps(record, original, root, model, key, batch_size)
        available = set(maps) & {'REDIAL', 'JAC', 'NDA'}
        if not available or (methods is not None and available != methods):
            raise ValueError('Mutation readouts must be available consistently across VL40.')
        methods = available
        _, _, truth = pixels(record)
        n_true += int(truth.sum())
        for method in sorted(methods):
            scores = readout_probabilities(maps[method], record, method)
            tp, fp, _ = counts_over_thresholds(scores[None], truth.astype(bool), thresholds)
            tp_sum.setdefault(method, np.zeros(len(thresholds), dtype=np.int64))
            predicted_sum.setdefault(method, np.zeros(len(thresholds), dtype=np.int64))
            tp_sum[method] += tp[0]
            predicted_sum[method] += (tp + fp)[0]
    selected, curves, rows = {}, dict(thresholds=thresholds), []
    for method in sorted(methods):
        tp = tp_sum[method]
        fp, fn = predicted_sum[method] - tp, n_true - tp
        f1 = f1_from_counts(tp, fp, fn)[0]
        index = int(np.argmax(f1))
        selected[method] = dict(threshold=float(thresholds[index]), pooled_VL40_pixel_f1=float(f1[index]),
                                tp=int(tp[index]), fp=int(fp[index]), fn=int(fn[index]))
        rows.append(dict(method=method, n_rnas=len(records), **selected[method]))
        curves[method] = f1
    descriptor = dict(schema_version=1, protocol=PROTOCOL, model=key,
                      numerical_state_sha256=state, head_calibration_sha256=plan.get('head_calibration_sha256'),
                      condition='original', selection='pooled pixel F1; smallest threshold at a tie',
                      threshold_grid=dict(start=0, stop=1, step=.001), n_rnas=len(records),
                      calibration_records=[_record_identity(r) for r in records], methods=selected)
    # Refuse to silently change a previously frozen calibration.
    freeze(out / 'calibration.json', descriptor)
    save_table(out / 'calibration.csv', rows)
    np.savez_compressed(out / 'calibration_curves.npz', **curves)
    return descriptor


def run(records, model, key, plan, out, batch_size=1, readout_calibration=None, map_cache=None, decoder='pixel'):
    """Evaluate every condition using intact-VL40 thresholds, never test refits."""
    records = list(records)
    _check_records(records)
    if decoder not in {'pixel', 'greedy'}:
        raise ValueError(f'Unknown decoder: {decoder}')
    if decoder == 'pixel' and (readout_calibration is None or not plan.get('head_thresholds')):
        raise ValueError('Pixel evaluation requires --readout-calibration and a new VL40 head plan.')
    out = Path(out)
    if (out / 'per_rna.csv').exists() and not (out / 'evaluation.json').exists():
        raise ValueError('Existing unversioned results: use a new output directory and --map-cache for old maps.')
    root = Path(map_cache) if map_cache is not None else out
    state = _cache_identity(root, model, key, plan)
    if decoder == 'pixel':
        c = readout_calibration
        if (c.get('protocol') != PROTOCOL or c.get('model') != key
                or c.get('condition') != 'original' or c.get('numerical_state_sha256') != state
                or c.get('head_calibration_sha256') != plan.get('head_calibration_sha256')):
            raise ValueError('Readout calibration has a different model, head calibration, or protocol.')
    freeze(out / 'evaluation.json', dict(protocol=PROTOCOL if decoder == 'pixel' else 'legacy_fixed_05_greedy',
        model=key, numerical_state_sha256=state, plan=plan,
        readout_calibration=readout_calibration if decoder == 'pixel' else None,
        records=[_record_identity(r) for r in records]))
    save_json(out / 'plan.json', plan)
    rows = []
    for record in records:
        for name, condition in plan['conditions'].items():
            maps = _maps(record, condition, root, model, key, batch_size)
            if decoder == 'pixel':
                expected = set(readout_calibration['methods']) | {'FixedAttention'}
                if condition['attention_head'] is not None:
                    expected.add('Attention')
                if set(maps) != expected:
                    raise ValueError('Cached readouts differ from the frozen original-VL40 calibration.')
            for method, matrix in maps.items():
                if decoder == 'pixel':
                    if method in {'Attention', 'FixedAttention'}:
                        head = condition['attention_head' if method == 'Attention' else 'fixed_attention_head']
                        if head is None:
                            raise ValueError('Cached surviving Attention exists without a designated head.')
                        tau = plan['head_thresholds'][f'L{head[0]}H{head[1]}']
                    else:
                        if method not in readout_calibration['methods']:
                            raise ValueError(f'No original-VL40 threshold for {method}.')
                        tau = readout_calibration['methods'][method]['threshold']
                    metrics = intervention_metrics(matrix, record, method=method, threshold=tau)
                else:
                    metrics = legacy_intervention_metrics(matrix, record, already_apc=method in {'REDIAL', 'JAC'})
                for metric, value in metrics.items():
                    rows.append(dict(id=record['id'], model=key, condition=name, kind=condition['kind'],
                                     dose=condition['dose'], method=method, metric=metric, value=value))
        save_table(out / 'per_rna.csv', rows)
    frame = pd.DataFrame(rows)
    summary = frame.groupby(['model', 'condition', 'kind', 'dose', 'method', 'metric'], as_index=False).agg(mean=('value', 'mean'), n_rnas=('id', 'nunique'))
    save_table(out / 'endpoints.csv', summary)
    return rows
