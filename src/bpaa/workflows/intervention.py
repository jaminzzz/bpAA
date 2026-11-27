"""Frozen structural-head doses and layer-matched controls."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
import pandas as pd
from bpaa.analysis.perturbation import intervene, anchored_msa, all_maps
from bpaa.analysis.contact import intervention_metrics, scoreable
from bpaa.io import save_json, save_table, sequence_key

SEEDS = (20261004, 20261005, 20261006)


def make_plan(calibration, cutoff=.1):
    table = pd.read_csv(calibration).sort_values(['max_f1', 'layer', 'head'], ascending=[False, True, True], kind='stable')
    ranked = [(int(r.layer), int(r.head)) for r in table.itertuples()]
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
        available = next((head for head in ranked if head not in [tuple(h) for h in condition['heads']]), None)
        condition['attention_head'] = available
        condition['fixed_attention_head'] = ranked[0]
    return dict(cutoff=cutoff, structural_heads=structural, n_structural_heads=n, doses=doses, conditions=conditions, unavailable_controls=unavailable)


def run(records, model, key, plan, out, batch_size=1):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    from bpaa.identity import freeze, numerical_state_sha256
    freeze(out / 'identity.json', dict(model=key, numerical_state_sha256=numerical_state_sha256(model), plan=plan))
    save_json(out / 'plan.json', plan)
    rows = []
    native_key = 'in_house' if key.startswith('in_house/') else key
    for record in records:
        if not scoreable(record):
            raise ValueError(f"Unscorable RNA: {record['id']}")
        sequence = record['sequence']
        for name, condition in plan['conditions'].items():
            cache = out / 'maps' / condition['cache_condition'] / (sequence_key(sequence) + '.npz')
            cache.parent.mkdir(parents=True, exist_ok=True)
            if cache.exists():
                with np.load(cache, allow_pickle=False) as saved:
                    maps = {method: saved[method].copy() for method in saved.files}
            else:
                model._resolve_head_specs(condition['heads'])
                with anchored_msa(model, native_key, sequence), intervene(model, native_key, condition['heads']):
                    maps, _ = all_maps(model, native_key, sequence, batch_size)
                    attention = model.get_attention(sequence)
                    if condition['attention_head'] is not None:
                        l, h = condition['attention_head']
                        maps['Attention'] = attention[l - 1, h - 1]
                    l, h = condition['fixed_attention_head']
                    maps['FixedAttention'] = attention[l - 1, h - 1]
                np.savez_compressed(cache, **maps)
            for method, matrix in maps.items():
                metrics = intervention_metrics(matrix, record, already_apc=method in {'REDIAL', 'JAC'})
                for metric, value in metrics.items():
                    rows.append(dict(id=record['id'], model=key, condition=name, kind=condition['kind'], dose=condition['dose'], method=method, metric=metric, value=value))
            save_table(out / 'per_rna.csv', rows)
    frame = pd.DataFrame(rows)
    summary = frame.groupby(['model', 'condition', 'kind', 'dose', 'method', 'metric'], as_index=False).agg(mean=('value', 'mean'), n_rnas=('id', 'nunique'))
    save_table(out / 'endpoints.csv', summary)
    return rows
