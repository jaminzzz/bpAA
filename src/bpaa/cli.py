"""Command-line entry points for the five analysis stages."""
import argparse
import json
import os
from pathlib import Path
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
import numpy as np
from bpaa.paths import resolve_path, project_root
from bpaa.io import load_records, read_jsonl, AttentionCache, save_json
from bpaa.models import load_model, list_models


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--model', choices=list_models(), default='in_house/baseline')
    p.add_argument('--device', default='auto')
    p.add_argument('--model-config', help='Optional JSON mapping model names to constructor options')
    p.add_argument('--data', default='data/datasets/ts70.jsonl')
    p.add_argument('--channel', type=int, choices=[0, 1, 2], default=0)
    p.add_argument('--ids', help='JSON list of identifiers to retain')
    p.add_argument('--msa', help='JSONL alignment contexts; required for RNA-MSM')
    p.add_argument('--attention-cache', default=None)
    p.add_argument('--cache-only', action='store_true')
    p.add_argument('--out', required=True)
    return p


def records(args):
    rows = load_records(resolve_path(args.data), channel=args.channel)
    if args.ids:
        wanted = set(json.loads(resolve_path(args.ids).read_text()))
        rows = [r for r in rows if r['id'] in wanted]
        if {r['id'] for r in rows} != wanted:
            raise ValueError('Some requested identifiers are absent from the input dataset.')
    return rows


def model(args):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    configs = json.loads(resolve_path(args.model_config).read_text()) if args.model_config else {}
    kwargs = dict(configs.get(args.model, {}))
    if args.model == 'rnamsm':
        if not args.msa:
            raise ValueError('RNA-MSM requires --msa with real homolog alignments.')
        kwargs.update(msa_lookup={r['sequence']: r['rows'] for r in read_jsonl(resolve_path(args.msa))}, msa_max_depth=256)
    return load_model(args.model, device=args.device, **kwargs)


def cache(args):
    directory = resolve_path(args.attention_cache or ('cache/attention/' + args.model))
    return AttentionCache(directory, model=None if args.cache_only else model(args), model_key=args.model)


def screening_main():
    from bpaa.workflows.screening import calibrate, evaluate, lofo
    p = parser('Calibrate all heads on validation data or evaluate frozen thresholds.')
    p.add_argument('task', choices=['calibrate', 'evaluate', 'lofo'])
    p.add_argument('--calibration', help='val_allheads.csv for frozen evaluation')
    p.add_argument('--threshold-step', type=float, default=.001)
    args = p.parse_args()
    rows, store, out = records(args), cache(args), resolve_path(args.out)
    if args.task == 'calibrate':
        calibrate(rows, store, out, args.threshold_step)
    elif args.task == 'evaluate':
        if not args.calibration:
            p.error('evaluate requires --calibration')
        evaluate(rows, store, resolve_path(args.calibration), out)
    else:
        lofo(rows, store, out, args.threshold_step)


def clustering_main():
    from bpaa.workflows.clustering import extract, project, fit, compare
    p = parser('Extract and cluster attention morphology without structure labels.')
    p.add_argument('task', choices=['extract', 'project', 'fit', 'compare'])
    p.add_argument('--features', nargs='+')
    p.add_argument('--reference', default='data/reference/clustering_k10.npz')
    p.add_argument('--clusters', type=int, default=10)
    p.add_argument('--seed', type=int, default=20261027)
    p.add_argument('--causal', action='store_true')
    args = p.parse_args()
    out = resolve_path(args.out)
    if args.task == 'extract':
        extract(records(args), cache(args), out, args.causal or args.model in {'evo2', 'eva'})
    elif args.task == 'project':
        if not args.features or len(args.features) != 1:
            p.error('project requires one --features NPZ')
        project(resolve_path(args.features[0]), resolve_path(args.reference), out)
    elif args.task == 'fit':
        if not args.features:
            p.error('fit requires --features NPZ files, one per model')
        fit([resolve_path(f) for f in args.features], out, args.clusters, args.seed)
    else:
        if not args.features or len(args.features) != 2:
            p.error('compare requires two --features assignment CSV files')
        compare(*[resolve_path(f) for f in args.features], out)


def intervention_main():
    from bpaa.workflows.intervention import make_plan, calibrate_readouts, run
    p = parser('Calibrate intact VL40 readouts, then freeze thresholds for every intervention.')
    p.set_defaults(data=None)
    p.add_argument('task', choices=['plan', 'calibrate', 'run'])
    p.add_argument('--calibration', help='VL40 per-head val_allheads.csv for plan creation')
    p.add_argument('--plan')
    p.add_argument('--readout-calibration', help='calibration.json from intact-VL40 intervention calibrate')
    p.add_argument('--map-cache', help='Existing bpAA raw-map output directory, including identity.json')
    p.add_argument('--decoder', choices=['pixel', 'greedy'], default='pixel',
                   help='pixel: frozen VL40 threshold; greedy: explicit historical fixed-0.5 endpoint')
    p.add_argument('--batch-size', type=int, default=1)
    args = p.parse_args()
    if args.task == 'plan':
        if not args.calibration:
            p.error('plan requires --calibration')
        save_json(resolve_path(args.out), make_plan(resolve_path(args.calibration)))
        return
    if not args.plan:
        p.error(f'{args.task} requires --plan')
    if args.task == 'run' and args.decoder == 'pixel' and not args.readout_calibration:
        p.error('pixel run requires --readout-calibration from intact VL40')
    args.data = args.data or ('data/datasets/vl40.jsonl' if args.task == 'calibrate' else 'data/datasets/ts70.jsonl')
    design = json.loads(resolve_path(args.plan).read_text())
    calibration = json.loads(resolve_path(args.readout_calibration).read_text()) if args.readout_calibration else None
    rows = records(args)
    native = None if args.cache_only else model(args)
    maps = resolve_path(args.map_cache) if args.map_cache else None
    if args.task == 'calibrate':
        calibrate_readouts(rows, native, args.model, design, resolve_path(args.out), args.batch_size, map_cache=maps)
    else:
        run(rows, native, args.model, design, resolve_path(args.out), args.batch_size,
            readout_calibration=calibration, map_cache=maps, decoder=args.decoder)


def shaping_main():
    import pandas as pd
    from bpaa.workflows.shaping import evaluate
    p = parser('Evaluate final in_house endpoints and mechanism ablations.')
    p.add_argument('--calibration', required=True)
    p.add_argument('--mechanisms', nargs='+', default=['intact'], choices=['intact', 'prior_off', 'carry_off', 'ddl_off'])
    p.add_argument('--masked-stride', type=int, default=0)
    args = p.parse_args()
    if not args.model.startswith('in_house/'):
        p.error('shaping uses final in_house variants')
    table = pd.read_csv(resolve_path(args.calibration)).sort_values(['layer', 'head'], kind='stable')
    selected = table.iloc[int(table.max_f1.to_numpy().argmax())]
    evaluate(records(args), model(args), (int(selected.layer), int(selected['head'])), float(selected.thresh), args.mechanisms, resolve_path(args.out), args.masked_stride)


def agreement_main():
    from bpaa.workflows.agreement import select_heads, evaluate, statistics
    p = parser('Compute bpAA from frozen qualifying heads and assess reliability.')
    p.add_argument('task', choices=['select', 'evaluate', 'statistics'])
    p.add_argument('--calibration')
    p.add_argument('--selection')
    p.add_argument('--decoder', choices=['pixel', 'greedy'], default='pixel')
    p.add_argument('--table')
    p.add_argument('--metric', default='pixel_f1', help='Outcome column; greedy_f1 is an explicit legacy comparison')
    p.add_argument('--bootstrap-replicates', type=int, default=2000)
    p.add_argument('--bootstrap-unit', choices=['auto', 'sequence', 'pdb'], default='auto')
    p.add_argument('--seed', type=int, default=20261001)
    args = p.parse_args()
    if args.task == 'select':
        if not args.calibration:
            p.error('select requires --calibration')
        save_json(resolve_path(args.out), select_heads(resolve_path(args.calibration)))
    elif args.task == 'evaluate':
        if not args.selection:
            p.error('evaluate requires --selection')
        selection = json.loads(resolve_path(args.selection).read_text())
        if not selection['applicable']:
            save_json(resolve_path(args.out) / 'status.json', dict(applicable=False, reason='Fewer than two validation-qualified heads.'))
            return
        evaluate(records(args), cache(args), selection, resolve_path(args.out), args.decoder)
    else:
        if not args.table:
            p.error('statistics requires --table')
        statistics(resolve_path(args.table), resolve_path(args.out), args.metric, args.bootstrap_replicates, args.seed, args.bootstrap_unit)
