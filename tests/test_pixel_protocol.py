"""Publication readout calibration and frozen-threshold regression tests."""
import copy
import json
import numpy as np
import pandas as pd
import pytest
from bpaa.analysis.calibration import default_thresholds, f1_from_counts
from bpaa.analysis.contact import intervention_metrics, legacy_intervention_metrics, readout_probabilities, pixels
from bpaa.analysis.scores import apc, sigmoid
from bpaa.io import save_json, sequence_key
from bpaa.workflows.intervention import make_plan, calibrate_readouts, run
from bpaa.workflows.agreement import statistics


def record(n, name, positives=1):
    contact = np.zeros((n, n), dtype=bool)
    i, j = np.triu_indices(n, 4)
    contact[i[:positives], j[:positives]] = True
    contact |= contact.T
    return dict(id=name, sequence='A' * n, observed_indices=np.arange(n), contact=contact)


def matrix_from_pixels(r, values):
    a = np.zeros_like(r['contact'], dtype=float)
    i, j, _ = pixels(r)
    logits = np.log(values / (1 - values))
    a[i, j] = a[j, i] = logits
    return a


def test_pixel_allows_multiple_partners_and_uses_count_epsilon():
    r = record(8, 'multiplet')
    r['contact'][:] = False
    r['contact'][0, 4] = r['contact'][4, 0] = True
    r['contact'][0, 7] = r['contact'][7, 0] = True
    a = np.full((8, 8), -5.)
    a[0, 4] = a[4, 0] = 3.
    a[0, 7] = a[7, 0] = 4.
    result = intervention_metrics(a, r, method='REDIAL', threshold=.9)
    assert (result['tp'], result['fp'], result['fn']) == (2, 0, 0)
    assert result['pixel_f1'] == float(f1_from_counts(2, 0, 0)[0])
    assert legacy_intervention_metrics(a, r, already_apc=True)['greedy_f1'] < result['pixel_f1']


def test_threshold_equality_is_inclusive():
    r = record(8, 'boundary')
    a = np.full((8, 8), -5.)
    a[0, 4] = a[4, 0] = 0.
    a[0, 5] = a[5, 0] = 0.
    result = intervention_metrics(a, r, method='JAC', threshold=.5)
    assert (result['tp'], result['fp'], result['fn']) == (1, 1, 0)
    with pytest.raises(ValueError, match='threshold'):
        intervention_metrics(a, r, method='JAC', threshold=np.nan)


@pytest.mark.parametrize('method', ['REDIAL', 'JAC', 'NDA', 'Attention', 'FixedAttention'])
def test_full_input_correction_and_unchanged_continuous_metrics(method):
    r = record(6, 'observed')
    r['sequence'] = 'A' * 9
    r['observed_indices'] = np.array([0, 1, 3, 4, 7, 8])
    a = np.random.default_rng(7).random((9, 9)).astype(np.float32)
    sym = a + a.T if method in {'Attention', 'FixedAttention'} else .5 * (a + a.T)
    expected = sym if method in {'REDIAL', 'JAC'} else apc(sym)
    i, j, _ = pixels(r)
    expected = sigmoid(expected[np.ix_(r['observed_indices'], r['observed_indices'])][i, j])
    np.testing.assert_array_equal(readout_probabilities(a, r, method), expected)
    result = intervention_metrics(a, r, method=method, threshold=.55)
    legacy = legacy_intervention_metrics(a, r, already_apc=method in {'REDIAL', 'JAC'})
    assert result['ap'] == legacy['ap'] and result['auroc'] == legacy['auroc']


def fixture_cache(tmp_path):
    table = tmp_path / 'heads.csv'
    pd.DataFrame([dict(layer=1, head=1, max_f1=.4, thresh=.667),
                  dict(layer=1, head=2, max_f1=.01, thresh=.411)]).to_csv(table, index=False)
    plan = make_plan(table)
    root = tmp_path / 'maps'
    # Old raw-cache identities lack threshold fields but the head design is identical.
    old_plan = {k: v for k, v in plan.items() if k not in {'head_thresholds', 'head_calibration_sha256'}}
    save_json(root / 'identity.json', dict(model='fixture', numerical_state_sha256='state', plan=old_plan))
    a, b = record(8, 'short', 1), record(20, 'long', 50)
    values_a = np.array([.9] + [.8] * 5 + [.1] * 4)
    values_b = np.array([.6] * 50 + [.7] * 86)
    for r, values in [(a, values_a), (b, values_b)]:
        directory = root / 'maps/original'
        directory.mkdir(parents=True, exist_ok=True)
        matrix = matrix_from_pixels(r, values)
        np.savez_compressed(directory / (sequence_key(r['sequence']) + '.npz'), REDIAL=matrix,
                            Attention=np.abs(matrix), FixedAttention=np.abs(matrix))
    return [a, b], plan, root


def test_calibration_is_pooled_original_only_and_smallest_grid_maximum(tmp_path):
    records, plan, root = fixture_cache(tmp_path)
    # No structural or control caches exist: calibration must only use original maps.
    calibration = calibrate_readouts(records, None, 'fixture', plan, tmp_path/'calibration', map_cache=root)
    scores, truth = [], []
    for r in records:
        with np.load(root/'maps/original'/(sequence_key(r['sequence'])+'.npz')) as z:
            scores.append(readout_probabilities(z['REDIAL'], r, 'REDIAL'))
        truth.append(pixels(r)[2])
    grid = default_thresholds()
    pred = np.concatenate(scores)[:, None] >= grid
    y = np.concatenate(truth)[:, None]
    tp = np.count_nonzero(pred & y, axis=0)
    fp = np.count_nonzero(pred & ~y, axis=0)
    fn = np.count_nonzero(~pred & y, axis=0)
    pooled = f1_from_counts(tp, fp, fn)[0]
    expected = grid[np.argmax(pooled)]
    per_rna = []
    for p, t in zip(scores, truth):
        q = p[:, None] >= grid
        per_rna.append(f1_from_counts((q & t[:, None]).sum(0), (q & ~t[:, None]).sum(0), (~q & t[:, None]).sum(0))[0])
    assert expected != grid[np.argmax(np.mean(per_rna, axis=0))]
    assert calibration['methods']['REDIAL']['threshold'] == expected
    assert calibration['methods']['REDIAL']['pooled_VL40_pixel_f1'] == pooled.max()
    assert (tmp_path/'calibration/calibration_curves.npz').is_file()


def test_thresholds_frozen_across_conditions_test_labels_and_cache_only(tmp_path):
    records, plan, root = fixture_cache(tmp_path)
    calibration = calibrate_readouts(records, None, 'fixture', plan, tmp_path/'calibration', map_cache=root)
    frozen = copy.deepcopy(calibration)
    for r in records:
        with np.load(root/'maps/original'/(sequence_key(r['sequence'])+'.npz')) as z:
            original = {k:z[k] for k in z.files}
        for c in plan['conditions'].values():
            directory = root/'maps'/c['cache_condition'];directory.mkdir(parents=True, exist_ok=True)
            maps = {k:v.copy() for k,v in original.items()}
            if c['kind'] == 'structural':
                maps['REDIAL'] = np.full_like(maps['REDIAL'], np.log(.05/.95))
            np.savez_compressed(directory/(sequence_key(r['sequence'])+'.npz'), **maps)
    rows = run(records, None, 'fixture', plan, tmp_path/'test', readout_calibration=calibration, map_cache=root)
    frame = pd.DataFrame(rows)
    tau = frame[frame.metric.eq('threshold')]
    assert tau[tau.method.eq('REDIAL')].value.eq(calibration['methods']['REDIAL']['threshold']).all()
    assert tau[tau.method.eq('FixedAttention')].value.eq(.667).all()
    assert tau[tau.method.eq('Attention') & tau.kind.eq('structural')].value.eq(.411).all()
    assert frame[frame.metric.eq('pixel_f1') & frame.method.eq('REDIAL') & frame.kind.eq('structural')].value.eq(0).all()
    assert 'greedy_f1' not in set(frame.metric)
    changed = copy.deepcopy(records)
    for r in changed:
        r['contact'][:] = False
        r['contact'][0, -1] = r['contact'][-1, 0] = True
    run(changed, None, 'fixture', plan, tmp_path/'changed_test_labels', readout_calibration=calibration, map_cache=root)
    assert calibration == frozen
    with pytest.raises(ValueError, match='different model'):
        run(records, None, 'fixture', plan, tmp_path/'wrong_model',
            readout_calibration={**calibration, 'model':'other'}, map_cache=root)
    with pytest.raises(ValueError, match='requires --readout-calibration'):
        run(records, None, 'fixture', plan, tmp_path/'missing_calibration', map_cache=root)


def test_agreement_statistics_default_is_pixel(tmp_path):
    table = tmp_path/'per_rna.csv'
    pd.DataFrame(dict(bpAA=[.1,.4,.8,.2,.6], pixel_f1=[.1,.4,.8,.2,.6],
        greedy_f1=[.9,.6,.2,.8,.4], length=[8,11,16,9,14], gc=[.3,.6,.4,.7,.5],
        sequence_sha256=['a','b','c','d','e'])).to_csv(table, index=False)
    statistics(table, tmp_path/'stats', replicates=50)
    saved = json.loads((tmp_path/'stats/statistics.json').read_text())
    assert saved['metric'] == 'pixel_f1'
    assert saved['spearman_rho'] == pytest.approx(1.)


def test_agreement_outputs_cannot_mix_legacy_and_pixel_protocols(tmp_path):
    from bpaa.workflows.agreement import evaluate
    legacy = tmp_path/'unversioned'
    legacy.mkdir()
    (legacy/'per_rna.csv').write_text('greedy_f1\n0.5\n')
    with pytest.raises(ValueError, match='unversioned agreement'):
        evaluate([], None, {'applicable': False, 'heads': []}, legacy)
    out = tmp_path/'versioned'
    selection = dict(applicable=False, heads=[])
    evaluate([], None, selection, out, decoder='pixel')
    with pytest.raises(ValueError, match='different model or protocol'):
        evaluate([], None, selection, out, decoder='greedy')


def test_plan_uses_integral_native_head_keys(tmp_path):
    path=tmp_path/'heads.csv'
    pd.DataFrame([dict(layer=1.,head=2.,max_f1=.2,thresh=.6),
                  dict(layer=1.,head=1.,max_f1=.01,thresh=.4)]).to_csv(path,index=False)
    assert make_plan(path)['head_thresholds']=={'L1H2':.6,'L1H1':.4}
    pd.DataFrame([dict(layer=1.5,head=1,max_f1=.2,thresh=.6)]).to_csv(path,index=False)
    with pytest.raises(ValueError,match='positive integers'):
        make_plan(path)
