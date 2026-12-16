import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import torch
from safetensors.torch import save_file
from bpaa.models.in_house import InHouseConfig, InHouseSequenceModel


def test_five_stages_after_relocation(tmp_path):
    source = Path(__file__).resolve().parents[1]
    root = tmp_path / 'relocated'
    root.mkdir()
    for name in ['src', 'scripts']:
        shutil.copytree(source / name, root / name, ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(source / 'pyproject.toml', root / 'pyproject.toml')
    fixture = root / 'fixtures'
    fixture.mkdir()
    torch.manual_seed(7)
    config = InHouseConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64, max_length=64)
    native = InHouseSequenceModel(config).eval()
    save_file({k:v.contiguous() for k,v in native.state_dict().items()}, fixture / 'model.safetensors')
    (fixture / 'config.json').write_text(json.dumps(config.to_dict()))
    (fixture / 'models.json').write_text(json.dumps({'in_house/baseline':dict(checkpoint_path='fixtures/model.safetensors', config_path='fixtures/config.json')}))
    (fixture / 'input.jsonl').write_text(json.dumps(dict(id='toy', sequence='ACGUACGUACGU', pairs=[[0,11],[1,10],[2,9]]))+'\n')
    env = dict(os.environ, PYTHONPATH=str(root / 'src'), NUMPY_MADVISE_HUGEPAGE='0', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
    env.pop('BPAA_ROOT',None)
    def run(stage, *options):
        common=['--model','in_house/baseline','--device','cpu','--model-config','fixtures/models.json','--data','fixtures/input.jsonl','--attention-cache','cache/toy']
        subprocess.run([sys.executable,'-B',str(root/'scripts'/stage/'run.py'),*options,*common],cwd=tmp_path,env=env,check=True,capture_output=True,text=True)
    run('screening','calibrate','--out','outputs/calibration')
    calibration='outputs/calibration/val_allheads.csv'
    run('screening','evaluate','--calibration',calibration,'--out','outputs/screening')
    run('clustering','extract','--out','outputs/features.npz')
    run('clustering','fit','--features','outputs/features.npz','--clusters','2','--out','outputs/reference.npz')
    run('clustering','project','--features','outputs/features.npz','--reference','outputs/reference.npz','--out','outputs/clusters.csv')
    run('intervention','plan','--calibration',calibration,'--out','outputs/plan.json')
    plan=json.loads((root/'outputs/plan.json').read_text())
    plan['conditions']={'original':plan['conditions']['original']}
    (root/'outputs/plan.json').write_text(json.dumps(plan))
    run('intervention','calibrate','--plan','outputs/plan.json','--out','outputs/readout_calibration')
    run('intervention','run','--plan','outputs/plan.json','--readout-calibration','outputs/readout_calibration/calibration.json','--out','outputs/intervention')
    run('intervention','run','--cache-only','--map-cache','outputs/intervention','--plan','outputs/plan.json','--readout-calibration','outputs/readout_calibration/calibration.json','--out','outputs/intervention_cached')
    run('shaping','--calibration',calibration,'--out','outputs/shaping')
    run('agreement','select','--calibration',calibration,'--out','outputs/heads.json')
    run('agreement','evaluate','--selection','outputs/heads.json','--out','outputs/agreement')
    for filename in ['screening/test_per_rna.csv','clusters.csv','intervention/per_rna.csv','shaping/layer_statistics.csv']:
        assert (root/'outputs'/filename).is_file()

    import pandas as pd
    scored=pd.read_csv(root/'outputs/intervention/per_rna.csv')
    assert 'pixel_f1' in set(scored.metric) and 'greedy_f1' not in set(scored.metric)
    pd.testing.assert_frame_equal(scored,pd.read_csv(root/'outputs/intervention_cached/per_rna.csv'))
    assert (root/'outputs/readout_calibration/calibration.json').is_file()
