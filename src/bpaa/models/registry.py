"""Lazy model loading; optional backends are imported when requested."""
import importlib
import json
from pathlib import Path
from bpaa.paths import resolve_path, model_root, source_root

_PUBLIC = {
    'rnafm': ('rnafm', 'RNAFMModel'), 'rinalmo': ('rinalmo', 'RiNALMoModel'),
    'aido-rna': ('aido_rna', 'AIDORNAModel'), 'nucleicbert': ('nucleicbert', 'NucleicBERTModel'),
    'ribogram': ('ribogram', 'RiboGRAMModel'), 'rnagenesis': ('rnagenesis', 'RNAGenesisModel'),
    'rnaernie': ('rnaernie', 'RNAErnieModel'), 'structrfm': ('structrfm', 'StructRFMModel'),
    'mprna': ('mprna', 'MPRNAModel'), 'ernierna': ('ernierna', 'ErnieRNAModel'),
    'rclm': ('rclm', 'RCLMModel'), 'rnamsm': ('rnamsm', 'RnaMsmModel'),
    'rnaelectra': ('rnaelectra', 'RNAElectraModel'), 'lucaone': ('lucaone', 'LucaOneModel'),
    'omnibiote': ('omnibiote', 'OmniBioTEModel'), 'glm2': ('glm2', 'GLM2Model'),
    'evo2': ('evo2', 'Evo2Model'), 'eva': ('eva', 'EVAModel'),
    'rnaverse': ('rnaverse', 'RNAverseModel'), 'limber': ('limber', 'LIMBERModel'),
    'ribospan': ('ribospan', 'RiboSpanModel'), 'resm': ('resm', 'RESMModel'),
    'protrna': ('protrna', 'ProtRNAModel'),
}
VARIANTS = {
    'baseline': 'rope', 'absolute': 'absolute', 'one_head': 'one-head',
    'recurrence_only': 'pairwise-all-zero', 'prior_recurrence': 'pairwise-all',
    'single_recurrent_channel': 'pairwise-single', 'lower_window': 'lower-window',
    'upper_window': 'upper-window', 'ddl': 'ddl', 'attnres_block2': 'attnres-block2',
}
_PATH_KEYS = {'checkpoint_path', 'config_path', 'source_path', 'repo_root', 'weight_path',
              'cfg_dir', 'original_ckpt', 'eva_src', 'runtime_path', 'model_path'}


def default_options(name):
    weights, source = model_root(name), source_root(name)
    return {
        'rnafm': dict(model_path=weights / 'RNA-FM_pretrained.pth'),
        'rinalmo': dict(original_ckpt=weights / 'rinalmo_giga_pretrained.pt'),
        'nucleicbert': dict(checkpoint_path=weights / 'pretrained.pt', repo_root=source),
        'ribogram': dict(checkpoint_path=weights / 'RiboGRAM.pkl', source_path=source),
        'rnagenesis': dict(checkpoint_path=weights, source_path=weights),
        'rclm': dict(weight_path=weights / 'epoch_67000', cfg_dir=source / 'cfg_95'),
        'omnibiote': dict(checkpoint_path=weights / 'omnibiota-multi-E-mixed-XL-char.pt', source_path=source / 'src', dtype='bfloat16'),
        'glm2': dict(checkpoint_path=weights, source_path=weights, dtype='bfloat16'),
        'eva': dict(checkpoint_path=weights / 'EVA_1.4B_CLM', eva_src=source),
        'rnaverse': dict(checkpoint_path=weights / 'rnaverse', source_path=source),
        'limber': dict(checkpoint_path=weights / 'LIMBER-macro', source_path=source),
        'ribospan': dict(checkpoint_path=weights / 'RIBOSPAN-1K-15', source_path=source),
        'resm': dict(checkpoint_path=weights / 'RESM-650M-KDNY.pt', source_path=source),
        'protrna': dict(checkpoint_path=weights / 'torch'),
    }.get(name, {})


def list_models():
    return [*_PUBLIC, *('in_house/' + name for name in VARIANTS)]


def load_model(name='in_house/baseline', device='auto', **kwargs):
    kwargs = {**default_options(name), **kwargs}
    if name == 'in_house':
        name = 'in_house/baseline'
    if name.startswith('in_house/'):
        variant = name.split('/', 1)[1]
        if variant not in VARIANTS:
            raise ValueError(f'Unknown in_house variant: {variant}')
        module, cls = 'in_house_model', 'InHouseModel'
        kwargs['variant'] = VARIANTS[variant]
    elif name in _PUBLIC:
        module, cls = _PUBLIC[name]
    else:
        raise ValueError(f'Unknown model {name!r}; choices: {list_models()}')
    for key in _PATH_KEYS & kwargs.keys():
        if kwargs[key] is not None:
            kwargs[key] = str(resolve_path(kwargs[key]))
    constructor = getattr(importlib.import_module('.' + module, __package__), cls)
    if name in {'rinalmo', 'aido-rna', 'rnaernie', 'structrfm', 'mprna', 'ernierna', 'rnamsm', 'rnaelectra', 'lucaone'} and 'model_name' not in kwargs:
        releases = json.loads(Path(__file__).with_name('releases.json').read_text())
        release = next(row for row in releases if row['model'] == name)
        repository = release['weights_url'].removeprefix('https://huggingface.co/')
        revision = release['revision']
        if not revision:
            raise ValueError(f'Missing frozen revision for {name}; provide model_name explicitly.')
        if name == 'aido-rna':
            kwargs.update(model_name=repository, revision=revision)
        else:
            from huggingface_hub import snapshot_download
            kwargs['model_name'] = snapshot_download(repository, revision=revision)
            if name == 'rinalmo':
                from bpaa.paths import model_root
                kwargs.setdefault('original_ckpt', str(model_root('rinalmo') / 'rinalmo_giga_pretrained.pt'))
    return constructor(device=device, **kwargs)
