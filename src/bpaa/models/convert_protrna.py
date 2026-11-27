"""Convert the original ProtRNA H5 tensors to PyTorch without TensorFlow."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from bpaa.paths import resolve_path
from bpaa.io import save_json


def convert(source, out):
    import h5py
    metadata = json.loads(Path(__file__).with_name('protrna_mapping.json').read_text())
    digest = hashlib.sha256()
    with source.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    if digest.hexdigest() != metadata['original_h5_sha256']:
        raise ValueError('Expected the original ProtRNA_pretrained.h5 release.')
    state, covered, datasets = {}, set(), {}
    with h5py.File(source, 'r') as h5:
        h5.visititems(lambda name, item: datasets.update({name: item}) if isinstance(item, h5py.Dataset) else None)
        for row in metadata['tensors']:
            candidates = row['h5_names']
            if not candidates:
                raise ValueError(f"Missing native tensor: {row['native_name']}")
            for name in candidates:
                value = np.asarray(datasets[name])
                if row['transpose']:
                    value = value.T
                value = np.ascontiguousarray(value)
                if list(value.shape) != row['shape'] or hashlib.sha256(value.tobytes()).hexdigest() != row['sha256']:
                    raise ValueError(f'Native tensor does not match its reference: {name}')
                covered.add(name)
            state[row['torch_key']] = torch.from_numpy(value)
        if covered != set(datasets):
            raise ValueError('Some native H5 tensors were not consumed.')
    if not torch.equal(state['embed_tokens.weight'], state['lm_head.weight']):
        raise ValueError('The original embedding and decoder weights must be tied.')
    out.mkdir(parents=True, exist_ok=True)
    torch.save(state, out / 'model.pt')
    save_json(out / 'config.json', metadata['config'])
    save_json(out / 'conversion.json', dict(original_h5_sha256=digest.hexdigest(), n_native_datasets=len(covered), n_torch_keys=len(state), all_tensor_values_verified=True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True)
    p.add_argument('--out', default='weights/public/protrna/torch')
    args = p.parse_args()
    convert(resolve_path(args.input), resolve_path(args.out))


if __name__ == '__main__':
    main()
