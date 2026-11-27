"""Input records, CSV output, and attention caches."""
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


def read_jsonl(path):
    path = Path(path)
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_records(path, channel=0, max_length=None):
    records = read_jsonl(path)
    ids = set()
    for record in records:
        if record['id'] in ids:
            raise ValueError(f"Duplicate RNA identifier: {record['id']}")
        ids.add(record['id'])
        sequence = record['sequence'].upper().replace('T', 'U')
        if not sequence or set(sequence) - set('ACGUNX'):
            raise ValueError(f"Unsupported sequence: {record['id']}")
        record['sequence'] = sequence
        if 'channels' in record:
            record['pairs'] = record['channels'][channel]
        observed = np.asarray(record.get('observed_indices', list(range(len(sequence)))), dtype=int)
        if len(observed) < 1 or np.any(observed < 0) or np.any(observed >= len(sequence)) or np.any(np.diff(observed) <= 0):
            raise ValueError(f"Invalid observed indices: {record['id']}")
        record['observed_indices'] = observed
        contact = np.zeros((len(observed), len(observed)), dtype=bool)
        for i, j in record.get('pairs', []):
            if not 0 <= i < j < len(observed):
                raise ValueError(f"Invalid pair coordinates: {record['id']}")
            contact[i, j] = contact[j, i] = True
        record['contact'] = contact
    return [r for r in records if max_length is None or len(r['sequence']) <= max_length]


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def save_table(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def sequence_key(sequence):
    return hashlib.sha256(sequence.encode()).hexdigest()


class AttentionCache:
    def __init__(self, directory, model=None, model_key=None):
        self.directory = Path(directory)
        self.model = model
        self.model_key = model_key
        self.directory.mkdir(parents=True, exist_ok=True)
        self.index_path = self.directory / 'index.json'
        self.index = json.loads(self.index_path.read_text()) if self.index_path.exists() else {'schema_version': 1, 'model': model_key, 'records': []}
        if self.index.get('model') != model_key:
            raise ValueError('Attention cache belongs to a different model.')
        if model is not None:
            from .identity import numerical_state_sha256
            identity = numerical_state_sha256(model)
            previous = self.index.get('numerical_state_sha256')
            if self.index_path.exists() and previous != identity:
                raise ValueError('Cache has a different or unspecified model state. Use cache-only for archived attention, or choose a new cache directory.')
            self.index['numerical_state_sha256'] = identity
            save_json(self.index_path, self.index)
        self.lookup = {r['sequence']: r for r in self.index['records']}

    def get(self, record):
        sequence = record['sequence']
        if sequence in self.lookup:
            path = self.directory / self.lookup[sequence]['file']
            array = np.load(path, mmap_mode='r', allow_pickle=False)
        else:
            if self.model is None:
                raise FileNotFoundError(f"No cached attention for {record['id']}")
            array = np.asarray(self.model.get_attention(sequence))
            filename = sequence_key(sequence) + '.npy'
            temporary = self.directory / (filename + '.tmp')
            with temporary.open('wb') as stream:
                np.save(stream, array, allow_pickle=False)
            temporary.replace(self.directory / filename)
            item = dict(id=record['id'], sequence=sequence, file=filename)
            self.lookup[sequence] = item
            self.index['records'].append(item)
            save_json(self.index_path, self.index)
        if array.ndim != 4 or array.shape[-2:] != (len(sequence), len(sequence)) or not np.isfinite(array).all() or np.any(array < 0):
            raise ValueError('Expected finite nonnegative attention (layers, heads, L, L).')
        return array
