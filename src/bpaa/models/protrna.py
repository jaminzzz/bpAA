"""protrna model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
import json
from numbers import Integral
import os
from pathlib import Path
import numpy as np
import torch
from ._protrna_torch import ProtRNAEncoder
from ._utils import resolve_device
from .base import RNAModelBase
PROTRNA_ROOT_DEFAULT = model_root('protrna')
PROTRNA_SOURCE_DEFAULT = source_root('protrna')
PROTRNA_CHECKPOINT_DEFAULT = PROTRNA_ROOT_DEFAULT / 'torch'
PROTRNA_SOURCE_REVISION = '991037d63dd1f167c86e6a73cfec4b40e8d55432'

class ProtRNAModel(RNAModelBase):
    """Full original 33-layer ProtRNA, with no downstream prediction head."""
    supports_special_attention = True
    n_special_prefix = n_special_suffix = 1

    def __init__(self, checkpoint_path=None, source_path=None, device='auto', max_tokens=510):
        checkpoint = Path(checkpoint_path or os.environ.get('BPAA_PROTRNA_CHECKPOINT', PROTRNA_CHECKPOINT_DEFAULT)).expanduser()
        if checkpoint.is_dir():
            checkpoint = checkpoint / 'model.pt'
        config_path = checkpoint.parent / 'config.json'
        for path in [checkpoint, config_path]:
            if not path.is_file():
                raise FileNotFoundError(f'ProtRNA artifact missing: {path}. See README.md for weight preparation.')
        config = json.loads(config_path.read_text())
        if config.get('model_type') != 'protrna' or config['vocab_size'] != 38 or config.get('token_dropout') is not False or (config['source_revision'] != PROTRNA_SOURCE_REVISION):
            raise ValueError('ProtRNA requires the original bidirectional 38-token architecture and token_dropout=False')
        if config['num_layers'] < 1 or config['attention_heads'] < 1 or config['embed_dim'] % config['attention_heads'] or config['embed_dim'] // config['attention_heads'] % 2:
            raise ValueError('Invalid ProtRNA attention dimensions')
        if not isinstance(max_tokens, Integral) or isinstance(max_tokens, bool) or (not 1 <= max_tokens <= 510):
            raise ValueError('ProtRNA max_tokens must be an integer in 1..510')
        self.max_tokens = int(max_tokens)
        self._vocab = config['alphabet']
        if [self._vocab[key] for key in ['<cls>', '<pad>', '<eos>', '<mask>', 'a', 'c', 'g', 'u', 'x']] != [0, 1, 2, 32, 33, 36, 35, 34, 37]:
            raise ValueError('ProtRNA requires the original RNA-channel vocabulary')
        self._base_token_ids = [33, 36, 35, 34]
        self._mask_token_id = 32
        self._model = ProtRNAEncoder(**{key: config[key] for key in ['num_layers', 'embed_dim', 'attention_heads', 'vocab_size']})
        state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
        if not torch.equal(state['embed_tokens.weight'], state['lm_head.weight']):
            raise RuntimeError('Inconsistent ProtRNA tied embedding/LM weights')
        self._model.load_state_dict(state, strict=True)
        del state
        self._device = resolve_device(device)
        self._model = self._model.to(self._device).eval()
        self._checkpoint_path = str(checkpoint.resolve())
        self._config_path = str(config_path.resolve())
        self._source_path = str(Path(source_path or os.environ.get('BPAA_PROTRNA_SRC', PROTRNA_SOURCE_DEFAULT)).expanduser().resolve())

    @property
    def num_layers(self):
        return self._model.model_config.num_layers

    @property
    def num_heads(self):
        return self._model.model_config.num_attention_heads

    @property
    def head_dim(self):
        return self._model.model_config.embed_dim // self.num_heads

    @property
    def name(self):
        return 'ProtRNA'

    def _get_self_attn(self, layer_idx):
        return self._model.layers[layer_idx].self_attn

    @property
    def _out_proj_attr(self):
        return 'out_proj'

    def _normalize(self, sequence):
        if not isinstance(sequence, str) or not sequence:
            raise ValueError('ProtRNA expects a nonempty RNA sequence string')
        if not sequence.isascii() or not sequence.isalpha():
            raise ValueError('ProtRNA expects nucleotide letters without whitespace, gaps or special tokens')
        if len(sequence) > self.max_tokens:
            raise ValueError(f'ProtRNA input length {len(sequence)} exceeds max_tokens={self.max_tokens}; no implicit truncation')
        sequence = sequence.upper().replace('T', 'U')
        return ''.join((base if base in 'ACGU' else 'X' for base in sequence))

    def _encode(self, sequence):
        return np.array([0, *[self._vocab[base.lower()] for base in self._normalize(sequence)], 2], dtype=np.int64)

    def _tokenize(self, sequence):
        return torch.as_tensor(self._encode(sequence), device=self._device).unsqueeze(0)

    def get_attention(self, sequence, include_special=False):
        with torch.no_grad():
            output = self._model(self._tokenize(sequence), need_head_weights=True)
        attention = output['attentions'][0].cpu().numpy()
        return attention if include_special else attention[..., 1:-1, 1:-1]

    def get_selected_attention(self, sequence, heads):
        heads = list(heads)
        for layer, head in heads:
            if not isinstance(layer, Integral) or isinstance(layer, bool) or (not 0 <= layer < self.num_layers) or (not isinstance(head, Integral)) or isinstance(head, bool) or (not 0 <= head < self.num_heads):
                raise ValueError('ProtRNA selected heads must be zero-based integer (layer, head) pairs')
        if not heads:
            self._normalize(sequence)
            return np.empty((0, len(sequence), len(sequence)), dtype=np.float32)
        attention = self.get_attention(sequence)
        return np.stack([attention[layer, head] for layer, head in heads])

    def get_logits(self, sequence):
        with torch.no_grad():
            output = self._model(self._tokenize(sequence))
        return output['logits'][0, 1:-1, :][:, self._base_token_ids].cpu().numpy()

    def get_masked_log_probs(self, sequence, mask_pos):
        tokens = self._tokenize(sequence)
        if not isinstance(mask_pos, Integral) or isinstance(mask_pos, bool) or (not 0 <= mask_pos < len(sequence)):
            raise ValueError('mask_pos must be a 0-based integer within the RNA sequence')
        tokens[0, int(mask_pos) + 1] = 32
        with torch.no_grad():
            logits = self._model(tokens)['logits'][0, int(mask_pos) + 1]
        return logits.log_softmax(-1)[self._base_token_ids].cpu().numpy()

    def _layers(self, layers):
        layers = list(range(self.num_layers + 1)) if layers is None else list(layers)
        if any((not isinstance(layer, Integral) or isinstance(layer, bool) or (not 0 <= layer <= self.num_layers) for layer in layers)):
            raise ValueError(f'ProtRNA embedding layers must be integers in 0..{self.num_layers}')
        return layers

    def get_embeddings(self, sequence, layers=None):
        layers = self._layers(layers)
        with torch.no_grad():
            output = self._model(self._tokenize(sequence), repr_layers=layers)
        return {layer: output['representations'][layer][0, 1:-1].cpu().numpy() for layer in layers}

    def get_embeddings_batch(self, sequences, layers=None):
        if not sequences:
            return []
        layers = self._layers(layers)
        encoded = [self._encode(sequence) for sequence in sequences]
        tokens = torch.full((len(encoded), max(map(len, encoded))), 1, dtype=torch.long, device=self._device)
        for index, seq in enumerate(encoded):
            tokens[index, :len(seq)] = torch.as_tensor(seq, device=self._device)
        with torch.no_grad():
            output = self._model(tokens, repr_layers=layers)
        return [{layer: output['representations'][layer][index, 1:len(seq) - 1].cpu().numpy() for layer in layers} for index, seq in enumerate(encoded)]
