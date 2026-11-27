"""limber model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
import hashlib
import importlib.util
import json
import math
from numbers import Integral
import os
from pathlib import Path
import sys
import threading
import numpy as np
import torch
from .base import RNAModelBase
from ._utils import resolve_device
LIMBER_ROOT_DEFAULT = model_root('limber')
LIMBER_SOURCE_REVISION = '72a328aaa52a46a8916496eddb2feff86933a1d3'
LIMBER_HF_REPO = 'Ziyao1010/LIMBER'
LIMBER_HF_REVISION = 'd2d6ae673b27f4a62a02eb1f00a828a8b46fc2d4'
LIMBER_WEIGHT_SHA256 = 'fe739051a705ebd3d08e9ace82ae3739d960def5def2dcce2a5a90568d1af6e5'
_IMPORT_LOCK = threading.RLock()
_VOCAB = ('[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', 'A', 'U', 'C', 'G', 'N')
_CONFIG_KEYS = ('vocab_size', 'hidden_size', 'num_attention_heads', 'intermediate_size', 'max_position_embeddings', 'type_vocab_size', 'hidden_dropout_prob', 'attention_probs_dropout_prob', 'pad_token_id', 'layer_pattern', 'mamba_d_state', 'mamba_d_conv', 'mamba_expand', 'tie_word_embeddings', 'hidden_act', 'layer_norm_eps', 'initializer_range', 'position_embedding_type')

def _load_backend(source_path, runtime_path=None):
    source = Path(source_path).expanduser().resolve()
    filename = source / 'models/hybrid_mamba_bert.py'
    if not filename.is_file():
        raise FileNotFoundError(f'LIMBER source missing: {filename}. See README.md. or set source_path / BPAA_LIMBER_SRC. See README.md.')
    name = '_bpaa_limber_' + hashlib.sha256(str(source).encode()).hexdigest()[:16]
    with _IMPORT_LOCK:
        runtime = Path(runtime_path or os.environ.get('BPAA_LIMBER_RUNTIME', LIMBER_ROOT_DEFAULT / 'runtime'))
        if runtime.is_dir() and str(runtime.resolve()) not in sys.path:
            sys.path.insert(0, str(runtime.resolve()))
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, filename)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            try:
                spec.loader.exec_module(module)
            except BaseException:
                sys.modules.pop(name, None)
                raise
        return sys.modules[name]

def _make_model(backend, config):
    """Preserve native blocks while accepting HF4 tuple and HF5 Tensor returns."""
    from transformers.modeling_outputs import MaskedLMOutput

    class CompatibleLIMBER(backend.HybridMambaForMaskedLM):

        def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, output_hidden_states=False, **kwargs):
            hidden = self.embeddings(input_ids=input_ids, token_type_ids=token_type_ids)
            states = [hidden] if output_hidden_states else None
            ext_mask = None
            if attention_mask is not None:
                ext_mask = (1.0 - attention_mask[:, None, None].to(hidden.dtype)) * torch.finfo(hidden.dtype).min
            for layer, is_mamba in zip(self.layers, self.is_mamba):
                output = layer(hidden) if is_mamba else layer(hidden, attention_mask=ext_mask)
                hidden = output[0] if isinstance(output, tuple) else output
                if states is not None:
                    states.append(hidden)
            return MaskedLMOutput(logits=self.cls(hidden), hidden_states=tuple(states) if states is not None else None)
    return CompatibleLIMBER(config)

class _LIMBERTokenizer:
    """The author's single-base encoding, independent of HF tokenizer versions."""
    pad_token_id, unk_token_id, cls_token_id, sep_token_id, mask_token_id = range(5)

    def get_vocab(self):
        return dict(zip(_VOCAB, range(len(_VOCAB))))

    def __call__(self, sequences, padding=True, return_tensors='pt'):
        if isinstance(sequences, str):
            sequences = [sequences]
        if return_tensors != 'pt':
            raise ValueError('LIMBER tokenizer returns PyTorch tensors only')
        vocab = self.get_vocab()
        rows = [[2] + [vocab.get(base, 9) for base in seq] + [3] for seq in sequences]
        width = max(map(len, rows), default=0)
        if not padding and any((len(row) != width for row in rows)):
            raise ValueError('Ragged LIMBER batches require padding=True')
        ids = torch.zeros((len(rows), width), dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, row in enumerate(rows):
            ids[i, :len(row)] = torch.tensor(row, dtype=torch.long)
            mask[i, :len(row)] = 1
        return {'input_ids': ids, 'attention_mask': mask}

class LIMBERModel(RNAModelBase):
    """Original LIMBER-macro by default, loaded strictly from a local checkpoint."""
    supports_special_attention = True
    n_special_prefix = 1
    n_special_suffix = 1

    def __init__(self, checkpoint_path=None, source_path=None, runtime_path=None, device='auto', max_tokens=None):
        checkpoint = Path(checkpoint_path or os.environ.get('BPAA_LIMBER_CHECKPOINT', LIMBER_ROOT_DEFAULT / 'LIMBER-macro')).expanduser()
        if checkpoint.is_dir():
            directory, checkpoint = (checkpoint, checkpoint / 'pytorch_model.bin')
        else:
            directory = checkpoint.parent
        for path in (checkpoint, directory / 'model_config.json'):
            if not path.is_file():
                raise FileNotFoundError(f'LIMBER artifact missing: {path}. See README.md. --with-weights or pass checkpoint_path / BPAA_LIMBER_CHECKPOINT.')
        source = Path(source_path or os.environ.get('BPAA_LIMBER_SRC', LIMBER_ROOT_DEFAULT / 'source')).expanduser()
        values = json.loads((directory / 'model_config.json').read_text())
        self._backend = _load_backend(source, runtime_path)
        config = self._backend.HybridMambaConfig(**{key: values[key] for key in _CONFIG_KEYS if key in values})
        pattern = config.layer_pattern
        if not pattern or set(pattern) - set('TM') or 'T' not in pattern:
            raise ValueError('LIMBER attention APIs require at least one native Transformer block')
        if config.vocab_size != 10 or config.pad_token_id != 0 or config.is_decoder or (getattr(config, 'position_embedding_type', 'absolute') != 'absolute'):
            raise ValueError('LIMBER requires the released 10-token bidirectional BERT configuration')
        if config.hidden_size < 1 or config.num_attention_heads < 1 or config.hidden_size % config.num_attention_heads:
            raise ValueError('LIMBER requires positive heads dividing hidden_size')
        self._attention_block_idxs = tuple((i for i, kind in enumerate(pattern) if kind == 'T'))
        self._num_model_layers = len(pattern)
        self._device = resolve_device(device)
        if 'M' in pattern:
            if not self._backend._MAMBA_AVAILABLE:
                raise ImportError(f'LIMBER requires native mamba-ssm and causal-conv1d kernels matching this Python/PyTorch/CUDA build. Install the native Mamba kernels; backend import error: {self._backend._MAMBA_IMPORT_ERROR}')
            if self._device.type != 'cuda':
                raise RuntimeError('The released LIMBER Mamba kernels require CUDA; no substituted CPU encoder')
        limit = min(1022, config.max_position_embeddings - 2)
        if max_tokens is None:
            max_tokens = limit
        if not isinstance(max_tokens, Integral) or isinstance(max_tokens, bool) or (not 1 <= max_tokens <= limit):
            raise ValueError(f'max_tokens must be an integer in 1..{limit}')
        self.max_tokens = int(max_tokens)
        self._tokenizer = _LIMBERTokenizer()
        vocab_path = source / 'tokenizers/single/vocab.txt'
        if vocab_path.is_file() and tuple(vocab_path.read_text().splitlines()) != _VOCAB:
            raise ValueError('LIMBER single-nucleotide vocabulary differs from the official token IDs')
        self._base_token_ids = [5, 7, 8, 6]
        self._mask_token_id = 4
        self._model = _make_model(self._backend, config)
        state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
        self._model.load_state_dict(state, strict=True)
        del state
        self._model = self._model.to(device=self._device, dtype=torch.float32).eval()
        self._checkpoint_path = str(checkpoint.resolve())
        self._config_path = str((directory / 'model_config.json').resolve())
        self._source_path = str(source.resolve())

    def _normalize(self, sequence):
        if not isinstance(sequence, str) or not sequence or (not sequence.isascii()) or (not sequence.isalpha()):
            raise ValueError('LIMBER expects a nonempty sequence of nucleotide letters without spaces or gaps')
        if len(sequence) > self.max_tokens:
            raise ValueError(f'LIMBER input length {len(sequence)} exceeds max_tokens={self.max_tokens}; no implicit truncation')
        return ''.join((base if base in 'ACGU' else 'N' for base in sequence.upper().replace('T', 'U')))

    def _tokenize(self, sequence):
        return {key: value.to(self._device) for key, value in self._tokenizer(self._normalize(sequence)).items()}

    def get_logits(self, sequence):
        with torch.no_grad():
            output = self._model(**self._tokenize(sequence))
        return output.logits[0, 1:len(sequence) + 1, :][:, self._base_token_ids].detach().cpu().numpy()

    def get_masked_log_probs(self, sequence, mask_pos):
        inputs = self._tokenize(sequence)
        if not isinstance(mask_pos, Integral) or isinstance(mask_pos, bool) or (not 0 <= mask_pos < len(sequence)):
            raise ValueError('mask_pos must be a 0-based integer within the RNA sequence')
        inputs['input_ids'][0, int(mask_pos) + 1] = self._mask_token_id
        with torch.no_grad():
            logits = self._model(**inputs).logits[0, int(mask_pos) + 1]
        return logits.log_softmax(-1)[self._base_token_ids].detach().cpu().numpy()

    def get_attention(self, sequence, include_special=False):
        inputs = self._tokenize(sequence)
        weights, handles = ([None] * self.num_layers, [])

        def capture(index):

            def hook(module, args, kwargs):
                hidden = args[0] if args else kwargs['hidden_states']
                mask = kwargs.get('attention_mask', args[1] if len(args) > 1 else None)
                shape = (*hidden.shape[:-1], self.num_heads, self.head_dim)
                q = module.query(hidden).view(shape).transpose(1, 2)
                k = module.key(hidden).view(shape).transpose(1, 2)
                scores = q @ k.transpose(-1, -2) / math.sqrt(self.head_dim)
                if mask is not None:
                    scores = scores + mask
                weights[index] = scores.softmax(-1)[0].detach().cpu().numpy()
            return hook
        try:
            for index in range(self.num_layers):
                handles.append(self._get_self_attn(index).self.register_forward_pre_hook(capture(index), with_kwargs=True))
            with torch.no_grad():
                self._model(**inputs)
        finally:
            for handle in handles:
                handle.remove()
        if any((value is None for value in weights)):
            raise RuntimeError('LIMBER did not execute every native attention block')
        result = np.stack(weights)
        return result if include_special else result[:, :, 1:len(sequence) + 1, 1:len(sequence) + 1]

    def _layers(self, layers):
        requested = list(range(self.num_model_layers + 1)) if layers is None else list(layers)
        if any((not isinstance(layer, Integral) or isinstance(layer, bool) or (not 0 <= layer <= self.num_model_layers) for layer in requested)):
            raise ValueError(f'Embedding layers must be integers in 0..{self.num_model_layers}')
        return requested

    def get_embeddings(self, sequence, layers=None):
        return self.get_embeddings_batch([sequence], layers=layers)[0]

    def get_embeddings_batch(self, sequences, layers=None):
        layers = self._layers(layers)
        if not sequences:
            return []
        sequences = [self._normalize(sequence) for sequence in sequences]
        inputs = {key: value.to(self._device) for key, value in self._tokenizer(sequences).items()}
        with torch.no_grad():
            output = self._model(**inputs, output_hidden_states=True)
        return [{layer: output.hidden_states[layer][i, 1:len(seq) + 1].detach().cpu().numpy() for layer in layers} for i, seq in enumerate(sequences)]

    @property
    def num_layers(self):
        return len(self._attention_block_idxs)

    @property
    def num_model_layers(self):
        return self._num_model_layers

    @property
    def attention_block_idxs(self):
        return self._attention_block_idxs

    @property
    def num_heads(self):
        return self._model.config.num_attention_heads

    @property
    def head_dim(self):
        return self._model.config.hidden_size // self.num_heads

    @property
    def name(self):
        return 'LIMBER'

    def _get_self_attn(self, layer_idx):
        return self._model.layers[self._attention_block_idxs[layer_idx]].attention

    @property
    def _out_proj_attr(self):
        return 'output.dense'
