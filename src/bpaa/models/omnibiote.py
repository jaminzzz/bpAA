"""omnibiote model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
import hashlib
import importlib.util
from numbers import Integral
import os
from pathlib import Path
import pickle
import sys
import threading
import types
import numpy as np
import torch
from .base import RNAModelBase
OMNIBIOTE_ROOT_DEFAULT = model_root('omnibiote')
OMNIBIOTE_CHECKPOINT_DEFAULT = 'omnibiota-multi-E-mixed-XL-char.pt'
_IMPORT_LOCK = threading.RLock()

def _load_backend(source_path):
    """Load upstream model.py privately, without leaving a 'model' alias."""
    source = Path(source_path).expanduser().resolve()
    for filename in ('model.py', 'metrics.py'):
        if not (source / filename).is_file():
            raise FileNotFoundError(f'OmniBioTE source not found: {source / filename}. See README.md. or set BPAA_OMNIBIOTE_SRC.')
    name = '_bpaa_omnibiote_' + hashlib.sha256(str(source).encode()).hexdigest()[:16]
    with _IMPORT_LOCK:
        if name in sys.modules:
            return sys.modules[name]
        metrics_name = name + '_metrics'
        metrics_spec = importlib.util.spec_from_file_location(metrics_name, source / 'metrics.py')
        metrics = importlib.util.module_from_spec(metrics_spec)
        sys.modules[metrics_name] = metrics
        previous = sys.modules.get('metrics')
        try:
            metrics_spec.loader.exec_module(metrics)
            sys.modules['metrics'] = metrics
            spec = importlib.util.spec_from_file_location(name, source / 'model.py')
            backend = importlib.util.module_from_spec(spec)
            sys.modules[name] = backend
            spec.loader.exec_module(backend)
        except BaseException:
            sys.modules.pop(name, None)
            sys.modules.pop(metrics_name, None)
            raise
        finally:
            if previous is None:
                sys.modules.pop('metrics', None)
            else:
                sys.modules['metrics'] = previous
        return backend

def _checkpoint_pickle(backend):
    """Resolve the release's 'model.*' classes without changing sys.path."""

    class Unpickler(pickle.Unpickler):

        def find_class(self, module, name):
            if module == 'model':
                return getattr(backend, name)
            if module == 'metrics':
                return getattr(sys.modules[backend.__name__ + '_metrics'], name)
            return super().find_class(module, name)
    module = types.ModuleType('_bpaa_omnibiote_pickle')
    module.Unpickler = Unpickler
    module.load = pickle.load
    module.loads = pickle.loads
    return module

class OmniBioTEModel(RNAModelBase):
    """Single-nucleotide OmniBioTE, defaulting to the XL base checkpoint."""
    supports_special_attention = True
    n_special_prefix = 1
    n_special_suffix = 1

    def __init__(self, checkpoint_path=None, source_path=None, device='auto', dtype='auto', size='XL'):
        sizes = {'small': 'small', 'medium': 'medium', 'large': 'large', 'xl': 'XL'}
        if str(size).lower() not in sizes:
            raise ValueError('OmniBioTE size must be small, medium, large, or XL')
        self._size = sizes[str(size).lower()]
        source = Path(source_path or os.environ.get('BPAA_OMNIBIOTE_SRC', OMNIBIOTE_ROOT_DEFAULT)).expanduser()
        self._backend = _load_backend(source)
        filename = f'omnibiota-multi-E-mixed-{self._size}-char.pt'
        checkpoint = Path(checkpoint_path or os.environ.get('BPAA_OMNIBIOTE_CHECKPOINT', source / filename)).expanduser()
        if checkpoint.is_dir():
            checkpoint = checkpoint / filename
        if not checkpoint.is_file():
            raise FileNotFoundError(f'OmniBioTE checkpoint not found: {checkpoint}. See README.md. --with-weights or pass checkpoint_path. See README.md.')
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self._device = torch.device(device)
        if dtype == 'auto':
            dtype = torch.bfloat16 if self._device.type == 'cuda' else torch.float32
        elif isinstance(dtype, str):
            names = {'float32': torch.float32, 'float16': torch.float16, 'bfloat16': torch.bfloat16}
            if dtype not in names:
                raise ValueError('dtype must be auto, float32, float16, bfloat16, or None')
            dtype = names[dtype]
        if dtype is not None and dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError('OmniBioTE requires a floating-point dtype')
        self._model = torch.load(checkpoint, map_location='cpu', weights_only=False, pickle_module=_checkpoint_pickle(self._backend))
        if not isinstance(self._model, self._backend.OmniBioTA):
            raise ValueError('Expected an OmniBioTE base MLM, not an OmniBinder/downstream checkpoint')
        config = self._model.config
        if config.vocab_size != 49:
            raise ValueError('OmniBioTE requires a 49-token single-character checkpoint; BPE is unsupported')
        if config.autoregressive:
            raise ValueError('OmniBioTE requires the non-causal MLM checkpoint')
        self._checkpoint_path = str(checkpoint.resolve())
        self._source_path = str(source.resolve())
        if dtype is not None:
            for parameter in self._model.parameters():
                parameter.data = parameter.data.to(dtype=dtype)
        self._model = self._model.to(device=self._device).eval()
        self._base_token_ids = [4, 6, 7, 5]
        self._mask_token_id = 2

    @staticmethod
    def _normalize(sequence):
        if not isinstance(sequence, str) or not sequence:
            raise ValueError('OmniBioTE expects a nonempty RNA sequence string')
        sequence = sequence.upper().replace('U', 'T')
        if not sequence.isascii() or not sequence.isalpha():
            raise ValueError('OmniBioTE expects nucleotide letters only, without gaps or special tokens')
        return sequence

    def _tokenize(self, sequence):
        sequence = self._normalize(sequence)
        length = len(sequence) + self.n_special_prefix + self.n_special_suffix
        if length > self._model.config.context_length:
            raise ValueError(f'OmniBioTE input has {length} tokens including <RNA>/<EOS>; context length is {self._model.config.context_length}. No implicit truncation.')
        vocab = {'A': 4, 'T': 5, 'C': 6, 'G': 7, 'N': 8}
        ids = [11] + [vocab.get(base, 0) for base in sequence] + [3]
        return torch.tensor([ids], dtype=torch.long, device=self._device)

    def get_logits(self, sequence):
        tokens = self._tokenize(sequence)
        with torch.no_grad():
            logits = self._model(tokens)
        return logits[0, 1:-1, self._base_token_ids].detach().float().cpu().numpy()

    def get_masked_log_probs(self, sequence, mask_pos):
        tokens = self._tokenize(sequence)
        if not isinstance(mask_pos, Integral) or isinstance(mask_pos, bool) or (not 0 <= mask_pos < len(sequence)):
            raise ValueError('mask_pos must be a 0-based integer within the RNA sequence')
        tokens[0, int(mask_pos) + 1] = self._mask_token_id
        with torch.no_grad():
            logits = self._model(tokens)[0, int(mask_pos) + 1].float()
        return logits.log_softmax(-1)[self._base_token_ids].cpu().numpy()

    def get_attention(self, sequence, include_special=False):
        tokens = self._tokenize(sequence)
        attention = [None] * self.num_layers
        handles = []

        def capture(layer):

            def hook(module, inputs, output):
                batch, length, _ = output.shape
                width = self._model.config.n_embd
                q, k, _ = output.detach().split(width, dim=-1)
                q = q.reshape(batch, length, self.num_heads, self.head_dim)
                k = k.reshape(batch, length, self.num_heads, self.head_dim)
                attn = self._get_self_attn(layer)
                if getattr(attn.config, 'position_encoding', True) == 'rope':
                    q, k = self._backend.apply_rotary_emb(q, k, attn.freqs_cis)
                q, k = (q.transpose(1, 2).float(), k.transpose(1, 2).float())
                weights = (q @ k.transpose(-1, -2) * (8 / width)).softmax(-1)[0]
                if not include_special:
                    weights = weights[:, 1:-1, 1:-1]
                attention[layer] = weights.cpu().numpy()
            return hook
        try:
            for layer in range(self.num_layers):
                handles.append(self._get_self_attn(layer).c_attn.register_forward_hook(capture(layer)))
            with torch.no_grad():
                self._model(tokens)
        finally:
            for handle in handles:
                handle.remove()
        return np.stack(attention)

    def get_embeddings(self, sequence, layers=None):
        tokens = self._tokenize(sequence)
        layers = list(range(self.num_layers + 1)) if layers is None else list(layers)
        if any((not isinstance(layer, Integral) or isinstance(layer, bool) or (not 0 <= layer <= self.num_layers) for layer in layers)):
            raise ValueError(f'Embedding layers must be integers in 0..{self.num_layers}')
        result, handles = ({}, [])

        def capture(layer):

            def hook(module, inputs, output):
                result[layer] = output[0, 1:-1].detach().float().cpu().numpy()
            return hook
        try:
            for layer in dict.fromkeys(layers):
                if layer == 0:
                    module = self._model.transformer.drop
                elif layer == self.num_layers:
                    module = self._model.transformer.ln_f
                else:
                    module = self._model.transformer.h[layer - 1]
                handles.append(module.register_forward_hook(capture(layer)))
            if layers:
                with torch.no_grad():
                    self._model(tokens, return_embeddings=True)
        finally:
            for handle in handles:
                handle.remove()
        return {layer: result[layer] for layer in layers}

    @property
    def num_layers(self):
        return self._model.config.n_layer

    @property
    def num_heads(self):
        return self._model.config.n_head

    @property
    def head_dim(self):
        return self._model.config.n_embd // self.num_heads

    @property
    def name(self):
        return f'OmniBioTE-{self._size}-char'

    def _get_self_attn(self, layer_idx):
        return self._model.transformer.h[layer_idx].attn

    @property
    def _out_proj_attr(self):
        return 'c_proj'
