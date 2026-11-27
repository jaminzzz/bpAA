"""rnagenesis model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
import hashlib
import importlib
import json
import math
from numbers import Integral
import os
from pathlib import Path
import sys
import threading
import types
import numpy as np
import torch
from .base import RNAModelBase
from ._utils import resolve_device
RNAGENESIS_ROOT_DEFAULT = Path(str(model_root('rnagenesis')))
RNAGENESIS_REVISION = 'd8a42130984cbf04f6a5e16a3aa0c0d6578036a8'
_IMPORT_LOCK = threading.RLock()

def _load_backend(source_path):
    """Import the existing local implementation without HF cache writes."""
    source = Path(source_path).expanduser().resolve()
    for filename in ('configuration_xtrimopglm.py', 'modeling_xtrimopglm.py', 'tokenization_xtrimopglm.py'):
        if not (source / filename).is_file():
            raise FileNotFoundError(f'RNAGenesis source not found: {source / filename}. Pass the local HF directory as checkpoint_path or source_path / BPAA_RNAGENESIS_SRC.')
    name = '_bpaa_rnagenesis_' + hashlib.sha256(str(source).encode()).hexdigest()[:16]
    with _IMPORT_LOCK:
        if name not in sys.modules:
            package = types.ModuleType(name)
            package.__path__ = [str(source)]
            package.__package__ = name
            sys.modules[name] = package
            try:
                importlib.import_module(name + '.modeling_xtrimopglm')
                importlib.import_module(name + '.tokenization_xtrimopglm')
            except BaseException:
                for key in list(sys.modules):
                    if key == name or key.startswith(name + '.'):
                        del sys.modules[key]
                raise
        return sys.modules[name]

class RNAGenesisModel(RNAModelBase):
    """Local RNAGenesis encoder, including its checkpoint's MLM projection."""
    supports_special_attention = True
    n_special_prefix = 0
    n_special_suffix = 0

    def __init__(self, checkpoint_path=None, source_path=None, device='auto', dtype='float32', max_tokens=None):
        checkpoint = Path(checkpoint_path or os.environ.get('BPAA_RNAGENESIS_CHECKPOINT', RNAGENESIS_ROOT_DEFAULT)).expanduser()
        if checkpoint.is_dir():
            directory, checkpoint = (checkpoint, checkpoint / 'pytorch_model.bin')
        else:
            directory = checkpoint.parent
        for path in (checkpoint, directory / 'config.json', directory / 'tokenizer.model'):
            if not path.is_file():
                raise FileNotFoundError(f'RNAGenesis artifact not found: {path}. Pass the downloaded HF directory as checkpoint_path / BPAA_RNAGENESIS_CHECKPOINT. See README.md.')
        source = Path(source_path or os.environ.get('BPAA_RNAGENESIS_SRC', directory)).expanduser()
        self._backend = _load_backend(source)
        backend = self._backend.modeling_xtrimopglm
        config = backend.xTrimoPGLMConfig(**json.loads((directory / 'config.json').read_text()))
        if config.is_causal or not config.use_pytorch_sdpa:
            raise ValueError('RNAGenesis requires the released bidirectional SDPA configuration')
        if config.num_layers < 1 or config.num_attention_heads < 1 or config.kv_channels < 1 or config.kv_channels % (4 if config.rotary_embedding_2d else 2):
            raise ValueError('RNAGenesis requires positive layers/heads and a valid RoPE head dimension')
        if max_tokens is None:
            max_tokens = config.seq_length
        if not isinstance(max_tokens, Integral) or isinstance(max_tokens, bool) or (not 1 <= max_tokens <= config.seq_length):
            raise ValueError(f'max_tokens must be an integer in 1..{config.seq_length}')
        self.max_tokens = int(max_tokens)
        if isinstance(dtype, str):
            dtypes = {'auto': torch.float32, 'float32': torch.float32, 'float16': torch.float16, 'bfloat16': torch.bfloat16}
            if dtype not in dtypes:
                raise ValueError('dtype must be float32, float16, bfloat16, auto, or a torch dtype')
            dtype = dtypes[dtype]
        if dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError('RNAGenesis requires a floating-point dtype')
        config.torch_dtype = dtype
        self._tokenizer = self._backend.tokenization_xtrimopglm.xTrimoPGLMTokenizer(str(directory / 'tokenizer.model'))
        tokens = (directory / 'tokenizer.model').read_text().splitlines()
        self._vocab = {token.strip(): index for index, token in enumerate(tokens)}
        if any((token not in self._vocab for token in [*'ACGUN', 'tMASK'])):
            raise ValueError('RNAGenesis vocabulary must contain A/C/G/U/N and the native tMASK')
        if max(self._vocab.values()) >= config.padded_vocab_size:
            raise ValueError('RNAGenesis token IDs exceed the checkpoint output vocabulary')
        self._base_token_ids = [self._vocab[base] for base in 'ACGU']
        self._mask_token_id = self._vocab['tMASK']
        self._model = backend.xTrimoPGLMModel(config)
        state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
        self._model.load_state_dict(state, strict=True)
        del state
        self._device = resolve_device(device)
        self._model = self._model.to(device=self._device, dtype=dtype).eval()
        self._checkpoint_path = str(checkpoint.resolve())
        self._config_path = str((directory / 'config.json').resolve())
        self._source_path = str(source.resolve())

    @staticmethod
    def _normalize(sequence):
        if not isinstance(sequence, str) or not sequence:
            raise ValueError('RNAGenesis expects a nonempty RNA sequence string')
        if not sequence.isascii() or not sequence.isalpha():
            raise ValueError('RNAGenesis expects nucleotide letters without whitespace, gaps or special tokens')
        return sequence.upper().replace('T', 'U')

    def _tokenize(self, sequence):
        sequence = self._normalize(sequence)
        if len(sequence) > self.max_tokens:
            raise ValueError(f'RNAGenesis input length {len(sequence)} exceeds max_tokens={self.max_tokens}; no implicit truncation.')
        tokens = [self._vocab.get(base, self._vocab['N']) for base in sequence]
        return torch.tensor([tokens], dtype=torch.long, device=self._device)

    def _forward(self, tokens, **kwargs):
        return self._model(tokens, position_ids=self._model.get_position_ids(tokens, self._device), use_cache=False, return_dict=True, **kwargs)

    def get_logits(self, sequence):
        tokens = self._tokenize(sequence)
        with torch.no_grad():
            hidden = self._forward(tokens).last_hidden_state
            logits = self._model.output_layer(hidden)
        return logits[:, 0, self._base_token_ids].detach().float().cpu().numpy()

    def get_masked_log_probs(self, sequence, mask_pos):
        tokens = self._tokenize(sequence)
        if not isinstance(mask_pos, Integral) or isinstance(mask_pos, bool) or (not 0 <= mask_pos < len(sequence)):
            raise ValueError('mask_pos must be a 0-based integer within the RNA sequence')
        tokens[0, int(mask_pos)] = self._mask_token_id
        with torch.no_grad():
            hidden = self._forward(tokens).last_hidden_state
            logits = self._model.output_layer(hidden)[int(mask_pos), 0].float()
        return logits.log_softmax(-1)[self._base_token_ids].detach().cpu().numpy()

    def get_attention(self, sequence, include_special=False):
        tokens = self._tokenize(sequence)
        attention, handles = ([None] * self.num_layers, [])

        def capture(layer):

            def hook(module, inputs):
                q, k, _, mask = inputs
                q = q.detach().permute(1, 2, 0, 3).float()
                k = k.detach().permute(1, 2, 0, 3).float()
                scores = q @ k.transpose(-1, -2) / math.sqrt(self.head_dim)
                if mask is not None:
                    scores = scores.masked_fill(mask, float('-inf')) if mask.dtype == torch.bool else scores + mask
                attention[layer] = scores.softmax(-1)[0].cpu().numpy()
            return hook
        try:
            for layer in range(self.num_layers):
                core = self._get_self_attn(layer).core_attention
                handles.append(core.register_forward_pre_hook(capture(layer)))
            with torch.no_grad():
                self._forward(tokens)
        finally:
            for handle in handles:
                handle.remove()
        if any((weights is None for weights in attention)):
            raise RuntimeError('RNAGenesis did not execute every attention layer')
        return np.stack(attention)

    def get_embeddings(self, sequence, layers=None):
        tokens = self._tokenize(sequence)
        layers = list(range(self.num_layers + 1)) if layers is None else list(layers)
        if any((not isinstance(layer, Integral) or isinstance(layer, bool) or (not 0 <= layer <= self.num_layers) for layer in layers)):
            raise ValueError(f'Embedding layers must be integers in 0..{self.num_layers}')
        if not layers:
            return {}
        with torch.no_grad():
            states = self._forward(tokens, output_hidden_states=True).hidden_states
        return {layer: states[layer][:, 0].detach().float().cpu().numpy() for layer in layers}

    @property
    def num_layers(self):
        return self._model.config.num_layers

    @property
    def num_heads(self):
        return self._model.config.num_attention_heads

    @property
    def head_dim(self):
        return self._model.config.kv_channels

    @property
    def name(self):
        return 'RNAGenesis'

    def _get_self_attn(self, layer_idx):
        return self._model.encoder.layers[layer_idx].self_attention

    @property
    def _out_proj_attr(self):
        return 'dense'
