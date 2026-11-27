"""glm2 model interface."""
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
GLM2_ROOT_DEFAULT = model_root('glm2')
GLM2_REVISION = '08754cba59a1f97d517f873fad6c672d2b1abdc7'
_IMPORT_LOCK = threading.RLock()

def _load_backend(source_path):
    """Import the unmodified upstream files under a private package name."""
    source = Path(source_path).expanduser().resolve()
    for filename in ('configuration_glm2.py', 'modeling_glm2.py', 'glm_tokenizer.py'):
        if not (source / filename).is_file():
            raise FileNotFoundError(f'gLM2 source not found: {source / filename}. See README.md. or pass source_path / BPAA_GLM2_SRC.')
    name = '_bpaa_glm2_' + hashlib.sha256(str(source).encode()).hexdigest()[:16]
    with _IMPORT_LOCK:
        if name not in sys.modules:
            package = types.ModuleType(name)
            package.__path__ = [str(source)]
            package.__package__ = name
            sys.modules[name] = package
            try:
                importlib.import_module(name + '.modeling_glm2')
                importlib.import_module(name + '.glm_tokenizer')
            except BaseException:
                for key in list(sys.modules):
                    if key == name or key.startswith(name + '.'):
                        del sys.modules[key]
                raise
        return sys.modules[name]

class GLM2Model(RNAModelBase):
    """gLM2-650M with native logits, RoPE/SDPA, and output-head ablation."""
    supports_special_attention = True
    n_special_prefix = 1
    n_special_suffix = 0

    def __init__(self, checkpoint_path=None, source_path=None, device='auto', dtype='auto', max_tokens=4096):
        from safetensors.torch import load_file
        if not isinstance(max_tokens, Integral) or isinstance(max_tokens, bool) or max_tokens < 2:
            raise ValueError('max_tokens must be an integer >=2, including the <+> prefix')
        self.max_tokens = int(max_tokens)
        checkpoint = Path(checkpoint_path or os.environ.get('BPAA_GLM2_CHECKPOINT', GLM2_ROOT_DEFAULT)).expanduser()
        if checkpoint.is_dir():
            directory, checkpoint = (checkpoint, checkpoint / 'model.safetensors')
        else:
            directory = checkpoint.parent
        for path in (checkpoint, directory / 'config.json', directory / 'tokenizer.json'):
            if not path.is_file():
                raise FileNotFoundError(f'gLM2 artifact not found: {path}. See README.md. --with-weights or pass checkpoint_path / BPAA_GLM2_CHECKPOINT. See README.md.')
        source = Path(source_path or os.environ.get('BPAA_GLM2_SRC', directory)).expanduser()
        self._backend = _load_backend(source)
        backend = self._backend.modeling_glm2
        config = backend.gLM2Config(**json.loads((directory / 'config.json').read_text()))
        if config.model_type != 'gLM2' or config.vocab_size != 37:
            raise ValueError('Expected the official gLM2 37-token mixed-modality configuration')
        if config.depth < 1 or config.heads < 1 or config.dim % config.heads or config.dim // config.heads % 2:
            raise ValueError('gLM2 requires positive layers/heads and an even RoPE head dimension')
        self._tokenizer = self._backend.glm_tokenizer.gLM2Tokenizer()
        stored_vocab = json.loads((directory / 'tokenizer.json').read_text())['model']['vocab']
        if self._tokenizer.get_vocab() != stored_vocab:
            raise ValueError('gLM2 tokenizer vocabulary differs from the official character/token IDs')
        self._model = backend.gLM2ForMaskedLM(config)
        state = load_file(str(checkpoint), device='cpu')
        self._model.load_state_dict(state, strict=True)
        del state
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
            raise ValueError('gLM2 requires a floating-point dtype')
        self._model = self._model.to(device=self._device, dtype=dtype).eval()
        self._base_token_ids = [self._tokenizer.convert_tokens_to_ids(base) for base in 'acgt']
        self._mask_token_id = self._tokenizer.mask_token_id
        self._checkpoint_path = str(checkpoint.resolve())
        self._config_path = str((directory / 'config.json').resolve())
        self._source_path = str(source.resolve())

    @staticmethod
    def _normalize(sequence):
        if not isinstance(sequence, str) or not sequence:
            raise ValueError('gLM2 expects a nonempty RNA sequence string')
        sequence = sequence.lower().replace('u', 't')
        if not sequence.isascii() or not sequence.isalpha():
            raise ValueError('gLM2 expects nucleotide letters only, without whitespace, gaps or special tokens')
        return sequence

    def _tokenize(self, sequence):
        sequence = self._normalize(sequence)
        if len(sequence) + 1 > self.max_tokens:
            raise ValueError(f'gLM2 input has {len(sequence) + 1} tokens including <+>; max_tokens is {self.max_tokens}. No implicit truncation.')
        inputs = self._tokenizer('<+>' + sequence, return_tensors='pt', add_special_tokens=False, return_token_type_ids=False)
        if inputs['input_ids'].shape[1] != len(sequence) + 1:
            raise ValueError('gLM2 tokenizer must preserve exactly one token per RNA position')
        return {key: value.to(self._device) for key, value in inputs.items()}

    def get_logits(self, sequence):
        with torch.no_grad():
            out = self._model(**self._tokenize(sequence), return_dict=True)
        return out.logits[0, 1:, self._base_token_ids].detach().float().cpu().numpy()

    def get_masked_log_probs(self, sequence, mask_pos):
        inputs = self._tokenize(sequence)
        if not isinstance(mask_pos, Integral) or isinstance(mask_pos, bool) or (not 0 <= mask_pos < len(sequence)):
            raise ValueError('mask_pos must be a 0-based integer within the RNA sequence')
        inputs['input_ids'][0, int(mask_pos) + 1] = self._mask_token_id
        with torch.no_grad():
            logits = self._model(**inputs, return_dict=True).logits[0, int(mask_pos) + 1].float()
        return logits.log_softmax(-1)[self._base_token_ids].cpu().numpy()

    def get_attention(self, sequence, include_special=False):
        inputs = self._tokenize(sequence)
        attention, handles = ([None] * self.num_layers, [])

        def capture(layer):

            def hook(module, args, output):
                qkv = output.detach()
                q = qkv[:, :, 0].transpose(1, 2).float()
                k = qkv[:, :, 1].transpose(1, 2).float()
                weights = (q @ k.transpose(-1, -2) / math.sqrt(self.head_dim)).softmax(-1)[0]
                if not include_special:
                    weights = weights[:, 1:, 1:]
                attention[layer] = weights.cpu().numpy()
            return hook
        try:
            for layer in range(self.num_layers):
                handles.append(self._get_self_attn(layer).rotary_emb.register_forward_hook(capture(layer)))
            with torch.no_grad():
                self._model.glm2(**inputs, return_dict=True)
        finally:
            for handle in handles:
                handle.remove()
        return np.stack(attention)

    def get_embeddings(self, sequence, layers=None):
        inputs = self._tokenize(sequence)
        layers = list(range(self.num_layers + 1)) if layers is None else list(layers)
        if any((not isinstance(layer, Integral) or isinstance(layer, bool) or (not 0 <= layer <= self.num_layers) for layer in layers)):
            raise ValueError(f'Embedding layers must be integers in 0..{self.num_layers}')
        if not layers:
            return {}
        with torch.no_grad():
            states = self._model.glm2(**inputs, output_hidden_states=True, return_dict=True).hidden_states if any(layers) else None
            initial = self._model.glm2.tok_embeddings(inputs['input_ids']) if 0 in layers else None
        return {layer: (initial if layer == 0 else states[layer - 1])[0, 1:].detach().float().cpu().numpy() for layer in layers}

    @property
    def num_layers(self):
        return self._model.config.depth

    @property
    def num_heads(self):
        return self._model.config.heads

    @property
    def head_dim(self):
        return self._model.config.dim // self.num_heads

    @property
    def name(self):
        return 'gLM2-650M'

    def _get_self_attn(self, layer_idx):
        return self._model.glm2.encoder.layers[layer_idx].attention

    @property
    def _out_proj_attr(self):
        return 'wo'
