"""ribospan model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
import ast
import hashlib
import importlib
import importlib.util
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
from ._utils import resolve_device
from .hf import HFMaskedLMModel, PaddedBatchEmbeddings
RIBOSPAN_ROOT_DEFAULT = model_root('ribospan')
RIBOSPAN_SOURCE_DEFAULT = source_root('ribospan')
RIBOSPAN_CHECKPOINT_DEFAULT = RIBOSPAN_ROOT_DEFAULT / 'RIBOSPAN-1K-15'
RIBOSPAN_SOURCE_REVISION = '82d820154189b842d289e31c8dedf9b683aeb6ff'
RIBOSPAN_HF_REPO = 'SII-GAIR-NLP/RIBOSPAN-1K-15'
RIBOSPAN_HF_REVISION = 'b6433da12ff39b23a5015a292a237845dfe758de'
_IMPORT_LOCK = threading.RLock()

def _load_backend(source_path):
    source = Path(source_path).expanduser().resolve() / 'ribospan'
    for filename in ('__init__.py', 'configuration.py', 'modeling.py', 'tokenization.py', 'vocab.txt'):
        if not (source / filename).is_file():
            raise FileNotFoundError(f'RiboSpan source missing: {source / filename}. See README.md.')
    name = '_bpaa_ribospan_' + hashlib.sha256(str(source).encode()).hexdigest()[:16]
    with _IMPORT_LOCK:
        if name not in sys.modules:
            package = types.ModuleType(name)
            package.__path__ = [str(source)]
            package.__package__ = name
            sys.modules[name] = package
            try:
                cfg = importlib.import_module(name + '.configuration')
                filename = source / 'modeling.py'
                spec = importlib.util.spec_from_file_location(name + '.modeling', filename)
                module = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = module
                import transformers.pytorch_utils as utilities
                tree = ast.parse(filename.read_text(), filename=str(filename))
                transformed = []
                for node in tree.body:
                    if isinstance(node, ast.ImportFrom) and node.module == 'transformers.pytorch_utils':
                        missing = [alias for alias in node.names if not hasattr(utilities, alias.name)]
                        assert all((alias.name in ('find_pruneable_heads_and_indices', 'prune_linear_layer') for alias in missing))
                        node.names = [alias for alias in node.names if hasattr(utilities, alias.name)]
                        if node.names:
                            transformed.append(node)
                        if missing:
                            transformed.append(ast.ImportFrom(module='bpaa.models._ribospan_compat', names=missing, level=0))
                    else:
                        transformed.append(node)
                tree.body = transformed
                exec(compile(ast.fix_missing_locations(tree), str(filename), 'exec'), module.__dict__)
                tokenizer = importlib.import_module(name + '.tokenization')
                package.modeling = module
                package.RiboSpanConfig = cfg.RiboSpanConfig
                package.RiboSpanTokenizer = tokenizer.RiboSpanTokenizer
            except BaseException:
                for key in list(sys.modules):
                    if key == name or key.startswith(name + '.'):
                        del sys.modules[key]
                raise
        return sys.modules[name]

def _prepare_config(config):
    for name, value in dict(is_decoder=False, add_cross_attention=False, is_encoder_decoder=False, chunk_size_feed_forward=0, output_attentions=False, output_hidden_states=False, return_dict=True, tie_word_embeddings=True).items():
        if not hasattr(config, name):
            setattr(config, name, value)
    return config

def _make_model(backend, config):
    from transformers import __version__
    native = backend.modeling
    _prepare_config(config)

    class Backbone(native.RiboSpanModel):

        def get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
            if head_mask is None:
                return [None] * num_hidden_layers
            if head_mask.dim() == 1:
                head_mask = head_mask[None, None, :, None, None].expand(num_hidden_layers, -1, -1, -1, -1)
            elif head_mask.dim() == 2:
                head_mask = head_mask[:, None, :, None, None]
            if head_mask.dim() != 5:
                raise ValueError('RiboSpan head mask must broadcast to five dimensions')
            head_mask = head_mask.to(dtype=self.dtype)
            return head_mask.unsqueeze(-1) if is_attention_chunked else head_mask

    class MaskedLM(native.RiboSpanForMaskedLM):
        _tied_weights_keys = {'cls.predictions.decoder.weight': 'ribospan.embeddings.word_embeddings.weight', 'cls.predictions.decoder.bias': 'cls.predictions.bias'} if int(__version__.split('.')[0]) >= 5 else ['cls.predictions.decoder']

        def __init__(self, cfg):
            native.RiboSpanPreTrainedModel.__init__(self, cfg)
            self.ribospan = Backbone(cfg, add_pooling_layer=False)
            self.cls = native.RiboSpanOnlyMLMHead(cfg)
            self.post_init()
    return MaskedLM(config)

class RiboSpanModel(PaddedBatchEmbeddings, HFMaskedLMModel):
    """Strict local original pretrained RiboSpan with A/C/G/U RNA-only readouts."""
    supports_special_attention = True
    n_special_prefix = n_special_suffix = 1

    def __init__(self, checkpoint_path=None, source_path=None, device='auto', max_tokens=None):
        checkpoint = Path(checkpoint_path or os.environ.get('BPAA_RIBOSPAN_CHECKPOINT', RIBOSPAN_CHECKPOINT_DEFAULT)).expanduser()
        if checkpoint.is_dir():
            checkpoint = checkpoint / 'pytorch_model.bin'
        directory = checkpoint.parent
        for path in (checkpoint, directory / 'config.json'):
            if not path.is_file():
                raise FileNotFoundError(f'RiboSpan artifact missing: {path}. See README.md.')
        source = Path(source_path or os.environ.get('BPAA_RIBOSPAN_SRC', RIBOSPAN_SOURCE_DEFAULT)).expanduser()
        self._backend = _load_backend(source)
        config = _prepare_config(self._backend.RiboSpanConfig(**json.loads((directory / 'config.json').read_text())))
        if config.model_type != 'ribospan' or config.is_decoder or config.add_cross_attention or (config.position_embedding_type != 'rope') or (config.hidden_act != 'swiglu') or (config.normalization_type != 'LayerNorm') or (config.rope_scaling is not None):
            raise ValueError('RiboSpan requires the original bidirectional LayerNorm/RoPE/SwiGLU architecture without positional extension')
        if config.num_hidden_layers < 1 or config.num_attention_heads < 1 or config.hidden_size % config.num_attention_heads or config.hidden_size // config.num_attention_heads % 2:
            raise ValueError('RiboSpan requires positive layers/heads and an even head dimension')
        limit = config.max_position_embeddings - 2
        if max_tokens is None:
            max_tokens = limit
        if not isinstance(max_tokens, Integral) or isinstance(max_tokens, bool) or (not 1 <= max_tokens <= limit):
            raise ValueError(f'max_tokens must be an integer in 1..{limit}')
        self.max_tokens = int(max_tokens)
        self._tokenizer = self._backend.RiboSpanTokenizer(str(source / 'ribospan/vocab.txt'))
        vocab = self._tokenizer.get_vocab()
        self._base_token_ids = [vocab[base] for base in 'ACGT']
        self._mask_token_id = vocab['[MASK]']
        if self._base_token_ids != [5, 7, 6, 8] or self._mask_token_id != 1 or vocab['[PAD]'] != config.pad_token_id:
            raise ValueError('RiboSpan original vocabulary/config mismatch')
        self._model = _make_model(self._backend, config)
        state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
        aliases = [('cls.predictions.decoder.bias', 'cls.predictions.bias')]
        if config.tie_word_embeddings:
            aliases.append(('cls.predictions.decoder.weight', 'ribospan.embeddings.word_embeddings.weight'))
        for target, origin in aliases:
            if origin in state:
                if target in state and (not torch.equal(state[target], state[origin])):
                    raise RuntimeError(f'RiboSpan checkpoint has inconsistent tied tensors: {target}')
                state.setdefault(target, state[origin])
        self._model.load_state_dict(state, strict=True)
        del state
        self._device = resolve_device(device)
        self._model = self._model.to(device=self._device, dtype=torch.float32).eval()
        self._checkpoint_path = str(checkpoint.resolve())
        self._config_path = str((directory / 'config.json').resolve())
        self._source_path = str(source.resolve())
        if config.tie_word_embeddings and self._model.cls.predictions.decoder.weight.data_ptr() != self._model.ribospan.embeddings.word_embeddings.weight.data_ptr():
            raise RuntimeError('RiboSpan input/MLM weight tying was lost')

    def _normalize(self, sequence):
        if not isinstance(sequence, str) or not sequence or (not sequence.isascii()) or (not sequence.isalpha()):
            raise ValueError('RiboSpan expects nonempty nucleotide letters without whitespace, gaps or special tokens')
        if len(sequence) > self.max_tokens:
            raise ValueError(f'RiboSpan input length {len(sequence)} exceeds max_tokens={self.max_tokens}; no implicit truncation')
        return ''.join((base if base in 'ACGTN' else 'N' for base in sequence.upper().replace('U', 'T')))

    def get_masked_log_probs(self, sequence, mask_pos):
        if not isinstance(mask_pos, Integral) or isinstance(mask_pos, bool) or (not 0 <= mask_pos < len(sequence)):
            raise ValueError('mask_pos must be a 0-based integer within the RNA sequence')
        return super().get_masked_log_probs(sequence, int(mask_pos))

    def _layers(self, layers):
        layers = list(range(self.num_layers + 1)) if layers is None else list(layers)
        if any((not isinstance(l, Integral) or isinstance(l, bool) or (not 0 <= l <= self.num_layers) for l in layers)):
            raise ValueError(f'Embedding layers must be integers in 0..{self.num_layers}')
        return layers

    def get_embeddings(self, sequence, layers=None):
        return super().get_embeddings(sequence, self._layers(layers))

    def get_embeddings_batch(self, sequences, layers=None):
        return super().get_embeddings_batch(sequences, self._layers(layers)) if sequences else []

    def _capture_attention(self, sequence, coordinates=None, include_special=False):
        inputs = self._tokenize(sequence)
        wanted = {}
        if coordinates is not None:
            for index, (layer, head) in enumerate(coordinates):
                if not 0 <= layer < self.num_layers or not 0 <= head < self.num_heads:
                    raise ValueError('Attention coordinates are zero-based layer/head indices')
                wanted.setdefault(layer, []).append((index, head))
        saved, handles = ({}, [])

        def capture(layer):

            def hook(module, args, kwargs):
                hidden = args[0] if args else kwargs['hidden_states']
                mask = kwargs.get('attention_mask', args[1] if len(args) > 1 else None)
                rotary = kwargs.get('rotary_pos_emb', args[7] if len(args) > 7 else None)
                query = module.transpose_for_scores(module.query(hidden))
                key = module.transpose_for_scores(module.key(hidden))
                if rotary is not None:
                    cos, sin = rotary
                    query = self._backend.modeling.apply_rotary_pos_emb(query.permute(2, 0, 1, 3).contiguous(), cos, sin).permute(1, 2, 0, 3).contiguous()
                    key = self._backend.modeling.apply_rotary_pos_emb(key.permute(2, 0, 1, 3).contiguous(), cos, sin).permute(1, 2, 0, 3).contiguous()
                score = query @ key.transpose(-1, -2) * (1.0 / math.sqrt(module.attention_head_size) / module.temperature)
                if mask is not None:
                    score = score + mask.to(score.dtype)
                probs = score.softmax(-1)
                if mask is not None:
                    probs = probs.masked_fill(mask < -1e-05, 0.0)
                head_mask = kwargs.get('head_mask', args[2] if len(args) > 2 else None)
                if head_mask is not None:
                    probs = probs * head_mask
                if coordinates is None:
                    saved[layer] = probs[0].detach().cpu().numpy()
                else:
                    for index, head in wanted[layer]:
                        saved[index] = probs[0, head].detach().cpu().numpy()
            return hook
        try:
            for layer in range(self.num_layers) if coordinates is None else wanted:
                handles.append(self._get_self_attn(layer).self.register_forward_pre_hook(capture(layer), with_kwargs=True))
            with torch.no_grad():
                self._model(**inputs)
        finally:
            for handle in handles:
                handle.remove()
        count = self.num_layers if coordinates is None else len(coordinates)
        if len(saved) != count:
            raise RuntimeError('RiboSpan did not execute every requested attention block')
        result = np.stack([saved[i] for i in range(count)])
        return result if include_special else result[..., 1:len(sequence) + 1, 1:len(sequence) + 1]

    def get_attention(self, sequence, include_special=False):
        return self._capture_attention(sequence, include_special=include_special)

    def get_selected_attention(self, sequence, coordinates):
        """Same native capture, copying only the supplied zero-based (layer, head) coordinates."""
        return self._capture_attention(sequence, coordinates=list(coordinates))

    @property
    def num_layers(self):
        return self._model.config.num_hidden_layers

    @property
    def num_heads(self):
        return self._model.config.num_attention_heads

    @property
    def head_dim(self):
        return self._model.config.hidden_size // self.num_heads

    @property
    def name(self):
        return 'RiboSpan'

    def _get_self_attn(self, layer_idx):
        return self._model.ribospan.encoder.layer[layer_idx].attention

    @property
    def _out_proj_attr(self):
        return 'output.dense'
