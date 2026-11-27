"""rnaverse model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
import hashlib
import importlib.util
import json
from numbers import Integral
import os
from pathlib import Path
import sys
import threading
import torch
from ._utils import resolve_device
from .hf import HFMaskedLMModel
RNAVERSE_ROOT_DEFAULT = model_root('rnaverse')
RNAVERSE_CHECKPOINT_DEFAULT = RNAVERSE_ROOT_DEFAULT / 'rnaverse'
RNAVERSE_SOURCE_DEFAULT = source_root('rnaverse')
RNAVERSE_REVISION = 'c349592b594954b770b6fa9fc57f6771ba97540d'
RNAVERSE_WEIGHTS_URL = 'https://ndownloader.figshare.com/files/70070067'
_IMPORT_LOCK = threading.RLock()
_VOCAB_FILES = ('seq_vocab.json', 'probe_vocab.json', 'func_vocab.json', 'rfam_map.json')

def _load_backend(source_path):
    source = Path(source_path).expanduser().resolve()
    package = source / 'rnaverse'
    required = ('__init__.py', 'modeling_rnaverse.py', 'configuration_rnaverse.py', 'tokenization_rnaverse.py', 'modeling_outputs.py', 'utils.py')
    for filename in required:
        if not (package / filename).is_file():
            raise FileNotFoundError(f'RNAverse source missing: {package / filename}. See README.md. or set source_path / BPAA_RNAVERSE_SRC. See README.md.')
    name = '_bpaa_rnaverse_' + hashlib.sha256(str(source).encode()).hexdigest()[:16]
    with _IMPORT_LOCK:
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, package / '__init__.py', submodule_search_locations=[str(package)])
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            try:
                spec.loader.exec_module(module)
            except BaseException:
                for key in list(sys.modules):
                    if key == name or key.startswith(name + '.'):
                        del sys.modules[key]
                raise
        return sys.modules[name]

def _make_model(backend, config):
    """Keep upstream forward computations and parameter names on HF 4 and 5."""
    from transformers import __version__
    native = backend.modeling_rnaverse
    if not hasattr(config, 'tie_word_embeddings'):
        config.tie_word_embeddings = True

    class Backbone(native.RNAverseModel):

        def get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
            if head_mask is None:
                return [None] * num_hidden_layers
            if head_mask.dim() == 1:
                head_mask = head_mask[None, None, :, None, None].expand(num_hidden_layers, -1, -1, -1, -1)
            elif head_mask.dim() == 2:
                head_mask = head_mask[:, None, :, None, None]
            if head_mask.dim() != 5:
                raise ValueError('RNAverse head_mask must broadcast to five dimensions')
            head_mask = head_mask.to(dtype=self.dtype)
            return head_mask.unsqueeze(-1) if is_attention_chunked else head_mask

    class MaskedLM(native.RNAverseForMaskedLM):
        _tied_weights_keys = {'lm_head.decoder.weight': 'rnaverse.embeddings.word_embeddings.weight'} if int(__version__.split('.')[0]) >= 5 else ['lm_head.decoder.weight']

        def __init__(self, cfg):
            native.RNAversePreTrainedModel.__init__(self, cfg)
            self.rnaverse = Backbone(cfg, add_pooling_layer=False)
            self.lm_head = native.RNAverseLMHead(cfg)
            if not cfg.is_seq_only_model:
                self.struct_lm_head = native.RNAverseLMStructHead(cfg)
            self.post_init()
    return MaskedLM(config)

class RNAverseModel(HFMaskedLMModel):
    """Released RNAverse, using native missing structure/function inputs."""
    supports_special_attention = True
    n_special_prefix = 1
    n_special_suffix = 0

    def __init__(self, checkpoint_path=None, source_path=None, device='auto', max_tokens=None):
        checkpoint = Path(checkpoint_path or os.environ.get('BPAA_RNAVERSE_CHECKPOINT', RNAVERSE_CHECKPOINT_DEFAULT)).expanduser()
        if checkpoint.is_dir():
            directory = checkpoint
            checkpoint = directory / 'model.safetensors'
            if not checkpoint.is_file():
                checkpoint = directory / 'pytorch_model.bin'
        else:
            directory = checkpoint.parent
        for path in (checkpoint, directory / 'config.json', *(directory / n for n in _VOCAB_FILES)):
            if not path.is_file():
                raise FileNotFoundError(f'RNAverse artifact missing: {path}. See README.md. to prepare original RNAverse (Figshare file 70070067), or pass checkpoint_path / BPAA_RNAVERSE_CHECKPOINT. See README.md.')
        source = Path(source_path or os.environ.get('BPAA_RNAVERSE_SRC', RNAVERSE_SOURCE_DEFAULT)).expanduser()
        self._backend = _load_backend(source)
        values = json.loads((directory / 'config.json').read_text())
        config = self._backend.RNAverseConfig(**values)
        if config.model_type != 'rnaverse' or config.is_seq_only_model or config.is_decoder or config.add_cross_attention or (config.position_embedding_type != 'rotary'):
            raise ValueError('RNAverse requires the released multimodal bidirectional RoPE architecture')
        if config.num_hidden_layers < 1 or config.num_attention_heads < 1 or config.hidden_size % config.num_attention_heads or config.hidden_size // config.num_attention_heads % 2:
            raise ValueError('RNAverse requires positive layers/heads and an even RoPE head dimension')
        limit = config.max_position_embeddings - 1
        if max_tokens is None:
            max_tokens = limit
        if not isinstance(max_tokens, Integral) or isinstance(max_tokens, bool) or (not 1 <= max_tokens <= limit):
            raise ValueError(f'max_tokens must be an integer in 1..{limit}')
        self.max_tokens = int(max_tokens)
        self._tokenizer = self._backend.RNAverseTokenizer(**dict(zip(('vocab_file', 'probe_vocab_file', 'func_vocab_file', 'rfam_map_file'), (str(directory / filename) for filename in _VOCAB_FILES))), struct_score_bin_num=config.struct_score_bin_num, struct_score_null_value=config.struct_score_null_value, func_token_pad_len=config.func_token_pad_len)
        vocab = self._tokenizer.get_vocab()
        if any((base not in vocab for base in ('A', 'C', 'G', 'U', 'N', 'MASK', 'CLS', 'PAD'))):
            raise ValueError('RNAverse vocabulary must contain A/C/G/U/N and native MASK/CLS/PAD')
        for key, expected in (('MASK', config.mask_token_id), ('CLS', config.cls_token_id), ('PAD', config.pad_token_id)):
            if vocab[key] != expected:
                raise ValueError(f'RNAverse {key} token ID disagrees with config.json')
        if min(vocab.values()) < 0 or max(vocab.values()) >= config.vocab_size:
            raise ValueError('RNAverse vocabulary IDs exceed the checkpoint output vocabulary')
        self._base_token_ids = [vocab[base] for base in 'ACGU']
        self._mask_token_id = vocab['MASK']
        self._model = _make_model(self._backend, config)
        if checkpoint.suffix == '.safetensors':
            from safetensors.torch import load_file
            state = load_file(str(checkpoint), device='cpu')
        else:
            state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
        word_key, decoder_key = ('rnaverse.embeddings.word_embeddings.weight', 'lm_head.decoder.weight')
        if config.tie_word_embeddings and word_key in state:
            if decoder_key in state and (not torch.equal(state[decoder_key], state[word_key])):
                raise RuntimeError('RNAverse checkpoint contains inconsistent tied embedding/MLM weights')
            state.setdefault(decoder_key, state[word_key])
        self._model.load_state_dict(state, strict=True)
        del state
        self._device = resolve_device(device)
        self._model = self._model.to(self._device).eval()
        if config.tie_word_embeddings:
            if self._model.lm_head.decoder.weight.data_ptr() != self._model.rnaverse.embeddings.word_embeddings.weight.data_ptr():
                raise RuntimeError('RNAverse MLM decoder is not tied to its input embedding')
        self._checkpoint_path = str(checkpoint.resolve())
        self._config_path = str((directory / 'config.json').resolve())
        self._source_path = str(source.resolve())

    def _normalize(self, sequence):
        if not isinstance(sequence, str) or not sequence:
            raise ValueError('RNAverse expects a nonempty RNA sequence string')
        if not sequence.isascii() or not sequence.isalpha():
            raise ValueError('RNAverse expects nucleotide letters without whitespace, gaps or special tokens')
        if len(sequence) > self.max_tokens:
            raise ValueError(f'RNAverse input length {len(sequence)} exceeds max_tokens={self.max_tokens}; no implicit truncation.')
        vocab = self._tokenizer.get_vocab()
        return ''.join((base if base in vocab else 'N' for base in sequence.upper().replace('T', 'U')))

    def _tokenize(self, sequence):
        inputs = self._tokenizer([{'seq': self._normalize(sequence)}], return_tensors='pt')
        return {key: value.to(self._device) for key, value in inputs.items()}

    def get_masked_log_probs(self, sequence, mask_pos):
        if not isinstance(mask_pos, Integral) or isinstance(mask_pos, bool) or (not 0 <= mask_pos < len(sequence)):
            raise ValueError('mask_pos must be a 0-based integer within the RNA sequence')
        return super().get_masked_log_probs(sequence, int(mask_pos))

    def _layers(self, layers):
        layers = list(range(self.num_layers + 1)) if layers is None else list(layers)
        if any((not isinstance(layer, Integral) or isinstance(layer, bool) or (not 0 <= layer <= self.num_layers) for layer in layers)):
            raise ValueError(f'Embedding layers must be integers in 0..{self.num_layers}')
        return layers

    def get_embeddings(self, sequence, layers=None):
        return super().get_embeddings(sequence, layers=self._layers(layers))

    def get_embeddings_batch(self, sequences, layers=None):
        if not sequences:
            return []
        layers = self._layers(layers)
        normalized = [self._normalize(sequence) for sequence in sequences]
        inputs = self._tokenizer([{'seq': seq} for seq in normalized], padding=True, return_tensors='pt')
        inputs = {key: value.to(self._device) for key, value in inputs.items()}
        with torch.no_grad():
            out = self._model(**inputs, output_hidden_states=True)
        return [{layer: out.hidden_states[layer][i, 1:len(seq) + 1].detach().cpu().numpy() for layer in layers} for i, seq in enumerate(normalized)]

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
        return 'RNAverse'

    def _get_self_attn(self, layer_idx):
        return self._model.rnaverse.encoder.layer[layer_idx].attention

    @property
    def _out_proj_attr(self):
        return 'output.dense'
