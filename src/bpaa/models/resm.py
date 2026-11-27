"""resm model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
import os
from numbers import Integral
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from ._resm_backend import load_backend
from ._utils import resolve_device
from .base import RNAModelBase
RESM_ROOT_DEFAULT = model_root('resm')
RESM_SOURCE_DEFAULT = source_root('resm')
RESM_SOURCE_REVISION = '7ae3e4172d2eb8d29826d58b6d66535d16846618'
RESM_CHECKPOINT_DEFAULT = RESM_ROOT_DEFAULT / 'checkpoints/RESM-650M-KDNY.pt'
_CONFIG = dict(num_layers=33, num_attention_heads=20, embed_dim=1280, filename='RESM-650M-KDNY.pt')

class RESMModel(RNAModelBase):
    """Original 650M KDNY only, registered as ``resm``."""
    supports_special_attention = True
    n_special_prefix = n_special_suffix = 1

    def __init__(self, checkpoint_path=None, source_path=None, device='auto', max_tokens=1024, ambiguity_policy='unk'):
        if ambiguity_policy not in {'unk', 'legacy', 'error'}:
            raise ValueError("RESM ambiguity_policy must be 'unk', 'legacy', or 'error'")
        if not isinstance(max_tokens, Integral) or isinstance(max_tokens, bool) or (not 1 <= max_tokens <= 1024):
            raise ValueError('RESM max_tokens must be an integer in 1..1024')
        self.max_tokens = int(max_tokens)
        self.ambiguity_policy = ambiguity_policy
        config = _CONFIG
        checkpoint = Path(checkpoint_path or os.environ.get('BPAA_RESM_CHECKPOINT', RESM_ROOT_DEFAULT / 'checkpoints' / config['filename'])).expanduser()
        if checkpoint.is_dir():
            checkpoint = checkpoint / config['filename']
        if not checkpoint.is_file():
            raise FileNotFoundError(f'RESM checkpoint missing: {checkpoint}. See README.md.')
        source = Path(source_path or os.environ.get('BPAA_RESM_SRC', RESM_SOURCE_DEFAULT)).expanduser()
        self._backend = load_backend(source)
        self._alphabet = self._backend.protein_vocab
        self._rna_vocab = self._backend.rna_vocab
        self._base_token_ids = [self._rna_vocab.index(base) for base in 'ACGU']
        self._mask_token_id = self._alphabet.mask_idx
        cfg = SimpleNamespace(**{key: config[key] for key in ('num_layers', 'num_attention_heads', 'embed_dim')}, max_seqlen=1024)
        self._model = self._backend.ESM2(self._alphabet, cfg, token_dropout=False)
        with checkpoint.open('rb') as stream:
            is_zip = stream.read(4) == b'PK\x03\x04'
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=is_zip)
        if not isinstance(payload, dict):
            raise RuntimeError('RESM checkpoint must be a tensor state_dict')
        state = payload['state_dict'] if 'state_dict' in payload else payload
        if not isinstance(state, dict) or not state or (not all((isinstance(v, torch.Tensor) for v in state.values()))):
            raise RuntimeError('RESM checkpoint must contain a nonempty tensor state_dict')
        prefixed = [key.startswith('module.') for key in state]
        if all(prefixed):
            state = {key.removeprefix('module.'): value for key, value in state.items()}
        elif any(prefixed):
            raise RuntimeError('RESM checkpoint mixes DataParallel and unprefixed parameter names')
        embedding, decoder = ('embed_tokens.weight', 'lm_head.weight')
        if embedding not in state or decoder not in state or (not torch.equal(state[embedding], state[decoder])):
            raise RuntimeError('RESM checkpoint has missing or inconsistent tied embedding/LM weights')
        self._model.load_state_dict(state, strict=True)
        del state, payload
        self._device = resolve_device(device)
        self._model = self._model.to(self._device).eval()
        if self._model.embed_tokens.weight.data_ptr() != self._model.lm_head.weight.data_ptr():
            raise RuntimeError('RESM input embedding and LM weights are not tied')
        self._checkpoint_path = str(checkpoint.resolve())
        self._source_path = str(source.resolve())
        self._config_path = str(Path(__file__).resolve())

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
        return 'RESM-650M-KDNY'

    def _get_self_attn(self, layer_idx):
        return self._model.layers[layer_idx].self_attn

    @property
    def _out_proj_attr(self):
        return 'out_proj'

    def _normalize(self, sequence):
        if not isinstance(sequence, str) or not sequence:
            raise ValueError('RESM expects a nonempty RNA sequence string')
        if not sequence.isascii() or not sequence.isalpha():
            raise ValueError('RESM expects nucleotide letters without whitespace, gaps or special tokens')
        if len(sequence) > self.max_tokens:
            raise ValueError(f'RESM input length {len(sequence)} exceeds max_tokens={self.max_tokens}; no implicit truncation')
        normalized = sequence.upper().replace('T', 'U')
        if self.ambiguity_policy == 'error' and set(normalized) - set('ACGU'):
            raise ValueError("RESM ambiguity_policy='error' requires only ACGU")
        return normalized

    def _encode(self, sequence):
        normalized = self._normalize(sequence)
        if self.ambiguity_policy == 'legacy':
            try:
                return self._rna_vocab.encode_single_sequence(normalized)
            except IndexError as exc:
                raise ValueError("Unsupported letter in RESM legacy tokenizer; use ambiguity_policy='unk'") from exc
        return np.array([self._alphabet.bos_idx, *(self._rna_vocab.index(base) if base in 'ACGUX' else self._alphabet.unk_idx for base in normalized), self._alphabet.eos_idx], dtype=np.int64)

    def _tokenize(self, sequence):
        return torch.as_tensor(self._encode(sequence), device=self._device).unsqueeze(0)

    def get_attention(self, sequence, include_special=False):
        tokens = self._tokenize(sequence)
        with torch.no_grad():
            output = self._model(tokens, need_head_weights=True, return_contacts=False)
        attention = output['attentions'][0].detach().cpu().numpy()
        return attention if include_special else attention[..., 1:-1, 1:-1]

    def get_selected_attention(self, sequence, heads):
        """Zero-based (layer, head) pairs in the requested order, RNA only."""
        heads = list(heads)
        for layer, head in heads:
            if not isinstance(layer, Integral) or isinstance(layer, bool) or (not 0 <= layer < self.num_layers) or (not isinstance(head, Integral)) or isinstance(head, bool) or (not 0 <= head < self.num_heads):
                raise ValueError('RESM selected heads must be zero-based (layer, head) integer pairs')
        if not heads:
            self._normalize(sequence)
            return np.empty((0, len(sequence), len(sequence)), dtype=np.float32)
        attention = self.get_attention(sequence)
        return np.stack([attention[layer, head] for layer, head in heads])

    def get_logits(self, sequence):
        with torch.no_grad():
            output = self._model(self._tokenize(sequence))
        return output['logits'][0, 1:-1, :][:, self._base_token_ids].detach().cpu().numpy()

    def get_masked_log_probs(self, sequence, mask_pos):
        tokens = self._tokenize(sequence)
        if not isinstance(mask_pos, Integral) or isinstance(mask_pos, bool) or (not 0 <= mask_pos < len(sequence)):
            raise ValueError('mask_pos must be a 0-based integer within the RNA sequence')
        tokens[0, int(mask_pos) + 1] = self._mask_token_id
        with torch.no_grad():
            logits = self._model(tokens)['logits'][0, int(mask_pos) + 1]
        return logits.log_softmax(-1)[self._base_token_ids].detach().cpu().numpy()

    def _layers(self, layers):
        layers = list(range(self.num_layers + 1)) if layers is None else list(layers)
        if any((not isinstance(layer, Integral) or isinstance(layer, bool) or (not 0 <= layer <= self.num_layers) for layer in layers)):
            raise ValueError(f'RESM embedding layers must be integers in 0..{self.num_layers}')
        return layers

    def get_embeddings(self, sequence, layers=None):
        layers = self._layers(layers)
        with torch.no_grad():
            output = self._model(self._tokenize(sequence), repr_layers=layers)
        return {layer: output['representations'][layer][0, 1:-1].detach().cpu().numpy() for layer in layers}

    def get_embeddings_batch(self, sequences, layers=None):
        if not sequences:
            return []
        layers = self._layers(layers)
        encoded = [self._encode(seq) for seq in sequences]
        tokens = torch.full((len(encoded), max(map(len, encoded))), self._alphabet.pad_idx, dtype=torch.long, device=self._device)
        for index, seq in enumerate(encoded):
            tokens[index, :len(seq)] = torch.as_tensor(seq, device=self._device)
        with torch.no_grad():
            output = self._model(tokens, repr_layers=layers)
        return [{layer: output['representations'][layer][index, 1:len(seq) - 1].detach().cpu().numpy() for layer in layers} for index, seq in enumerate(encoded)]
