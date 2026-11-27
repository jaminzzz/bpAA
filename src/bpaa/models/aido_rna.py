# Copyright 2024 Google AI / HuggingFace and NVIDIA Corporation.
# SPDX-License-Identifier: Apache-2.0
# Adapted from GenBio ModelGenerator RNABert; see THIRD_PARTY_NOTICES.md.
"""aido rna model interface."""
from __future__ import annotations
from bpaa.paths import model_root, source_root, configured_path, project_root
import json
import math
import operator
import os
from pathlib import Path
from types import SimpleNamespace
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from .hf import HFMaskedLMModel, PaddedBatchEmbeddings
AIDO_RNA_REPO = 'genbio-ai/GB.RNA-1.6B'
AIDO_RNA_REVISION = 'cea90e53284c2a8b77c66528303d04a784b9c67b'
_VOCAB = ('[PAD]', '[MASK]', '[CLS]', '[SEP]', '[UNK]', 'A', 'G', 'C', 'T', 'U', 'N', '[BOS]', '[EOS]', '[UNUSED1]', '[UNUSED2]', '[UNUSED3]')

def _config(data):
    defaults = dict(model_type='rnabert', vocab_size=16, hidden_size=2048, num_hidden_layers=32, num_attention_heads=32, intermediate_size=5440, hidden_act='swiglu', normalization_type='LayerNorm', layer_norm_eps=1e-05, position_embedding_type='rope', rotary_percent=1.0, pad_token_id=0, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0, add_linear_bias=True, tie_word_embeddings=True, max_position_embeddings=1024, is_decoder=False, add_cross_attention=False, seq_len_interpolation_factor=None)
    cfg = SimpleNamespace(**defaults | data)
    for field, value in (('model_type', 'rnabert'), ('vocab_size', 16), ('hidden_act', 'swiglu'), ('normalization_type', 'LayerNorm'), ('position_embedding_type', 'rope'), ('rotary_percent', 1.0), ('pad_token_id', 0), ('is_decoder', False), ('add_cross_attention', False), ('seq_len_interpolation_factor', None)):
        if getattr(cfg, field) != value:
            raise ValueError(f'Unsupported AIDO.RNA config: {field}={getattr(cfg, field)!r}')
    for field in ('hidden_size', 'num_hidden_layers', 'num_attention_heads', 'intermediate_size'):
        value = getattr(cfg, field)
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f'AIDO.RNA {field} must be a positive integer')
    if cfg.hidden_size % cfg.num_attention_heads or cfg.hidden_size // cfg.num_attention_heads % 2:
        raise ValueError('AIDO.RNA requires an even head dimension dividing hidden_size')
    if not isinstance(cfg.max_position_embeddings, int) or cfg.max_position_embeddings <= 2:
        raise ValueError('AIDO.RNA max_position_embeddings must be greater than 2')
    return cfg

class _AIDOTokenizer:
    """Single-nucleotide tokenizer with the official v2 [CLS] ... [SEP] layout."""
    pad_token_id, mask_token_id, cls_token_id, sep_token_id, unk_token_id = range(5)
    eos_token_id = 12

    def get_vocab(self):
        return dict(zip(_VOCAB, range(len(_VOCAB))))

    def convert_tokens_to_ids(self, token):
        return self.get_vocab().get(token, self.unk_token_id)
    token_to_id = convert_tokens_to_ids

    def __call__(self, sequences, return_tensors='pt', padding=False):
        if return_tensors != 'pt':
            raise ValueError('AIDO.RNA tokenizer returns PyTorch tensors only')
        if isinstance(sequences, str):
            sequences = [sequences]
        vocab = self.get_vocab()
        rows = [[self.cls_token_id] + [vocab.get(b, self.unk_token_id) for b in seq] + [self.sep_token_id] for seq in sequences]
        width = max(map(len, rows), default=0)
        if not padding and any((len(row) != width for row in rows)):
            raise ValueError('Mixed-length AIDO.RNA batches require padding=True')
        ids = torch.full((len(rows), width), self.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for idx, row in enumerate(rows):
            ids[idx, :len(row)] = torch.tensor(row, dtype=torch.long)
            mask[idx, :len(row)] = 1
        return {'input_ids': ids, 'attention_mask': mask}

class _RotaryEmbedding(nn.Module):

    def __init__(self, head_dim):
        super().__init__()
        self.head_dim = head_dim

    def forward(self, length, device):
        inv_freq = 1.0 / 10000 ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim)
        freqs = torch.outer(torch.arange(length, device=device, dtype=torch.float32), inv_freq)
        return torch.cat((freqs, freqs), dim=-1)[None, None, :, :]

def _apply_rope(x, freqs):
    first, second = x.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    return x * freqs.cos().to(x.dtype) + rotated * freqs.sin().to(x.dtype)

class _SelfAttention(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.num_attention_heads = cfg.num_attention_heads
        self.attention_head_size = cfg.hidden_size // cfg.num_attention_heads
        self.query = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=cfg.add_linear_bias)
        self.key = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=cfg.add_linear_bias)
        self.value = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=cfg.add_linear_bias)
        self.dropout = nn.Dropout(cfg.attention_probs_dropout_prob)

    def forward(self, x, mask, freqs, output_attentions=False):
        batch, length, width = x.shape

        def split(projection):
            return projection(x).view(batch, length, self.num_attention_heads, self.attention_head_size).permute(0, 2, 1, 3)
        q, k, v = (split(self.query), split(self.key), split(self.value))
        q, k = (_apply_rope(q, freqs), _apply_rope(k, freqs))
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.attention_head_size)
        scores = scores + mask.to(scores.dtype)
        attention = F.softmax(scores, dim=-1).masked_fill(mask < -1e-05, 0.0)
        attention = self.dropout(attention)
        context = (attention @ v).permute(0, 2, 1, 3).contiguous().view(batch, length, width)
        return (context, attention if output_attentions else None)

class _SelfOutput(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.dense = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=cfg.add_linear_bias)
        self.dropout = nn.Dropout(cfg.hidden_dropout_prob)

    def forward(self, x, residual):
        return residual + self.dropout(self.dense(x))

class _Attention(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.ln = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.self = _SelfAttention(cfg)
        self.output = _SelfOutput(cfg)

    def forward(self, x, mask, freqs, output_attentions=False):
        context, attention = self.self(self.ln(x), mask, freqs, output_attentions)
        return (self.output(context, x), attention)

class _MLP(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=cfg.add_linear_bias)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=cfg.add_linear_bias)
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=cfg.add_linear_bias)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

class _Layer(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.attention = _Attention(cfg)
        self.ln = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.mlp = _MLP(cfg)
        self.output = nn.Dropout(cfg.hidden_dropout_prob)

    def forward(self, x, mask, freqs, output_attentions=False):
        x, attention = self.attention(x, mask, freqs, output_attentions)
        return (x + self.output(self.mlp(self.ln(x))), attention)

class _Encoder(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.layer = nn.ModuleList([_Layer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.ln = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)

    def forward(self, x, mask, freqs, output_attentions=False, output_hidden_states=False):
        hidden, attentions = ([], [])
        for layer in self.layer:
            if output_hidden_states:
                hidden.append(x)
            x, attention = layer(x, mask, freqs, output_attentions)
            if output_attentions:
                attentions.append(attention)
        x = self.ln(x)
        if output_hidden_states:
            hidden.append(x)
        return SimpleNamespace(last_hidden_state=x, hidden_states=tuple(hidden) or None, attentions=tuple(attentions) or None)

class _Embeddings(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.word_embeddings = nn.Embedding(cfg.vocab_size, cfg.hidden_size, padding_idx=cfg.pad_token_id)
        self.dropout = nn.Dropout(cfg.hidden_dropout_prob)

    def forward(self, input_ids):
        return self.dropout(self.word_embeddings(input_ids))

class _RNABert(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.embeddings = _Embeddings(cfg)
        self.encoder = _Encoder(cfg)
        self.rotary_pos_emb = _RotaryEmbedding(cfg.hidden_size // cfg.num_attention_heads)

    def forward(self, input_ids, attention_mask=None, **kwargs):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        mask = attention_mask[:, None, :, None] * attention_mask[:, None, None, :] < 0.5
        mask = mask * torch.finfo(torch.float32).min
        freqs = self.rotary_pos_emb(input_ids.shape[1], input_ids.device)
        return self.encoder(self.embeddings(input_ids), mask, freqs, **kwargs)

class _PredictionTransform(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.dense = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.LayerNorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)

    def forward(self, x):
        return self.LayerNorm(F.gelu(self.dense(x)))

class _PredictionHead(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.transform = _PredictionTransform(cfg)
        self.decoder = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.bias = nn.Parameter(torch.zeros(cfg.vocab_size))
        self.decoder.bias = self.bias

    def forward(self, x):
        return self.decoder(self.transform(x))

class _MLMHead(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.predictions = _PredictionHead(cfg)

    def forward(self, x):
        return self.predictions(x)

class _RNABertForMaskedLM(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.bert = _RNABert(cfg)
        self.cls = _MLMHead(cfg)
        if cfg.tie_word_embeddings:
            self.cls.predictions.decoder.weight = self.bert.embeddings.word_embeddings.weight

    def forward(self, input_ids, attention_mask=None, output_attentions=False, output_hidden_states=False):
        out = self.bert(input_ids, attention_mask, output_attentions=output_attentions, output_hidden_states=output_hidden_states)
        return SimpleNamespace(logits=self.cls(out.last_hidden_state).float(), hidden_states=tuple((x.float() for x in out.hidden_states)) if out.hidden_states is not None else None, attentions=tuple((x.float() for x in out.attentions)) if out.attentions is not None else None)

def _checkpoint_dir(model_name, checkpoint_path, revision, cache_dir, local_files_only):
    if checkpoint_path is not None:
        directory = Path(checkpoint_path).expanduser()
        if not directory.is_dir():
            raise FileNotFoundError(f'AIDO.RNA checkpoint directory not found: {directory}')
        return directory
    if Path(model_name).expanduser().is_dir():
        return Path(model_name).expanduser()
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    if model_name == 'genbio-ai/AIDO.RNA-1.6B':
        model_name = AIDO_RNA_REPO
    if revision is None and model_name == AIDO_RNA_REPO:
        revision = AIDO_RNA_REVISION
    options = dict(repo_id=model_name, revision=revision, cache_dir=cache_dir, endpoint=os.environ.get('HF_ENDPOINT', 'https://huggingface.co'))
    if local_files_only is None:
        try:
            cached = Path(snapshot_download(**options, local_files_only=True))
            if (cached / 'config.json').is_file():
                _checkpoint_files(cached)
                return cached
        except (LocalEntryNotFoundError, FileNotFoundError):
            pass
    if local_files_only is not None:
        options['local_files_only'] = local_files_only
    directory = Path(snapshot_download(**options, allow_patterns=['config.json', '*.safetensors', '*.index.json']))
    if not list(directory.glob('*.safetensors')):
        directory = Path(snapshot_download(**options, allow_patterns=['config.json', 'pytorch_model*.bin', '*.index.json']))
    return directory

def _checkpoint_files(directory):
    for name in ('model.safetensors.index.json', 'pytorch_model.bin.index.json'):
        index = directory / name
        if index.is_file():
            with index.open() as fh:
                filenames = sorted(set(json.load(fh)['weight_map'].values()))
            safe = [str(Path(name).with_suffix('.safetensors')) for name in filenames]
            if all(((directory / name).is_file() for name in safe)):
                filenames = safe
            if any((Path(name).name != name for name in filenames)):
                raise ValueError('AIDO.RNA shard names must be filenames within the checkpoint directory')
            files = [directory / name for name in filenames]
            missing = [str(path) for path in files if not path.is_file()]
            if missing:
                raise FileNotFoundError(f'Missing AIDO.RNA checkpoint shards: {missing}')
            if files:
                return files
    files = sorted(directory.glob('pytorch_model*.safetensors'))
    if (directory / 'model.safetensors').is_file():
        files = [directory / 'model.safetensors']
    if not files:
        files = sorted(directory.glob('pytorch_model*.bin'))
    if not files:
        raise FileNotFoundError(f'No AIDO.RNA weights found in {directory}')
    return files

def _load_checkpoint(directory, cfg):
    with torch.device('meta'):
        model = _RNABertForMaskedLM(cfg)
    expected = set(model.state_dict())
    loaded = set()
    for path in _checkpoint_files(directory):
        if path.suffix == '.safetensors':
            from safetensors.torch import load_file
            state = load_file(str(path), device='cpu')
        else:
            state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        state.pop('bert.rotary_pos_emb.inv_freq', None)
        unexpected = set(state) - expected
        if unexpected:
            raise RuntimeError(f'Unexpected AIDO.RNA checkpoint keys: {sorted(unexpected)[:8]}')
        if loaded & set(state):
            raise RuntimeError('Duplicate AIDO.RNA parameters across checkpoint shards')
        model.load_state_dict(state, strict=False, assign=True)
        loaded.update(state)
        del state
    embeddings = model.bert.embeddings.word_embeddings
    head = model.cls.predictions
    if cfg.tie_word_embeddings:
        weight_keys = {'bert.embeddings.word_embeddings.weight', 'cls.predictions.decoder.weight'}
        if weight_keys <= loaded and (not torch.equal(embeddings.weight, head.decoder.weight)):
            raise RuntimeError('AIDO.RNA config ties embeddings, but checkpoint decoder weights differ')
        if weight_keys & loaded:
            weight = embeddings.weight if 'bert.embeddings.word_embeddings.weight' in loaded else head.decoder.weight
            embeddings.weight = head.decoder.weight = weight
            loaded.update(weight_keys)
    bias_keys = {'cls.predictions.bias', 'cls.predictions.decoder.bias'}
    if bias_keys <= loaded and (not torch.equal(head.bias, head.decoder.bias)):
        raise RuntimeError('AIDO.RNA checkpoint contains inconsistent decoder bias aliases')
    if bias_keys & loaded:
        bias = head.bias if 'cls.predictions.bias' in loaded else head.decoder.bias
        head.bias = head.decoder.bias = bias
        loaded.update(bias_keys)
    missing = expected - loaded
    if missing:
        raise RuntimeError(f'Missing AIDO.RNA checkpoint parameters: {sorted(missing)[:8]}')
    return model

class AIDORNAModel(PaddedBatchEmbeddings, HFMaskedLMModel):
    """Unified AIDO.RNA / GB.RNA interface over a local or Hub checkpoint."""
    supports_special_attention = True
    n_special_prefix = 1
    n_special_suffix = 1

    def __init__(self, model_name=AIDO_RNA_REPO, device='auto', checkpoint_path=None, dtype='float32', revision=None, cache_dir=None, local_files_only=None):
        dtype = {'float32': torch.float32, 'float16': torch.float16, 'bfloat16': torch.bfloat16}.get(dtype, dtype)
        if dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError('AIDO.RNA dtype must be float32, float16, or bfloat16')
        directory = _checkpoint_dir(model_name, checkpoint_path, revision, cache_dir, local_files_only)
        with (directory / 'config.json').open() as fh:
            cfg = _config(json.load(fh))
        cfg._name_or_path = str(directory)
        cfg._commit_hash = directory.name if directory.parent.name == 'snapshots' else None
        self._tokenizer = _AIDOTokenizer()
        self._base_token_ids = [self._tokenizer.token_to_id(b) for b in 'ACGT']
        self._mask_token_id = self._tokenizer.mask_token_id
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self._device = torch.device(device)
        self._model = _load_checkpoint(directory, cfg).to(device=self._device, dtype=dtype).eval()

    def _normalize(self, sequence):
        if not isinstance(sequence, str):
            raise TypeError('AIDO.RNA sequence must be a string')
        if not sequence:
            raise ValueError('AIDO.RNA sequence must not be empty')
        seq = sequence.upper().replace('U', 'T')
        invalid = sorted(set(seq) - set('ACGTNX'))
        if invalid:
            raise ValueError(f'Invalid sequence characters for AIDO.RNA: {invalid}')
        limit = self._model.config.max_position_embeddings - 2
        if len(seq) > limit:
            raise ValueError(f"Sequence of {len(seq)} nt is over AIDO.RNA's limit of {limit} nt ({limit + 2} tokens incl. [CLS]/[SEP])")
        return seq

    def get_masked_log_probs(self, sequence, mask_pos):
        try:
            mask_pos = operator.index(mask_pos)
        except TypeError:
            raise ValueError(f'mask_pos must be an integer position: {mask_pos!r}') from None
        if not 0 <= mask_pos < len(sequence):
            raise ValueError(f'mask_pos must be a 0-based position within the sequence: {mask_pos!r}')
        return super().get_masked_log_probs(sequence, mask_pos)

    def get_attention(self, sequence, include_special=False):
        inputs = self._tokenize(sequence)
        with torch.no_grad():
            out = self._model(**inputs, output_attentions=True)
        attention = np.stack([layer[0].detach().cpu().numpy() for layer in out.attentions])
        if include_special:
            return attention
        return attention[:, :, 1:len(sequence) + 1, 1:len(sequence) + 1]

    def get_embeddings_batch(self, sequences, layers=None):
        sequences = list(sequences)
        if not sequences:
            return []
        return super().get_embeddings_batch(sequences, layers=layers)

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
        return 'AIDO.RNA'

    def _get_self_attn(self, layer_idx):
        return self._model.bert.encoder.layer[layer_idx].attention

    @property
    def _out_proj_attr(self):
        return 'output.dense'
