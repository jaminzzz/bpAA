"""nucleicbert model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
import contextlib
import os
import sys
import numpy as np
import torch
from .base import RNAModelBase
from ._utils import normalize_rna, registered_hooks, resolve_device

class NucleicBERTModel(RNAModelBase):
    """NucleicBERT (404M) wrapper implementing the unified interface."""
    _MODELS_DIR = str(source_root('nucleicbert'))
    _CKPT_CANDIDATES = ('pretrained.pt', 'pretrained.pt?download=1', 'weights/pretrained.pt')
    supports_special_attention = True
    n_special_prefix = 1
    n_special_suffix = 1

    def __init__(self, checkpoint_path=None, repo_root=None, device='auto', pad_to_max=True, model_config=None):
        repo_root = repo_root or self._MODELS_DIR
        if not os.path.isdir(repo_root):
            raise FileNotFoundError(f'NucleicBERT repo not found: {repo_root}')
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from nucleicbert.models.bert import BERT, NB_CONFIG
        from transformers import PreTrainedTokenizerFast
        checkpoint_path = checkpoint_path or self._resolve_checkpoint(repo_root)
        tokenizer_file = os.path.join(repo_root, 'nucleicbert', 'tokenizers', 'noncoding_seqs.json')
        if not os.path.isfile(tokenizer_file):
            raise FileNotFoundError(f'NucleicBERT tokenizer not found: {tokenizer_file}')
        self._tokenizer = PreTrainedTokenizerFast(tokenizer_file=tokenizer_file)
        vocab = self._tokenizer.get_vocab()
        config = dict(NB_CONFIG if model_config is None else model_config)
        self._model = BERT(**config)
        self._model.load_state_dict(self._load_state_dict(checkpoint_path))
        self._device = resolve_device(device)
        self._model = self._model.to(self._device).eval()
        self._base_token_ids = [vocab['a'], vocab['c'], vocab['g'], vocab['u']]
        self._cls_token_id = vocab['[CLS]']
        self._sep_token_id = vocab['[SEP]']
        self._pad_token_id = vocab['[PAD]']
        self._mask_token_id = vocab['[MASK]']
        self._max_length = int(config['max_length'])
        self._pad_to_max = bool(pad_to_max)
        self._checkpoint_path = checkpoint_path

    @classmethod
    def _resolve_checkpoint(cls, repo_root):
        for name in cls._CKPT_CANDIDATES:
            path = os.path.join(repo_root, name)
            if os.path.isfile(path):
                return path
        raise FileNotFoundError('NucleicBERT checkpoint not found; looked for ' + ', '.join((repr(n) for n in cls._CKPT_CANDIDATES)) + f' under {repo_root}. Download it from https://doi.org/10.5281/zenodo.16989562')

    @staticmethod
    def _load_state_dict(checkpoint_path):
        """Load a released checkpoint into a plain ``BERT`` state dict."""
        try:
            obj = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        except Exception:
            obj = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        if isinstance(obj, dict) and 'state_dict' in obj:
            obj = obj['state_dict']
        if not isinstance(obj, dict):
            raise ValueError(f'{checkpoint_path} did not contain a state dict (got {type(obj).__name__})')
        for prefix in ('model.', 'bert.', 'module.'):
            if all((k.startswith(prefix) for k in obj)):
                obj = {k[len(prefix):]: v for k, v in obj.items()}
                break
        return obj

    @property
    def num_layers(self):
        return self._model.encoder.num_hidden_layers

    @property
    def num_heads(self):
        return self._model.encoder.num_attention_heads

    @property
    def head_dim(self):
        return self._model.encoder.hidden_size // self.num_heads

    @property
    def name(self):
        return 'NucleicBERT'

    def _get_self_attn(self, layer_idx):
        return self._model.encoder.transformer_blocks[layer_idx].attention

    @property
    def _out_proj_attr(self):
        return 'out_proj'

    def _tokenize(self, sequence):
        """``[CLS] + bases + [SEP]`` ids as a ``(1, n)`` tensor."""
        seq = normalize_rna(sequence)
        tokens = self._tokenizer.tokenize(seq)
        ids = self._tokenizer.convert_tokens_to_ids(tokens)
        if len(ids) != len(seq):
            raise ValueError(f'{self.name} tokenizer is not one-token-per-base: {len(seq)} bases -> {len(ids)} tokens')
        if any((i is None for i in ids)):
            bad = sorted({c for c, i in zip(seq, ids) if i is None})
            raise ValueError(f"Sequence characters outside {self.name}'s vocab: {bad}")
        n = len(ids) + 2
        if n > self._max_length:
            raise ValueError(f"Sequence of {len(seq)} nt needs {n} tokens, over {self.name}'s learned-PE limit of {self._max_length}")
        ids = [self._cls_token_id] + list(ids) + [self._sep_token_id]
        if self._pad_to_max:
            ids = ids + [self._pad_token_id] * (self._max_length - n)
        return torch.tensor([ids], dtype=torch.long, device=self._device)

    def _forward(self, input_ids, output_attentions=False):
        """Run the encoder. Returns ``(logits, attn_list, emb_list)``."""
        with torch.no_grad():
            hidden, attn_list, emb_list = self._model.encoder(input_ids, need_weights=output_attentions)
            logits = self._model.mlm(hidden)
        return (logits, attn_list, emb_list)

    def get_attention(self, sequence, include_special=False):
        """Attention over the RNA block (or ``[CLS] + RNA + [SEP]``)."""
        input_ids = self._tokenize(sequence)
        L = len(sequence)
        lo, hi = (0, 1 + L + 1) if include_special else (1, 1 + L)

        def block(weights):
            return weights[0, :, lo:hi, lo:hi].detach().cpu().numpy()
        return np.stack(self._scan_attention(input_ids, block))

    def _scan_attention(self, input_ids, reduce_fn):
        collected = []
        placeholder = torch.empty(0, device=self._device)

        def hook(module, inputs, output):
            collected.append(reduce_fn(output[1]))
            return (output[0], placeholder)
        with registered_hooks() as handles:
            for layer_idx in range(self.num_layers):
                handles.append(self._get_self_attn(layer_idx).register_forward_hook(hook))
            self._forward(input_ids, output_attentions=True)
        return collected

    def attention_pad_mass(self, sequence):
        """Per-head fraction of RNA-row attention mass landing on ``[PAD]``."""
        input_ids = self._tokenize(sequence)
        L = len(sequence)
        pad_lo = 1 + L + 1

        def pad_fraction(weights):
            rows = weights[0, :, 1:1 + L, :]
            return rows[:, :, pad_lo:].sum(dim=-1).mean(dim=-1).detach().cpu().numpy()
        return np.stack(self._scan_attention(input_ids, pad_fraction))

    def get_logits(self, sequence):
        input_ids = self._tokenize(sequence)
        L = len(sequence)
        logits, _, _ = self._forward(input_ids)
        logits = logits[0].detach().cpu().numpy()
        return logits[1:L + 1, :][:, self._base_token_ids]

    def get_masked_log_probs(self, sequence, mask_pos):
        input_ids = self._tokenize(sequence)
        input_ids[0, mask_pos + 1] = self._mask_token_id
        logits, _, _ = self._forward(input_ids)
        log_probs = torch.log_softmax(logits[0], dim=-1)
        return log_probs[mask_pos + 1, self._base_token_ids].cpu().numpy()

    def get_embeddings(self, sequence, layers=None):
        """Per-residue embeddings, RNA positions only."""
        input_ids = self._tokenize(sequence)
        L = len(sequence)
        _, _, emb_list = self._forward(input_ids)
        if layers is None:
            layers = list(range(len(emb_list)))
        return {l: emb_list[l][0, 0, 1:L + 1, :].detach().cpu().numpy() for l in layers}

    def ablate_heads(self, head_specs):
        """Zero one or more heads' contributions by zeroing ``out_proj`` columns."""
        by_layer = self._resolve_head_specs(head_specs)
        head_dim = self.head_dim

        @contextlib.contextmanager
        def _ablated():
            saved = []
            try:
                with torch.no_grad():
                    for layer_idx, head_idxs in by_layer.items():
                        weight = self._resolve_out_proj(self._get_self_attn(layer_idx)).weight
                        for h in head_idxs:
                            start, end = (h * head_dim, (h + 1) * head_dim)
                            saved.append((weight, start, end, weight[:, start:end].clone()))
                            weight[:, start:end] = 0.0
                yield
            finally:
                with torch.no_grad():
                    for weight, start, end, original in saved:
                        weight[:, start:end] = original
        return _ablated()
