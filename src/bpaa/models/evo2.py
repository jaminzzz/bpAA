"""evo2 model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
import math
import os
from pathlib import Path
import torch
from .base import AutoregressiveModelBase
from ._utils import clean_sequence, reduce_token_logprobs, registered_hooks, require_cuda, resolve_layer_request, store_norm_alias, validate_bases

class Evo2Model(AutoregressiveModelBase):
    """Evo2 autoregressive DNA/RNA model wrapper."""
    _causal_hint = 'Use get_logits() for next-token distributions or score_sequence() for sequence likelihood.'
    _RNA_MODES = {'u-to-t': False, 'as-is': None}

    def __init__(self, model_name='evo2_7b_base', device='auto', rna_mode='u-to-t'):
        require_cuda(device, 'Evo2Model requires CUDA in the current local setup.')
        from evo2 import Evo2
        self._device = torch.device('cuda:0')
        self._model_name = model_name
        self._rna_mode = rna_mode
        if os.environ.get('HF_HUB_OFFLINE', '').lower() in {'1', 'true', 'yes'}:
            from huggingface_hub import hf_hub_download
            from evo2.utils import CONFIG_MAP, HF_MODEL_NAME_MAP
            import inspect
            self._checkpoint_path = hf_hub_download(repo_id=HF_MODEL_NAME_MAP[model_name], filename=f'{model_name}.pt', local_files_only=True)
            package_dir = Path(inspect.getfile(Evo2)).parent
            self._config_path = package_dir / CONFIG_MAP[model_name]

            class OfflineEvo2(Evo2):

                def load_evo2_model(inner, *args, **kwargs):
                    args = list(args)
                    args[1] = str(self._config_path)
                    return super().load_evo2_model(*args, **kwargs)
            self._evo2 = OfflineEvo2(model_name, local_path=self._checkpoint_path)
        else:
            self._evo2 = Evo2(model_name)
        self._model = self._evo2.model.eval()
        self._tokenizer = self._evo2.tokenizer
        self._attention_block_idxs = list(self._model.config.attn_layer_idxs)
        self._num_model_layers = int(self._model.config.num_layers)
        self._num_attention_heads = int(self._model.config.num_attention_heads)
        self._hidden_size = int(self._model.config.hidden_size)
        self._head_dim = self._hidden_size // self._num_attention_heads
        self._base_token_ids = [int(self._tokenizer.tokenize(base)[0]) for base in ['A', 'C', 'G', 'T']]

    @property
    def num_layers(self):
        """Number of Evo2 attention blocks returned by get_attention()."""
        return len(self._attention_block_idxs)

    @property
    def num_model_layers(self):
        """Total number of Evo2 sequence-mixing blocks."""
        return self._num_model_layers

    @property
    def attention_block_idxs(self):
        """0-based Evo2 block indices that contain attention."""
        return tuple(self._attention_block_idxs)

    @property
    def num_heads(self):
        return self._num_attention_heads

    @property
    def head_dim(self):
        return self._head_dim

    @property
    def name(self):
        return 'Evo2'

    def _get_self_attn(self, layer_idx):
        """Return an Evo2 attention module."""
        if layer_idx in self._attention_block_idxs:
            block_idx = layer_idx
        else:
            block_idx = self._attention_block_idxs[layer_idx]
        return self._model.blocks[block_idx].inner_mha_cls

    def _normalize_sequence(self, sequence):
        if self._rna_mode not in self._RNA_MODES:
            raise ValueError(f'Unknown Evo2 RNA mode: {self._rna_mode}')
        seq = clean_sequence(sequence, uracil=self._RNA_MODES[self._rna_mode])
        validate_bases(seq, 'ACGTUNX', 'Evo2')
        return seq

    def _tokenize(self, sequence):
        seq = self._normalize_sequence(sequence)
        return torch.tensor(self._tokenizer.tokenize(seq), dtype=torch.int, device=self._device).unsqueeze(0)

    @staticmethod
    def _unwrap_logits(output):
        if isinstance(output, (tuple, list)):
            first = output[0]
            if isinstance(first, (tuple, list)):
                return first[0]
            return first
        return output

    @staticmethod
    def _block_output_tensor(output):
        if isinstance(output, (tuple, list)):
            return output[0]
        return output

    @staticmethod
    def _compute_block_attention(block, u):
        x = block.pre_norm(u)
        mha = block.inner_mha_cls
        qkv = mha.Wqkv(x)
        if isinstance(qkv, tuple):
            qkv = qkv[0]
        if mha.num_heads_kv != mha.num_heads:
            raise NotImplementedError('Evo2Model attention extraction currently expects num_heads_kv == num_heads.')
        batch, seq_len = qkv.shape[:2]
        qkv = qkv.reshape(batch, seq_len, 3, mha.num_heads, mha.head_dim)
        if mha.rotary_emb_dim > 0:
            qkv = mha.rotary_emb(qkv, seqlen_offset=0, max_seqlen=None)
        q, k, _ = qkv.unbind(dim=2)
        scale = mha.inner_attn.softmax_scale or 1.0 / math.sqrt(mha.head_dim)
        scores = torch.einsum('bthd,bshd->bhts', q.float(), k.float() * scale)
        if mha.causal:
            causal_mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=scores.device), diagonal=1)
            scores = scores.masked_fill(causal_mask, -10000.0)
        return torch.softmax(scores, dim=-1).detach()

    def get_attention(self, sequence):
        """Return reconstructed causal attention maps."""
        input_ids = self._tokenize(sequence)
        attn_by_block = {}
        with registered_hooks() as handles:
            for block_idx in self._attention_block_idxs:
                block = self._model.blocks[block_idx]

                def make_hook(idx, block_ref):

                    def hook(_, inputs, __):
                        attn_by_block[idx] = self._compute_block_attention(block_ref, inputs[0]).cpu()
                    return hook
                handles.append(block.register_forward_hook(make_hook(block_idx, block)))
            with torch.inference_mode():
                self._model(input_ids)
        return torch.cat([attn_by_block[idx] for idx in self._attention_block_idxs], dim=0).numpy()

    def get_logits(self, sequence):
        """Return autoregressive next-token log-probs over [A, C, G, U]."""
        input_ids = self._tokenize(sequence)
        with torch.inference_mode():
            output, _ = self._evo2(input_ids)
            logits = self._unwrap_logits(output)
            log_probs = torch.log_softmax(logits[0].float(), dim=-1)
        return log_probs[:, self._base_token_ids].detach().cpu().numpy()

    def get_embeddings(self, sequence, layers=None):
        """Extract per-position Evo2 hidden states."""
        layers, wanted, include_norm = resolve_layer_request(layers, self._num_model_layers)
        tensors = {}
        with registered_hooks() as handles:
            if 0 in wanted:

                def emb_hook(_, __, output):
                    tensors[0] = output[0].detach().float().cpu()
                handles.append(self._model.embedding_layer.register_forward_hook(emb_hook))
            for layer in wanted:
                if isinstance(layer, int) and 1 <= layer <= self._num_model_layers:
                    block_idx = layer - 1

                    def make_block_hook(layer_id):

                        def hook(_, __, output):
                            tensors[layer_id] = self._block_output_tensor(output)[0].detach().float().cpu()
                        return hook
                    handles.append(self._model.blocks[block_idx].register_forward_hook(make_block_hook(layer)))
            if include_norm:

                def norm_hook(_, __, output):
                    store_norm_alias(tensors, wanted, output[0].detach().float().cpu(), self._num_model_layers + 1)
                handles.append(self._model.norm.register_forward_hook(norm_hook))
            input_ids = self._tokenize(sequence)
            with torch.inference_mode():
                self._model(input_ids)
        return {layer: tensors[layer].numpy() for layer in layers}

    def score_sequence(self, sequence, reduce_method='sum'):
        """Score one sequence by autoregressive log likelihood."""
        input_ids = self._tokenize(sequence)
        with torch.inference_mode():
            output, _ = self._evo2(input_ids)
            logits = self._unwrap_logits(output).float()
            log_probs = torch.log_softmax(logits[:, :-1, :], dim=-1)
            targets = input_ids[:, 1:].long()
            token_log_probs = log_probs.gather(2, targets.unsqueeze(-1)).squeeze(-1)[0]
        return reduce_token_logprobs(token_log_probs, reduce_method)
