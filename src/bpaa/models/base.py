"""base model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
import contextlib
from abc import ABC, abstractmethod

class RNAModelBase(ABC):
    """Abstract base for RNA language models used in BPAA analyses."""
    supports_special_attention = False
    n_special_prefix = 0
    n_special_suffix = 0

    @abstractmethod
    def get_attention(self, sequence):
        pass

    @abstractmethod
    def get_logits(self, sequence):
        """Get per-position raw logits for ACGU."""
        pass

    @abstractmethod
    def get_embeddings(self, sequence, layers=None):
        """Extract per-residue embeddings."""
        pass

    def get_embeddings_batch(self, sequences, layers=None):
        """Extract per-residue embeddings for multiple sequences."""
        return [self.get_embeddings(sequence, layers=layers) for sequence in sequences]

    @abstractmethod
    def get_masked_log_probs(self, sequence, mask_pos):
        """Mask a position and return log-probs for ACGU at that position."""
        pass

    @property
    @abstractmethod
    def num_layers(self):
        pass

    @property
    @abstractmethod
    def num_heads(self):
        pass

    @property
    @abstractmethod
    def name(self):
        pass

    @property
    @abstractmethod
    def head_dim(self):
        pass

    @abstractmethod
    def _get_self_attn(self, layer_idx):
        """Return the self-attention module at layer_idx (0-based)."""
        pass

    @property
    def _out_proj_attr(self):
        """Dotted path from the self-attn module to its output projection."""
        raise NotImplementedError(f'{self.name} does not expose an output projection for head ablation.')

    def _resolve_out_proj(self, attn_module):
        obj = attn_module
        for attr in self._out_proj_attr.split('.'):
            obj = getattr(obj, attr)
        return obj

    def _prepare_ablation(self, attn_module):
        """Pre-ablation hook on a self-attn module; returns a restore thunk."""
        return lambda: None

    def _resolve_head_specs(self, head_specs):
        """Validate 1-based ``(layer, head)`` specs into ``{layer0: [head0, ...]}``."""
        from collections import defaultdict
        by_layer = defaultdict(list)
        for layer_1based, head_1based in head_specs:
            if layer_1based < 1 or layer_1based > self.num_layers:
                raise ValueError(f'Layer {layer_1based} out of range (1..{self.num_layers})')
            if head_1based < 1 or head_1based > self.num_heads:
                raise ValueError(f'Head {head_1based} out of range (1..{self.num_heads})')
            by_layer[layer_1based - 1].append(head_1based - 1)
        return by_layer

    @contextlib.contextmanager
    def ablate_heads(self, head_specs):
        """Zero out one or more attention heads' contributions."""
        by_layer = self._resolve_head_specs(head_specs)
        head_dim = self.head_dim
        handles = []
        restores = []

        def make_hook(slices):

            def zero_head_input(module, inputs):
                x = inputs[0].clone()
                for start, end in slices:
                    x[..., start:end] = 0.0
                return (x,) + tuple(inputs[1:])
            return zero_head_input
        try:
            for layer_idx, head_idxs in by_layer.items():
                attn_module = self._get_self_attn(layer_idx)
                restores.append(self._prepare_ablation(attn_module))
                out_proj = self._resolve_out_proj(attn_module)
                slices = [(h * head_dim, (h + 1) * head_dim) for h in head_idxs]
                handles.append(out_proj.register_forward_pre_hook(make_hook(slices)))
            yield
        finally:
            for handle in handles:
                handle.remove()
            for restore in restores:
                restore()

class AutoregressiveModelBase(RNAModelBase):
    """Shared behaviour for the causal (decoder-only) wrappers: Evo2, EVA."""
    _causal_label = None
    _causal_hint = 'Use get_logits() for next-token distributions.'

    def get_masked_log_probs(self, sequence, mask_pos):
        label = self._causal_label or self.name
        raise NotImplementedError(f'{label} is an autoregressive model and does not support masked-position log-probabilities. {self._causal_hint}')

    def score_sequence(self, sequence, reduce_method='sum'):
        """Score one sequence by autoregressive log likelihood."""
        raise NotImplementedError

    def score_sequences(self, sequences, reduce_method='sum'):
        return [self.score_sequence(seq, reduce_method=reduce_method) for seq in sequences]
