"""Sequence-only in_house architectures."""
from .pairwise_ddl import PairwiseDDLGate, pairwise_ddl_step
from .attention_residual import DepthAttention, DepthHistory
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from .pairwise import PairwiseBiasProjection
from .tokenizer import RNASequenceTokenizer, TOKENS

@dataclass(frozen=True)
class InHouseConfig:
    """Inference architecture; defaults describe the 12-layer RoPE baseline."""
    hidden_size: int = 480
    num_hidden_layers: int = 12
    num_attention_heads: int = 20
    intermediate_size: int = 1920
    vocab_size: int = 18
    base_vocab_size: int = 18
    pad_token_id: int = 1
    bos_token_id: int = 0
    eos_token_id: int = 2
    unk_token_id: int = 3
    mask_token_id: int = 4
    max_length: int = 2048
    norm_eps: float = 1e-05
    rms_norm: bool = True
    hidden_act: str = 'SwiGLU'
    att_bias: bool = False
    ffn_bias: bool = False
    layer_norm_after_embedding: bool = False
    layer_norm_before_last_layer: bool = True
    position_embedding_type: str = 'rope'
    pairwise_bias: bool = False
    pairwise_bias_mode: str = 'all'
    pairwise_bias_head: int = 0
    pairwise_alpha: float = 0.8
    pairwise_base_token_ids: tuple[int, ...] = (5, 6, 7, 8)
    pairwise_prior_zero: bool = False
    pairwise_start_layer: int = 0
    pairwise_end_layer: int = 0

    def to_dict(self):
        return asdict(self)
    pairwise_ddl: bool = False
    pairwise_ddl_gate_init: float = -5.0
    pairwise_ddl_eps: float = 1.0
    attn_res_mode: str = 'none'
    attn_res_block_size: int = 2

    def __post_init__(self):
        for name in ('hidden_size', 'num_hidden_layers', 'num_attention_heads', 'intermediate_size', 'max_length'):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f'{name} must be a positive integer, got {value!r}.')
        if self.hidden_size % self.num_attention_heads:
            raise ValueError('hidden_size must be divisible by num_attention_heads.')
        if self.position_embedding_type not in ('rope', 'absolute'):
            raise ValueError("position_embedding_type must be 'rope' or 'absolute'.")
        if self.position_embedding_type == 'rope' and self.hidden_size // self.num_attention_heads % 2:
            raise ValueError('RoPE requires an even head dimension.')
        if self.hidden_act.lower() != 'swiglu':
            raise ValueError('Only the in_house SwiGLU architecture is supported.')
        if self.vocab_size != len(TOKENS) or self.base_vocab_size != len(TOKENS):
            raise ValueError('The in_house checkpoints require the original 18-class vocabulary.')
        for name in ('pad', 'bos', 'eos', 'unk', 'mask'):
            if getattr(self, f'{name}_token_id') != getattr(RNASequenceTokenizer, f'{name}_token_id'):
                raise ValueError(f'{name}_token_id does not match the checkpoint vocabulary.')
        if tuple(self.pairwise_base_token_ids) != RNASequenceTokenizer.base_token_ids:
            raise ValueError('pairwise_base_token_ids must retain the original A/C/G/U IDs.')
        object.__setattr__(self, 'pairwise_base_token_ids', tuple(self.pairwise_base_token_ids))
        if self.norm_eps <= 0:
            raise ValueError('norm_eps must be positive.')
        if self.pairwise_bias_mode not in ('all', 'single'):
            raise ValueError("pairwise_bias_mode must be 'all' or 'single'.")
        if not 0 <= self.pairwise_bias_head < self.num_attention_heads:
            raise ValueError('pairwise_bias_head is outside the attention-head grid.')
        start, end = (self.pairwise_start_layer, self.pairwise_end_layer)
        if not 0 <= start <= self.num_hidden_layers - 2:
            raise ValueError('pairwise_start_layer must leave at least two layers in the recurrence window.')
        if end and (not start + 2 <= end <= self.num_hidden_layers - 1):
            raise ValueError('pairwise_end_layer must leave at least two recurrent layers and a plain layer above.')
        if (self.pairwise_prior_zero or start or end) and (not self.pairwise_bias):
            raise ValueError('Zero-prior and window settings require pairwise_bias=True.')
        if (start or end) and (not self.pairwise_prior_zero):
            raise ValueError('Recurrence windows require pairwise_prior_zero=True.')
        if self.pairwise_ddl:
            if not (self.pairwise_bias and self.pairwise_prior_zero and (self.pairwise_bias_mode == 'all')):
                raise ValueError('DDL requires all-head recurrence with a zero prior.')
            if start or end or self.pairwise_ddl_eps <= 0:
                raise ValueError('DDL requires the full layer window and positive pairwise_ddl_eps.')
        if self.attn_res_mode not in ('none', 'full', 'block'):
            raise ValueError("attn_res_mode must be 'none', 'full', or 'block'.")
        if self.attn_res_mode != 'none' and self.pairwise_bias:
            raise ValueError('Attention Residuals requires pairwise_bias=False.')
        if self.attn_res_mode == 'block' and (type(self.attn_res_block_size) is not int or self.attn_res_block_size < 1):
            raise ValueError('attn_res_block_size must be a positive integer (Transformer layers).')

    @classmethod
    def from_file(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_dict(cls, payload):
        known = {field.name for field in fields(cls)}
        unknown = set(payload) - known
        if unknown:
            raise ValueError(f'Unknown architecture fields: {sorted(unknown)}')
        return cls(**payload)

@dataclass
class InHouseOutput:
    """Native 18-class logits and optional raw per-block outputs/attentions."""
    logits: torch.Tensor
    hidden_states: tuple[torch.Tensor, ...] = ()
    attentions: tuple[torch.Tensor, ...] = ()

class RMSNorm(nn.Module):

    def __init__(self, dim, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        value = x.float()
        value = value * torch.rsqrt(value.pow(2).mean(-1, keepdim=True) + self.eps)
        return value.type_as(x) * self.weight

def precompute_freqs_cis(dim, end, theta=10000.0):
    frequencies = 1.0 / theta ** (torch.arange(0, dim, 2)[:dim // 2].float() / dim)
    angles = torch.outer(torch.arange(end), frequencies).float()
    return torch.polar(torch.ones_like(angles), angles)

def apply_rotary_emb(xq, xk, freqs_cis):
    """Rotate adjacent coordinate pairs, preserving the original complex layout."""
    q = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    k = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    frequencies = freqs_cis.view(1, xq.shape[1], 1, -1)
    return (torch.view_as_real(q * frequencies).flatten(3).type_as(xq), torch.view_as_real(k * frequencies).flatten(3).type_as(xk))

class LearnedPositionalEmbedding(nn.Embedding):

    def __init__(self, max_length, hidden_size, padding_idx):
        super().__init__(max_length + padding_idx + 1, hidden_size, padding_idx)

    def forward(self, input_ids):
        mask = input_ids.ne(self.padding_idx).int()
        positions = (torch.cumsum(mask, dim=1).type_as(mask) * mask).long() + self.padding_idx
        return F.embedding(positions, self.weight, self.padding_idx)

class SwiGLU(nn.Module):
    """PyTorch equivalent of xformers' packed ``w12``/``w3`` SwiGLU."""

    def __init__(self, config):
        super().__init__()
        width = int(2 * config.intermediate_size / 3)
        width = 8 * ((width + 7) // 8)
        self.w12 = nn.Linear(config.hidden_size, 2 * width, bias=config.ffn_bias)
        self.w3 = nn.Linear(width, config.hidden_size, bias=config.ffn_bias)

    def forward(self, x):
        gate, value = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(gate) * value)

class EncoderBlock(nn.Module):
    """Pre-norm block; returns hidden states, attention, and score carry."""

    def forward(self, x, pad_mask, freqs_cis, output_attentions, carry=None):
        write, attention, next_carry = self._att_block(self.attention_norm(x), pad_mask, freqs_cis, output_attentions, carry)
        x = x + write
        return (x + self._ff_block(self.ffn_norm(x)), attention, next_carry)

    def _ff_block(self, x):
        return self.ffn(x)

    @staticmethod
    def _attend(q, k, v, bias):
        return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=bias, dropout_p=0.0).transpose(1, 2)

    def _att_block(self, x, pad_mask, freqs_cis, output_attentions, carry=None):
        batch, length, _ = x.shape
        shape = (batch, length, self.config.num_attention_heads, self.d_head)
        q, k, v = (self.q(x).view(shape), self.k(x).view(shape), self.v(x).view(shape))
        if freqs_cis is not None:
            q, k = apply_rotary_emb(q, k, freqs_cis)
        if carry is not None:
            return self._att_block_pairwise(q, k, v, pad_mask, output_attentions, carry)
        attention = None
        if output_attentions:
            score = q.permute(0, 2, 1, 3) @ k.permute(0, 2, 3, 1) / self.d_head ** 0.5
            attention = (score if pad_mask is None else score + pad_mask).softmax(-1)
        write = self._attend(q, k, v, pad_mask)
        return (self.wo(write.reshape(batch, length, -1)), attention, None)

    def _att_block_pairwise(self, q, k, v, pad_mask, output_attentions, carry):
        batch, length, heads, _ = q.shape
        carry = carry.to(q.dtype)
        key_valid = None if pad_mask is None else pad_mask[:, :1, :1] == 0
        if self.config.pairwise_ddl:
            bias, next_carry = pairwise_ddl_step(q, k, carry, key_valid, self.pairwise_ddl_gate, self.d_head ** (-0.5), self.config.pairwise_ddl_eps)
            write = self._attend(q, k, v, bias if pad_mask is None else bias + pad_mask)
            attention = None
            if output_attentions:
                attention = (next_carry if pad_mask is None else next_carry + pad_mask).softmax(-1)
            return (self.wo(write.reshape(batch, length, -1)), attention, next_carry)
        if self.pairwise_bias_mode == 'all':
            bias = carry if pad_mask is None else pad_mask + carry
            write = self._attend(q, k, v, bias)
            score = q.permute(0, 2, 1, 3) @ k.permute(0, 2, 3, 1) * self.d_head ** (-0.5) + carry
            attention = None
            if output_attentions:
                attention = (score if pad_mask is None else score + pad_mask).softmax(-1)
        else:
            head = self.pairwise_bias_head
            qh, kh, vh = (t[:, :, head:head + 1].permute(0, 2, 1, 3) for t in (q, k, v))
            score = qh @ kh.transpose(-1, -2) * self.d_head ** (-0.5) + carry
            masked = score if pad_mask is None else score + pad_mask[:, head:head + 1]
            out_head = (masked.softmax(-1) @ vh).permute(0, 2, 1, 3)
            keep = [index for index in range(heads) if index != head]
            if keep:
                mask_rest = None if pad_mask is None else pad_mask.narrow(1, 0, heads - 1)
                rest = self._attend(q[:, :, keep], k[:, :, keep], v[:, :, keep], mask_rest)
                write = torch.cat((rest[:, :, :head], out_head, rest[:, :, head:]), dim=2)
            else:
                write = out_head
            attention = None
            if output_attentions:
                full = q.permute(0, 2, 1, 3) @ k.permute(0, 2, 3, 1) * self.d_head ** (-0.5)
                if pad_mask is not None:
                    full = full + pad_mask
                attention = torch.cat((full[:, :head], masked, full[:, head + 1:]), dim=1).softmax(-1)
        next_carry = score if key_valid is None else torch.where(key_valid, score, score.new_zeros(()))
        return (self.wo(write.reshape(batch, length, -1)), attention, next_carry)

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.d_head = config.hidden_size // config.num_attention_heads
        self.pairwise_bias_mode = config.pairwise_bias_mode
        self.pairwise_bias_head = config.pairwise_bias_head
        self.pairwise_ddl_gate = None
        for name in ('q', 'k', 'v', 'wo'):
            setattr(self, name, nn.Linear(config.hidden_size, config.hidden_size, bias=config.att_bias))
        self.ffn = SwiGLU(config)
        norm = RMSNorm if config.rms_norm else nn.LayerNorm
        self.attention_norm = norm(config.hidden_size, config.norm_eps)
        self.ffn_norm = norm(config.hidden_size, config.norm_eps)

class InHouseSequenceModel(nn.Module):

    @contextmanager
    def bias_ablation(self):
        if not hasattr(self, 'pairwise_bias_proj'):
            raise RuntimeError('This checkpoint has no injected prior to ablate.')
        handle = self.pairwise_bias_proj.register_forward_hook(lambda module, args, output: output * 0.0)
        try:
            yield
        finally:
            handle.remove()

    @contextmanager
    def reset_recurrence(self):
        """Reset outgoing carry to the window's seed, preserving each block's write."""
        if not self.pairwise_bias_enabled:
            raise RuntimeError('This checkpoint has no score recurrence to reset.')
        seed, handles = ({}, [])

        def capture(module, args):
            seed['initial'] = args[4]

        def reset(module, args, output):
            return (output[0], output[1], seed['initial'])
        start = self.pairwise_start_layer
        end = self.pairwise_end_layer or self.config.num_hidden_layers
        try:
            handles.append(self.transformer_encoder[start].register_forward_pre_hook(capture))
            for block in self.transformer_encoder[start:end]:
                handles.append(block.register_forward_hook(reset))
            yield
        finally:
            for handle in handles:
                handle.remove()

    @classmethod
    def from_checkpoint(cls, checkpoint_path, config_path, device='cpu'):
        """Load original or sequence-only safetensors without the training repo."""
        from safetensors.torch import load_file
        config = InHouseConfig.from_file(config_path)
        state = load_file(str(checkpoint_path), device='cpu')
        legacy = state.pop('struct_encoder.weight', None)
        if legacy is not None and tuple(legacy.shape) != (config.vocab_size, config.hidden_size):
            raise ValueError('Legacy struct_encoder.weight has an unexpected shape.')
        model = cls(config)
        model.load_state_dict(state, strict=True)
        return model.to(device).eval()

    def _forward_attn_res(self, embedding, pad_mask, freqs, output_hidden_states, output_attentions):
        size = 1 if self.config.attn_res_mode == 'full' else 2 * self.config.attn_res_block_size
        history = DepthHistory(embedding, size)
        x = embedding
        hidden, attentions = ([], [])
        for index, block in enumerate(self.transformer_encoder):
            write, attention, _ = block._att_block(block.attention_norm(x), pad_mask, freqs, output_attentions, carry=None)
            history.append(write)
            mlp_input = block.attn_res_ffn(history.sources())
            history.append(block._ff_block(block.ffn_norm(mlp_input)))
            x = self.transformer_encoder[index + 1].attn_res_attn(history.sources()) if index + 1 < len(self.transformer_encoder) else self.attn_res_final(history.sources())
            if output_hidden_states:
                hidden.append(x)
            if output_attentions:
                attentions.append(attention)
        return (x, hidden, attentions)

    def forward(self, base_ids, pad_mask=None, output_hidden_states=False, output_attentions=False):
        """Forward token IDs and an optional additive (B,T) key-padding mask."""
        if base_ids.ndim != 2 or not 0 < base_ids.shape[1] <= self.config.max_length:
            raise ValueError(f'Expected (B,T) IDs with 1 <= T <= {self.config.max_length}.')
        if pad_mask is not None:
            if pad_mask.shape != base_ids.shape or not torch.is_floating_point(pad_mask):
                raise ValueError('pad_mask must be a floating (B,T) additive mask.')
            if not ((pad_mask == 0) | torch.isneginf(pad_mask)).all():
                raise ValueError('pad_mask must contain only 0 and -inf.')
            if not (pad_mask == 0).any(dim=-1).all():
                raise ValueError('Every sequence must contain at least one valid key.')
            pad_mask = pad_mask.unsqueeze(1).unsqueeze(1).repeat(1, self.config.num_attention_heads, base_ids.shape[1], 1)
        x = self.base_encoder(base_ids)
        freqs = None
        if self.position_embedding_type == 'rope':
            freqs = self.freqs_cis[:base_ids.shape[1]]
        else:
            x = x + self.embed_positions(base_ids)
        if self.config.layer_norm_after_embedding:
            x = self.layer_norm_1(x)
        if self.config.attn_res_mode != 'none':
            x, hidden, attentions = self._forward_attn_res(x, pad_mask, freqs, output_hidden_states, output_attentions)
            final = self.layer_norm_2(x) if self.config.layer_norm_before_last_layer else x
            return InHouseOutput(self.decoder(final), tuple(hidden), tuple(attentions))
        initial = None
        if self.pairwise_bias_enabled:
            if self.pairwise_prior_zero:
                initial = x.new_zeros(base_ids.shape[0], self.pairwise_num_channels, base_ids.shape[1], base_ids.shape[1], dtype=torch.float32)
            else:
                initial = self.pairwise_bias_proj(base_ids)
            if pad_mask is not None:
                initial = initial.to(pad_mask.dtype)
        hidden, attentions, carry = ([], [], None)
        for index, block in enumerate(self.transformer_encoder):
            if index == self.pairwise_start_layer:
                carry = initial
            elif self.pairwise_end_layer and index >= self.pairwise_end_layer:
                carry = None
            x, attention, carry = block(x, pad_mask, freqs, output_attentions, carry)
            if output_hidden_states:
                hidden.append(x)
            if output_attentions:
                attentions.append(attention)
        final = self.layer_norm_2(x) if self.config.layer_norm_before_last_layer else x
        return InHouseOutput(self.decoder(final), tuple(hidden), tuple(attentions))

    def __init__(self, config: InHouseConfig):
        super().__init__()
        self.config = config
        self.position_embedding_type = config.position_embedding_type
        self.base_encoder = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        norm = RMSNorm if config.rms_norm else nn.LayerNorm
        if self.position_embedding_type == 'absolute':
            self.embed_positions = LearnedPositionalEmbedding(config.max_length, config.hidden_size, config.pad_token_id)
        else:
            self.register_buffer('freqs_cis', precompute_freqs_cis(config.hidden_size // config.num_attention_heads, config.max_length), persistent=False)
        if config.layer_norm_after_embedding:
            self.layer_norm_1 = norm(config.hidden_size, config.norm_eps)
        self.pairwise_bias_enabled = config.pairwise_bias
        self.pairwise_prior_zero = config.pairwise_prior_zero
        self.pairwise_start_layer = config.pairwise_start_layer
        self.pairwise_end_layer = config.pairwise_end_layer
        self.pairwise_num_channels = config.num_attention_heads if config.pairwise_bias_mode == 'all' else 1
        if config.pairwise_bias and (not config.pairwise_prior_zero):
            self.pairwise_bias_proj = PairwiseBiasProjection(config)
        self.transformer_encoder = nn.ModuleList((EncoderBlock(config) for _ in range(config.num_hidden_layers)))
        if config.pairwise_ddl:
            for block in self.transformer_encoder[1:]:
                block.pairwise_ddl_gate = PairwiseDDLGate(config.num_attention_heads, config.pairwise_ddl_gate_init)
        if config.layer_norm_before_last_layer:
            self.layer_norm_2 = norm(config.hidden_size, config.norm_eps)
        self.decoder = nn.Linear(config.hidden_size, config.base_vocab_size)
        self.attn_res_final = None
        if config.attn_res_mode != 'none':
            for index, block in enumerate(self.transformer_encoder):
                if index:
                    block.attn_res_attn = DepthAttention(config.hidden_size, config.norm_eps, RMSNorm)
                block.attn_res_ffn = DepthAttention(config.hidden_size, config.norm_eps, RMSNorm)
            self.attn_res_final = DepthAttention(config.hidden_size, config.norm_eps, RMSNorm)
        self.eval()

def load_in_house(checkpoint_path, config_path, device='cpu'):
    """Return the standalone sequence model and its fixed RNA tokenizer."""
    return (InHouseSequenceModel.from_checkpoint(checkpoint_path, config_path, device), RNASequenceTokenizer())
