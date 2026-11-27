# SPDX-License-Identifier: Apache-2.0
# Adapted from ProtRNA; see licenses/ProtRNA.txt.
"""protrna torch model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
import math
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F

def gelu(x):
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))

class RotaryEmbedding(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.register_buffer('inv_freq', 1.0 / 10000 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))

    def forward(self, q, k):
        positions = torch.arange(k.shape[-2], dtype=self.inv_freq.dtype, device=k.device)
        angles = torch.einsum('i,j->ij', positions, self.inv_freq)
        angles = torch.cat([angles, angles], -1)[None]
        cosine, sine = (angles.cos(), angles.sin())

        def rotate(x):
            first, second = x.chunk(2, -1)
            return x * cosine + torch.cat([-second, first], -1) * sine
        return (rotate(q), rotate(k))

class MultiheadAttention(nn.Module):

    def __init__(self, dim, heads):
        super().__init__()
        self.num_heads, self.head_dim = (heads, dim // heads)
        self.scaling = self.head_dim ** (-0.5)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.rot_emb = RotaryEmbedding(self.head_dim)

    def forward(self, x, padding_mask):
        length, batch, dim = x.shape
        q = self.q_proj(x) * self.scaling
        k, v = (self.k_proj(x), self.v_proj(x))

        def split(t):
            return t.reshape(length, batch * self.num_heads, self.head_dim).transpose(0, 1)
        q, k = self.rot_emb(split(q), split(k))
        v = split(v)
        scores = torch.bmm(q, k.transpose(1, 2)).reshape(batch, self.num_heads, length, length)
        scores = scores.masked_fill(padding_mask[:, None, None, :], float('-inf'))
        weights = F.softmax(scores.float(), dim=-1).to(scores.dtype)
        context = torch.bmm(weights.reshape(batch * self.num_heads, length, length), v)
        context = context.transpose(0, 1).reshape(length, batch, dim)
        return (self.out_proj(context), weights)

class TransformerLayer(nn.Module):

    def __init__(self, dim, heads):
        super().__init__()
        self.self_attn = MultiheadAttention(dim, heads)
        self.self_attn_layer_norm = nn.LayerNorm(dim, eps=1e-05)
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)
        self.final_layer_norm = nn.LayerNorm(dim, eps=1e-05)

    def forward(self, x, padding_mask):
        delta, weights = self.self_attn(self.self_attn_layer_norm(x), padding_mask)
        x = x + delta
        return (x + self.fc2(gelu(self.fc1(self.final_layer_norm(x)))), weights)

class RobertaLMHead(nn.Module):

    def __init__(self, dim, vocab, weight):
        super().__init__()
        self.weight = weight
        self.dense = nn.Linear(dim, dim)
        self.layer_norm = nn.LayerNorm(dim, eps=1e-05)
        self.bias = nn.Parameter(torch.zeros(vocab))

    def forward(self, x):
        return F.linear(self.layer_norm(gelu(self.dense(x))), self.weight, self.bias)

class ProtRNAEncoder(nn.Module):

    def __init__(self, num_layers=33, embed_dim=1280, attention_heads=20, vocab_size=38):
        super().__init__()
        self.model_config = SimpleNamespace(num_layers=num_layers, num_attention_heads=attention_heads, embed_dim=embed_dim)
        self.embed_tokens = nn.Embedding(vocab_size, embed_dim)
        self.layers = nn.ModuleList([TransformerLayer(embed_dim, attention_heads) for _ in range(num_layers)])
        self.emb_layer_norm_after = nn.LayerNorm(embed_dim, eps=1e-05)
        self.lm_head = RobertaLMHead(embed_dim, vocab_size, self.embed_tokens.weight)

    def forward(self, tokens, repr_layers=(), need_head_weights=False, return_contacts=False):
        if return_contacts:
            raise ValueError('ProtRNA language model has no supervised contact head')
        padding = tokens.eq(1)
        x = self.embed_tokens(tokens) * (~padding).unsqueeze(-1).to(self.embed_tokens.weight.dtype)
        representations = {0: x} if 0 in repr_layers else {}
        weights = []
        x = x.transpose(0, 1)
        for index, layer in enumerate(self.layers, 1):
            x, attention = layer(x, padding)
            if index in repr_layers:
                representations[index] = x.transpose(0, 1)
            if need_head_weights:
                weights.append(attention)
        x = self.emb_layer_norm_after(x).transpose(0, 1)
        if len(self.layers) in repr_layers:
            representations[len(self.layers)] = x
        result = dict(logits=self.lm_head(x), representations=representations)
        if need_head_weights:
            result['attentions'] = torch.stack(weights, 1)
        return result
