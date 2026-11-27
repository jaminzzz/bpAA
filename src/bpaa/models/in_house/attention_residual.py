"""in_house attention component."""
import torch
from torch import nn

class DepthAttention(nn.Module):
    """Aggregate raw depth sources using key-only RMS normalization in FP32."""

    def __init__(self, hidden_size, eps, norm_type):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(hidden_size))
        self.key_norm = norm_type(hidden_size, eps)

    def forward(self, sources):
        if not sources:
            raise ValueError('Attention Residuals requires at least one depth source.')
        values = torch.stack(sources, dim=0)
        with torch.autocast(device_type=values.device.type, enabled=False):
            values_float = values.float()
            keys = values_float * torch.rsqrt(values_float.square().mean(-1, keepdim=True) + self.key_norm.eps)
            score_weight = self.key_norm.weight.float() * self.query.float()
            scores = torch.einsum('nbtd,d->nbt', keys, score_weight)
            mixed = torch.einsum('nbt,nbtd->btd', scores.softmax(dim=0), values_float)
        return mixed.to(values.dtype)

class DepthHistory:
    """Keep the embedding, completed block sums and a nonempty partial block."""

    def __init__(self, embedding, block_size):
        self.blocks = [embedding]
        self.partial = None
        self.block_size = block_size
        self.sublayers = 0

    def append(self, output):
        self.partial = output if self.partial is None else self.partial + output
        self.sublayers += 1
        if self.sublayers % self.block_size == 0:
            self.blocks.append(self.partial)
            self.partial = None

    def sources(self):
        return self.blocks + ([] if self.partial is None else [self.partial])
