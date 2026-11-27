"""in_house attention component."""
import torch
from torch import nn

class PairwiseDDLGate(nn.Module):

    def __init__(self, num_heads, bias_init):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(num_heads))
        self.bias = nn.Parameter(torch.tensor(float(bias_init)))

def centre_keys(x, key_valid):
    dtype = torch.promote_types(x.dtype, torch.float32)
    if key_valid is None:
        return x - x.mean(-1, keepdim=True, dtype=dtype).to(x.dtype)
    total = torch.where(key_valid, x, 0).sum(-1, keepdim=True, dtype=dtype)
    mean = total / key_valid.sum(-1, keepdim=True)
    return torch.where(key_valid, x - mean.to(x.dtype), 0)

def pairwise_ddl_step(q, k, carry, key_valid, gate, scaling, eps):
    qk = q.permute(0, 2, 1, 3) @ k.permute(0, 2, 3, 1) * scaling
    if gate is None:
        return (carry, centre_keys(carry + qk, key_valid))
    r = centre_keys(qk, key_valid)
    dtype = torch.promote_types(r.dtype, torch.float32)
    direction = r * torch.rsqrt((r * r).sum(1, keepdim=True, dtype=dtype) + eps * eps).to(r.dtype)
    readout = (direction * carry).sum(1, keepdim=True, dtype=dtype)
    mean_sq = (carry * carry).sum(1, keepdim=True, dtype=dtype) / carry.shape[1]
    weight = gate.weight.to(carry.dtype).view(1, -1, 1, 1)
    logit = (carry * weight).sum(1, keepdim=True, dtype=dtype) * torch.rsqrt(mean_sq + 1e-06)
    gamma = 2.0 * torch.sigmoid(logit + gate.bias)
    erase = direction * (gamma * readout).to(direction.dtype)
    return (carry - erase, centre_keys(carry + qk - erase, key_valid))
