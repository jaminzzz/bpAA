# SPDX-License-Identifier: Apache-2.0
# Copyright 2022 The HuggingFace Team. All rights reserved.
"""ribospan compat model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
import torch
from torch import nn

def prune_linear_layer(layer, index, dim=0):
    index = index.to(layer.weight.device)
    weight = layer.weight.index_select(dim, index).clone().detach()
    if layer.bias is not None:
        bias = layer.bias.clone().detach() if dim == 1 else layer.bias[index].clone().detach()
    new_size = list(layer.weight.size())
    new_size[dim] = len(index)
    result = nn.Linear(new_size[1], new_size[0], bias=layer.bias is not None).to(layer.weight.device)
    result.weight.requires_grad = False
    result.weight.copy_(weight.contiguous())
    result.weight.requires_grad = True
    if layer.bias is not None:
        result.bias.requires_grad = False
        result.bias.copy_(bias.contiguous())
        result.bias.requires_grad = True
    return result

def find_pruneable_heads_and_indices(heads, n_heads, head_size, already_pruned_heads):
    mask = torch.ones(n_heads, head_size)
    heads = set(heads) - already_pruned_heads
    for head in heads:
        head = head - sum((1 if h < head else 0 for h in already_pruned_heads))
        mask[head] = 0
    mask = mask.view(-1).contiguous().eq(1)
    return (heads, torch.arange(len(mask))[mask].long())
