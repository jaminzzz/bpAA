"""Numerical state identities for inference caches."""
import hashlib
import json
import numpy as np
import torch


def numerical_state_sha256(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model._model.state_dict().items()):
        if not isinstance(tensor, torch.Tensor):
            continue
        if name.endswith('_extra_state') and tensor.dtype == torch.uint8:
            continue
        value = tensor.detach().cpu().contiguous()
        digest.update(f'{name}:{value.dtype}:{tuple(value.shape)}'.encode())
        view = value.reshape(-1).view(torch.uint8).numpy()
        digest.update(memoryview(view))
    return digest.hexdigest()


def freeze(path, descriptor):
    from .io import save_json
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(descriptor)):
        raise ValueError('Existing output has a different model or protocol; choose a new directory.')
    save_json(path, descriptor)
