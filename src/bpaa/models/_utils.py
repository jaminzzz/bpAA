"""utils model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
import contextlib
import io
import torch

def resolve_device(device='auto'):
    """Resolve ``"auto"`` to CUDA-if-available and return a ``torch.device``."""
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return torch.device(device)

def require_cuda(device, message):
    """Raise ``RuntimeError(message)`` unless ``device`` resolves to CUDA."""
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if not str(device).startswith('cuda'):
        raise RuntimeError(message)

def normalize_rna(sequence):
    """Upper-case and map DNA T to RNA U. The common tokenizer pre-step."""
    return sequence.upper().replace('T', 'U')

def clean_sequence(sequence, *, uracil=None):
    """Strip whitespace, upper-case, and optionally convert between T and U."""
    seq = str(sequence).upper().replace(' ', '').replace('\n', '')
    if uracil is None:
        return seq
    return seq.replace('T', 'U') if uracil else seq.replace('U', 'T')

def validate_bases(sequence, allowed, label):
    """Raise ``ValueError`` if ``sequence`` holds characters outside ``allowed``."""
    invalid = sorted(set(sequence) - set(allowed))
    if invalid:
        raise ValueError(f'Invalid sequence characters for {label}: {invalid}')

def reduce_token_logprobs(token_log_probs, reduce_method):
    """Reduce a 1-D tensor of per-token log-probs to the requested form."""
    if reduce_method == 'sum':
        return float(token_log_probs.sum().detach().cpu())
    if reduce_method == 'mean':
        return float(token_log_probs.mean().detach().cpu())
    if reduce_method == 'none':
        return token_log_probs.detach().cpu().numpy()
    raise ValueError(f'Invalid reduce_method: {reduce_method}')

@contextlib.contextmanager
def registered_hooks():
    """Yield a list to append hook handles to; removes every one on exit."""
    handles = []
    try:
        yield handles
    finally:
        for handle in handles:
            handle.remove()

def resolve_layer_request(layers, num_layers):
    """Normalise a ``layers=`` request for the two autoregressive wrappers."""
    if layers is None:
        layers = list(range(num_layers + 1))
    wanted = set(layers)
    include_norm = 'norm' in wanted or num_layers + 1 in wanted
    return (layers, wanted, include_norm)

def store_norm_alias(tensors, wanted, value, norm_index):
    """Store the final-norm output under whichever alias(es) were requested."""
    if 'norm' in wanted:
        tensors['norm'] = value
    if norm_index in wanted:
        tensors[norm_index] = value

@contextlib.contextmanager
def quiet_stdout():
    """Swallow stdout. Some released checkpoints print during construction."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield
