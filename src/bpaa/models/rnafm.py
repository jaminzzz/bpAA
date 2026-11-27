"""rnafm model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
import torch
from .base import RNAModelBase

def load_rna_fm(model_path=None, device='auto'):
    """Load the RNA-FM (rna_fm_t12) model and its alphabet."""
    import fm
    model, alphabet = fm.pretrained.rna_fm_t12(model_path)
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device)
    model = model.to(device).eval()
    return (model, alphabet, device)

class RNAFMModel(RNAModelBase):
    """RNA-FM wrapper implementing the unified interface."""
    supports_special_attention = True
    n_special_prefix = 1
    n_special_suffix = 1

    def __init__(self, model_path=None, device='auto'):
        self._model, self._alphabet, self._device = load_rna_fm(model_path, device)
        self._batch_converter = self._alphabet.get_batch_converter()
        self._base_token_ids = [self._alphabet.get_idx(b) for b in ['A', 'C', 'G', 'U']]
        self._mask_token_id = self._alphabet.get_idx('<mask>')

    @property
    def num_layers(self):
        return 12

    @property
    def num_heads(self):
        return 20

    @property
    def head_dim(self):
        return 32

    @property
    def name(self):
        return 'RNA-FM'

    def _get_self_attn(self, layer_idx):
        return self._model.layers[layer_idx].self_attn

    @property
    def _out_proj_attr(self):
        return 'out_proj'

    def _prepare_ablation(self, attn_module):
        """Force the slow attention path so the out_proj pre-hook fires."""
        original = getattr(attn_module, 'enable_torch_version', False)
        attn_module.enable_torch_version = False

        def restore():
            attn_module.enable_torch_version = original
        return restore

    def _tokenize(self, sequence):
        _, _, tokens = self._batch_converter([('seq', sequence)])
        return tokens.to(self._device)

    def get_attention(self, sequence, include_special=False):
        tokens = self._tokenize(sequence)
        with torch.no_grad():
            out = self._model(tokens, need_head_weights=True, return_contacts=False)
        attn = out['attentions'][0].detach().cpu().numpy()
        if attn.ndim == 5:
            attn = attn[:, 0]
        L = len(sequence)
        if include_special:
            return attn
        return attn[:, :, 1:L + 1, 1:L + 1]

    def get_logits(self, sequence):
        tokens = self._tokenize(sequence)
        with torch.no_grad():
            out = self._model(tokens)
        logits = out['logits'][0].detach().cpu().numpy()
        L = len(sequence)
        return logits[1:L + 1, :][:, self._base_token_ids]

    def get_masked_log_probs(self, sequence, mask_pos):
        tokens = self._tokenize(sequence)
        tokens[0, mask_pos + 1] = self._mask_token_id
        with torch.no_grad():
            out = self._model(tokens)
        logits = out['logits'][0]
        log_probs = torch.log_softmax(logits, dim=-1)
        return log_probs[mask_pos + 1, self._base_token_ids].cpu().numpy()

    def get_embeddings(self, sequence, layers=None):
        if layers is None:
            layers = list(range(self.num_layers + 1))
        tokens = self._tokenize(sequence)
        with torch.no_grad():
            out = self._model(tokens, repr_layers=layers)
        L = len(sequence)
        return {l: out['representations'][l][0, 1:L + 1, :].detach().cpu().numpy() for l in layers}

    def get_embeddings_batch(self, sequences, layers=None):
        if layers is None:
            layers = list(range(self.num_layers + 1))
        normalized = [sequence.upper().replace('T', 'U') for sequence in sequences]
        batch = [(str(i), sequence) for i, sequence in enumerate(normalized)]
        _, _, tokens = self._batch_converter(batch)
        tokens = tokens.to(self._device)
        with torch.no_grad():
            out = self._model(tokens, repr_layers=layers)
        return [{layer: out['representations'][layer][idx, 1:len(sequence) + 1, :].detach().cpu().numpy() for layer in layers} for idx, sequence in enumerate(normalized)]
