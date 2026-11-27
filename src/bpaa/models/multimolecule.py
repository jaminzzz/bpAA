"""multimolecule model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
import os
import torch
from .hf import HFMaskedLMModel, PaddedBatchEmbeddings

class _MultiMoleculeModel(PaddedBatchEmbeddings, HFMaskedLMModel):
    """Base class for multimolecule-based RNA models (ErnieRNA, RNAErnie, RiNALMo, RnaMsm)."""
    supports_special_attention = True
    n_special_prefix = 1
    n_special_suffix = 1

    def __init__(self, model_name, model_cls, device='auto'):
        from multimolecule import RnaTokenizer
        os.environ.setdefault('HF_ENDPOINT', 'https://huggingface.co')
        self._tokenizer = RnaTokenizer.from_pretrained(model_name)
        self._model = model_cls.from_pretrained(model_name)
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self._device = torch.device(device)
        self._model = self._model.to(self._device).eval()
        vocab = self._tokenizer.get_vocab()
        self._base_token_ids = [vocab['A'], vocab['C'], vocab['G'], vocab['U']]
        self._mask_token_id = self._tokenizer.mask_token_id

    @property
    def head_dim(self):
        return self._model.config.hidden_size // self._model.config.num_attention_heads

    def _get_self_attn(self, layer_idx):
        return self._model.model.encoder.layer[layer_idx].attention

    @property
    def _out_proj_attr(self):
        return 'output.dense'
