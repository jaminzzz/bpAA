"""structrfm model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
import os
import torch
from .hf import HFMaskedLMModel

class StructRFMModel(HFMaskedLMModel):
    """structRFM wrapper implementing the unified interface."""

    def __init__(self, model_name='heqin-zhu/structRFM', device='auto'):
        from transformers import AutoTokenizer, BertForMaskedLM
        os.environ.setdefault('HF_ENDPOINT', 'https://huggingface.co')
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = BertForMaskedLM.from_pretrained(model_name, attn_implementation='eager')
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self._device = torch.device(device)
        self._model = self._model.to(self._device).eval()
        self._base_token_ids = [5, 7, 8, 6]
        self._mask_token_id = self._tokenizer.mask_token_id

    @property
    def num_layers(self):
        return 12

    @property
    def num_heads(self):
        return 12

    @property
    def head_dim(self):
        return 64

    @property
    def name(self):
        return 'structRFM'

    def _get_self_attn(self, layer_idx):
        return self._model.bert.encoder.layer[layer_idx].attention

    @property
    def _out_proj_attr(self):
        return 'output.dense'

    def _prefix(self, inputs):
        """Determine where the RNA block starts, since [CLS] may be absent."""
        input_ids = inputs['input_ids'][0].tolist()
        if input_ids[0] in [1, 101]:
            return 1
        else:
            return 0

    @property
    def _encoder(self):
        return self._model.bert

    def get_attention(self, sequence):
        return super().get_attention(sequence)
