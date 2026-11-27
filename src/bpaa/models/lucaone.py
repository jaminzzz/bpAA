"""lucaone model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
import os
import torch
from .hf import HFMaskedLMModel, PaddedBatchEmbeddings

class LucaOneModel(PaddedBatchEmbeddings, HFMaskedLMModel):
    """LucaOne multimodal model wrapper implementing the unified interface."""
    _tokenizer_kwargs = {'seq_type': 'gene', 'add_special_tokens': True}

    def __init__(self, model_name='LucaGroup/LucaOne-default-step36M', device='auto'):
        from transformers import AutoTokenizer, AutoModelForMaskedLM
        os.environ.setdefault('HF_ENDPOINT', 'https://huggingface.co')
        self._tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self._model = AutoModelForMaskedLM.from_pretrained(model_name, trust_remote_code=True)
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self._device = torch.device(device)
        self._model = self._model.to(self._device).eval()
        vocab = self._tokenizer.get_vocab()
        self._base_token_ids = [vocab['1'], vocab['3'], vocab['4'], vocab['2']]
        self._mask_token_id = vocab['[MASK]']

    @property
    def num_layers(self):
        return 20

    @property
    def num_heads(self):
        return 40

    @property
    def head_dim(self):
        return 64

    @property
    def name(self):
        return 'LucaOne'

    def _get_self_attn(self, layer_idx):
        return self._model.lucaone.encoder.layers[layer_idx].self_attn

    def get_attention(self, sequence):
        inputs = self._tokenize(sequence)
        L = len(sequence)
        with torch.no_grad():
            out = self._model(**inputs, output_attentions=True)
        attn = out.attentions
        if attn.dim() == 5:
            attn = attn[0].detach().cpu().numpy()
        else:
            attn = attn.detach().cpu().numpy()
        return attn[:, :, 1:L + 1, 1:L + 1]
