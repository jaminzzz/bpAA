"""rinalmo model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
import os
import torch
from .multimolecule import _MultiMoleculeModel

class RiNALMoModel(_MultiMoleculeModel):
    """RiNALMo wrapper (general RNA LM trained on most RNA data, 650M params)."""
    _ORIGINAL_VOCAB = ['<cls>', '<pad>', '<eos>', '<unk>', '<mask>', 'A', 'C', 'G', 'U', 'I', 'R', 'Y', 'K', 'M', 'S', 'W', 'B', 'D', 'H', 'V', 'N', '-']
    _CKPTS = {'giga': str(model_root('rinalmo') / 'rinalmo_giga_pretrained.pt'), 'mega': str(model_root('rinalmo') / 'rinalmo_mega_pretrained.pt'), 'micro': str(model_root('rinalmo') / 'rinalmo_micro_pretrained.pt')}

    def __init__(self, model_name='multimolecule/rinalmo-giga', device='auto', original_ckpt=None):
        from multimolecule import RiNALMoForMaskedLM
        self._scale = next((scale for scale in ('giga', 'mega', 'micro') if scale in str(original_ckpt or model_name).lower()), 'giga')
        super().__init__(model_name, RiNALMoForMaskedLM, device)
        if original_ckpt is None:
            original_ckpt = self._CKPTS.get(self._scale)
        if not original_ckpt or not os.path.isfile(original_ckpt):
            raise FileNotFoundError('RiNALMo requires the original pretrained decoder checkpoint; see README.md.')
        self._load_original_decoder(original_ckpt)

    def _load_original_decoder(self, ckpt_path):
        ckpt = torch.load(ckpt_path, map_location='cpu')
        state = ckpt.get('model', ckpt)
        orig_weight = state['lm_mask_head.linear2.weight']
        orig_bias = state['lm_mask_head.linear2.bias']
        vocab = self._tokenizer.get_vocab()
        vocab_size = self._model.config.vocab_size
        hidden_size = orig_weight.shape[1]
        new_weight = torch.zeros(vocab_size, hidden_size)
        new_bias = torch.zeros(vocab_size)
        for orig_idx, tok in enumerate(self._ORIGINAL_VOCAB):
            if tok in vocab:
                new_weight[vocab[tok]] = orig_weight[orig_idx]
                new_bias[vocab[tok]] = orig_bias[orig_idx]
        device = next(self._model.parameters()).device
        self._model.lm_head.decoder.weight = torch.nn.Parameter(new_weight.to(device))
        self._model.lm_head.bias = torch.nn.Parameter(new_bias.to(device))
        self._model.lm_head.decoder.bias = self._model.lm_head.bias

    @property
    def num_layers(self):
        return self._model.config.num_hidden_layers

    @property
    def num_heads(self):
        return self._model.config.num_attention_heads

    @property
    def name(self):
        return 'RiNALMo' if self._scale == 'giga' else f'RiNALMo-{self._scale}'
