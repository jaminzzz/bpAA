"""rnaelectra model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
import importlib.util
import os
import sys
import torch
from .hf import HFMaskedLMModel, PaddedBatchEmbeddings

class RNAElectraModel(PaddedBatchEmbeddings, HFMaskedLMModel):
    """RNAElectra wrapper (ELECTRA discriminator, ModernBERT backbone)."""
    supports_special_attention = True
    n_special_prefix = 1
    n_special_suffix = 0
    _TOKENIZER_CLASS = 'NucEL_Tokenizer'

    @staticmethod
    def _config_is_strict_dataclass(config_cls):
        """5.x's ``ModernBertConfig`` is a strict dataclass with ``layer_types``."""
        return 'layer_types' in getattr(config_cls, '__dataclass_fields__', {})

    @classmethod
    def _load_config(cls, snapshot):
        from transformers.models.modernbert.configuration_modernbert import ModernBertConfig
        config_dict, _ = ModernBertConfig.get_config_dict(snapshot)
        config_dict = dict(config_dict)
        every_n = config_dict.get('global_attn_every_n_layers', 3)
        if cls._config_is_strict_dataclass(ModernBertConfig):
            config_dict.pop('global_attn_every_n_layers', None)
            config = ModernBertConfig(**config_dict)
            config.layer_types = ['sliding_attention' if i % every_n else 'full_attention' for i in range(config.num_hidden_layers)]
        else:
            config = ModernBertConfig(**config_dict)
        config.reference_compile = False
        return config

    @classmethod
    def _load_tokenizer(cls, snapshot):
        path = os.path.join(snapshot, 'tokenizer.py')
        spec = importlib.util.spec_from_file_location('bpaa_rnaelectra_tokenizer', path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return getattr(module, cls._TOKENIZER_CLASS).from_pretrained(snapshot)

    def __init__(self, model_name='FreakingPotato/RNAElectra', device='auto'):
        from huggingface_hub import snapshot_download
        from huggingface_hub.constants import HF_HUB_OFFLINE
        from transformers import ModernBertModel
        os.environ.setdefault('HF_ENDPOINT', 'https://huggingface.co')
        snapshot = model_name if os.path.isdir(model_name) else snapshot_download(model_name, local_files_only=HF_HUB_OFFLINE)
        self._tokenizer = self._load_tokenizer(snapshot)
        self._model = ModernBertModel.from_pretrained(snapshot, config=self._load_config(snapshot), attn_implementation='eager')
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self._device = torch.device(device)
        self._model = self._model.to(self._device).eval()
        vocab = self._tokenizer.get_vocab()
        self._base_token_ids = [vocab['A'], vocab['C'], vocab['G'], vocab['T']]
        self._mask_token_id = self._tokenizer.mask_token_id
        if self._model.config.num_hidden_layers != len(self._model.layers):
            raise RuntimeError('RNAElectra layer count disagrees with its config')
        for layer in self._model.layers:
            local = getattr(layer.attn, 'local_attention', None)
            sliding = getattr(layer.attn, 'sliding_window', None)
            if local not in (None, (-1, -1)) or sliding is not None:
                raise RuntimeError('RNAElectra loaded with a windowed-attention layer; this wrapper assumes the all-global release (see module docstring).')

    def _normalize(self, sequence):
        """Spell T-native. The tokenizer maps U->T itself, so this is inert;"""
        return sequence.upper().replace('U', 'T')

    def _hidden_states(self, out):
        """Hidden states with the top layer normalised to post-``final_norm``."""
        return tuple(out.hidden_states[:-1]) + (out.last_hidden_state,)

    def get_embeddings(self, sequence, layers=None):
        inputs = self._tokenize(sequence)
        L = len(sequence)
        offset = self._prefix(inputs)
        with torch.no_grad():
            out = self._model(**inputs, output_hidden_states=True)
        hidden_states = self._hidden_states(out)
        if layers is None:
            layers = list(range(len(hidden_states)))
        end = offset + L
        return {l: hidden_states[l][0, offset:end, :].detach().cpu().numpy() for l in layers}

    def get_embeddings_batch(self, sequences, layers=None):
        normalized = [self._normalize(sequence) for sequence in sequences]
        inputs = self._tokenizer(normalized, return_tensors='pt', padding=True)
        inputs = {key: value.to(self._device) for key, value in inputs.items()}
        with torch.no_grad():
            out = self._model(**inputs, output_hidden_states=True)
        hidden_states = self._hidden_states(out)
        if layers is None:
            layers = list(range(len(hidden_states)))
        offset = self._read_prefix
        return [{layer: hidden_states[layer][idx, offset:offset + len(sequence), :].detach().cpu().numpy() for layer in layers} for idx, sequence in enumerate(normalized)]

    def get_logits(self, sequence):
        raise NotImplementedError('RNAElectra ships only the ELECTRA discriminator encoder: the checkpoint has no masked-LM or token-classification head, so per-position base logits are undefined. Use get_attention() or get_embeddings().')

    def get_masked_log_probs(self, sequence, mask_pos):
        raise NotImplementedError('RNAElectra has no masked-LM head (ELECTRA discriminator only); masked-position log-probabilities are undefined. Use get_attention() or get_embeddings().')

    @property
    def num_layers(self):
        return self._model.config.num_hidden_layers

    @property
    def num_heads(self):
        return self._model.config.num_attention_heads

    @property
    def head_dim(self):
        return self._model.config.hidden_size // self._model.config.num_attention_heads

    @property
    def name(self):
        return 'RNAElectra'

    def _get_self_attn(self, layer_idx):
        return self._model.layers[layer_idx].attn

    @property
    def _out_proj_attr(self):
        return 'Wo'
