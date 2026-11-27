"""mprna model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
import os
import sys
import types
import torch
from .hf import HFMaskedLMModel, PaddedBatchEmbeddings

class MPRNAModel(PaddedBatchEmbeddings, HFMaskedLMModel):
    """MP-RNA wrapper (multi-species RNA LM, 186M params)."""
    supports_special_attention = True
    n_special_prefix = 1
    n_special_suffix = 1
    _REMOTE_CLASS = 'modeling_omnigenome.OmniGenomeForMaskedLM'
    _TIE_TARGET = 'lm_head.decoder.weight'
    _TIE_SOURCE = 'OmniGenome.embeddings.word_embeddings.weight'
    _CONFIG_DEFAULTS = {'is_decoder': False, 'add_cross_attention': False, 'tie_word_embeddings': True}

    @staticmethod
    def _shim_import_scan():
        """Satisfy HF's import check for two dependencies on dead code paths."""
        import transformers.pytorch_utils as ptu
        if not hasattr(ptu, 'find_pruneable_heads_and_indices'):

            def find_pruneable_heads_and_indices(heads, n_heads, head_size, already_pruned_heads):
                mask = torch.ones(n_heads, head_size)
                heads = set(heads) - already_pruned_heads
                for head in heads:
                    head = head - sum((1 if h < head else 0 for h in already_pruned_heads))
                    mask[head] = 0
                mask = mask.view(-1).contiguous().eq(1)
                return (heads, torch.arange(len(mask))[mask].long())
            ptu.find_pruneable_heads_and_indices = find_pruneable_heads_and_indices
        try:
            import ViennaRNA
        except ImportError:
            stub = types.ModuleType('ViennaRNA')

            def _missing(attr):
                if attr.startswith('__') and attr.endswith('__'):
                    raise AttributeError(attr)
                raise ImportError(f"MP-RNA's RNA-design code path needs the real ViennaRNA package (attribute {attr!r} requested); bpaa stubs the import only so the masked-LM read-outs can load. Run `pip install ViennaRNA` to use it.")
            stub.__getattr__ = _missing
            sys.modules['ViennaRNA'] = stub

    @classmethod
    def _prepare_remote_code(cls, model_name):
        """Resolve the remote masked-LM class and bridge the transformers-5 gaps."""
        from transformers import PreTrainedModel
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        model_cls = get_class_from_dynamic_module(cls._REMOTE_CLASS, model_name)
        if not hasattr(PreTrainedModel, 'get_head_mask'):

            def get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
                if head_mask is None:
                    return [None] * num_hidden_layers
                if head_mask.dim() == 1:
                    head_mask = head_mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1).expand(num_hidden_layers, -1, -1, -1, -1)
                elif head_mask.dim() == 2:
                    head_mask = head_mask.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
                head_mask = head_mask.to(dtype=self.dtype)
                if is_attention_chunked:
                    head_mask = head_mask.unsqueeze(-1)
                return head_mask
            remote_module = sys.modules[model_cls.__module__]
            remote_module.OmniGenomePreTrainedModel.get_head_mask = get_head_mask
        if hasattr(PreTrainedModel, 'get_expanded_tied_weights_keys'):
            model_cls._tied_weights_keys = {cls._TIE_TARGET: cls._TIE_SOURCE}
            if not getattr(model_cls, '_bpaa_post_init_patched', False):
                original_init = model_cls.__init__

                def patched_init(self, config, *args, **kwargs):
                    original_init(self, config, *args, **kwargs)
                    self.post_init()
                model_cls.__init__ = patched_init
                model_cls._rnass_post_init_patched = True
        return model_cls

    def _assert_tied(self):
        """Fail loudly if ``lm_head.decoder`` did not inherit the embedding rows."""
        word_embeddings = self._model.OmniGenome.embeddings.word_embeddings.weight
        decoder = self._model.lm_head.decoder.weight
        if decoder.data_ptr() != word_embeddings.data_ptr() and (not torch.equal(decoder, word_embeddings)):
            raise RuntimeError("MP-RNA loaded with an untied lm_head.decoder: the checkpoint ships no lm_head.decoder.weight, so it must share storage with OmniGenome.embeddings.word_embeddings, and every logit read-out is otherwise random. Check transformers' weight-tying API against MPRNAModel._prepare_remote_code.")

    def __init__(self, model_name='yangheng/MP-RNA', device='auto'):
        from transformers import AutoConfig, AutoModelForMaskedLM, AutoTokenizer
        os.environ.setdefault('HF_ENDPOINT', 'https://huggingface.co')
        self._shim_import_scan()
        self._prepare_remote_code(model_name)
        config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
        for attr, value in self._CONFIG_DEFAULTS.items():
            if not hasattr(config, attr):
                setattr(config, attr, value)
        self._tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self._model = AutoModelForMaskedLM.from_pretrained(model_name, config=config, trust_remote_code=True)
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self._device = torch.device(device)
        self._model = self._model.to(self._device).eval()
        self._assert_tied()
        vocab = self._tokenizer.get_vocab()
        self._base_token_ids = [vocab['A'], vocab['C'], vocab['G'], vocab['U']]
        self._mask_token_id = self._tokenizer.mask_token_id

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
        return 'MP-RNA'

    def _get_self_attn(self, layer_idx):
        return self._model.OmniGenome.encoder.layer[layer_idx].attention

    @property
    def _out_proj_attr(self):
        return 'output.dense'
