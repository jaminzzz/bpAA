"""rnamsm model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
import contextlib
import warnings
from types import MethodType
import torch
from .multimolecule import _MultiMoleculeModel
from ._utils import registered_hooks

class RnaMsmModel(_MultiMoleculeModel):
    """RNA-MSM with explicit alignment context."""

    def __init__(self, model_name='multimolecule/rnamsm', device='auto', msa_lookup=None, msa_max_depth=None):
        from multimolecule import RnaMsmForMaskedLM
        super().__init__(model_name, RnaMsmForMaskedLM, device)
        self._msa_lookup = msa_lookup or {}
        self.msa_max_depth = msa_max_depth
        self.msa_hits = 0
        self.msa_misses = 0

    def _lookup_msa(self, sequence):
        """Return the (1+num_context, L) char matrix for ``sequence``, or None."""
        if not self._msa_lookup:
            raise ValueError("RNA-MSM requires msa_lookup.")
        key = sequence.upper().replace('T', 'U')
        context_rows = self._msa_lookup.get(key)
        if context_rows is None:
            self.msa_misses += 1
            raise ValueError("No MSA context for this sequence.")
        self.msa_hits += 1
        hard_cap = self._model.config.max_position_embeddings
        depth = min(hard_cap, self.msa_max_depth) if self.msa_max_depth else hard_cap
        return [key] + list(context_rows)[:depth - 1]

    def _tokenize_msa(self, rows):
        """Tokenize a ``(num_rows, L)`` char matrix into 3D ``(1, num_rows, L)`` ids."""
        per_row = [self._tokenizer(r, return_tensors='pt')['input_ids'][0] for r in rows]
        input_ids = torch.stack(per_row).unsqueeze(0)
        attention_mask = input_ids.ne(self._tokenizer.pad_token_id)
        return {'input_ids': input_ids.to(self._device), 'attention_mask': attention_mask.to(self._device)}

    @property
    def num_layers(self):
        return self._model.config.num_hidden_layers

    @property
    def num_heads(self):
        return self._model.config.num_attention_heads

    @property
    def name(self):
        return 'RNA-MSM'

    def _get_self_attn(self, layer_idx):
        return self._model.model.encoder.layer[layer_idx].row_self_attention.layer

    @property
    def _out_proj_attr(self):
        return 'out_proj'

    @contextlib.contextmanager
    def _quiet(self):
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Single sequence input detected', category=UserWarning)
            yield

    @contextlib.contextmanager
    def _discard_column_attention(self):
        """Keep column updates exact, without concatenating unused column maps."""
        originals = []

        def forward(module, hidden_states, attention_mask=None, key_padding_mask=None):
            num_rows, num_cols, _, _ = hidden_states.size()
            if num_rows * num_cols <= module.max_tokens_per_msa:
                output, _ = module.compute_attention_update(hidden_states, attention_mask, key_padding_mask)
                return (output, None)
            max_cols = max(1, module.max_tokens_per_msa // num_rows)
            contexts = []
            for start in range(0, num_cols, max_cols):
                mask = key_padding_mask[:, :, start:start + max_cols] if key_padding_mask is not None else None
                output, _ = module.compute_attention_update(hidden_states[:, start:start + max_cols], attention_mask, mask)
                contexts.append(output)
            return (torch.cat(contexts, 1), None)
        try:
            for layer in self._model.model.encoder.layer:
                module = layer.column_self_attention.layer
                originals.append((module, module.forward))
                module.forward = MethodType(forward, module)
            yield
        finally:
            for module, original in originals:
                module.forward = original

    def get_attention(self, sequence, include_special=False):
        L = len(sequence)
        rows = self._lookup_msa(sequence)
        if rows is not None:
            inputs = self._tokenize_msa(rows)
        else:
            inputs = self._tokenize(sequence)
        captured = [None] * self.num_layers
        with registered_hooks() as handles, torch.no_grad(), self._quiet(), self._discard_column_attention():
            for idx, layer in enumerate(self._model.model.encoder.layer):

                def capture(_module, _args, output, idx=idx):
                    captured[idx] = output[1].detach().permute(1, 0, 2, 3).cpu()
                handles.append(layer.row_self_attention.register_forward_hook(capture))
            self._model.model(**inputs, output_attentions=False)
        attn = torch.stack(captured).numpy()[:, 0]
        if include_special:
            return attn
        return attn[:, :, 1:L + 1, 1:L + 1]

    def get_logits(self, sequence):
        rows = self._lookup_msa(sequence)
        if rows is None:
            raise ValueError('Missing RNA-MSM alignment context.')
        with torch.no_grad(), self._quiet(), self._discard_column_attention():
            output = self._model(**self._tokenize_msa(rows))
        return output.logits[0, 0, 1:len(sequence) + 1, self._base_token_ids].float().cpu().numpy()

    def get_masked_log_probs(self, sequence, mask_pos):
        if not 0 <= mask_pos < len(sequence):
            raise ValueError('Mask position is outside the sequence.')
        inputs = self._tokenize_msa(self._lookup_msa(sequence))
        inputs['input_ids'][0, 0, mask_pos + 1] = self._tokenizer.mask_token_id
        with torch.no_grad(), self._quiet(), self._discard_column_attention():
            output = self._model(**inputs)
        return output.logits[0, 0, mask_pos + 1].log_softmax(-1)[self._base_token_ids].float().cpu().numpy()

    def get_embeddings(self, sequence, layers=None):
        L = len(sequence)
        rows = self._lookup_msa(sequence)
        if rows is not None:
            inputs = self._tokenize_msa(rows)
        else:
            inputs = self._tokenize(sequence)
        with torch.no_grad(), self._quiet():
            out = self._model(**inputs, output_hidden_states=True)
        hidden_states = out.hidden_states
        if layers is None:
            layers = list(range(len(hidden_states)))
        return {l: hidden_states[l][0, 0, 1:L + 1, :].detach().cpu().numpy() for l in layers}

    def get_embeddings_batch(self, sequences, layers=None):
        return [self.get_embeddings(sequence, layers=layers) for sequence in sequences]
