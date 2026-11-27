"""hf model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
import torch
from .base import RNAModelBase

class HFMaskedLMModel(RNAModelBase):
    """Masked-LM read-outs over a HuggingFace-style encoder."""
    _read_prefix = 1
    _tokenizer_kwargs = {}

    def _prefix(self, inputs):
        """Index at which ``inputs``' RNA block starts."""
        return self._read_prefix

    @property
    def _encoder(self):
        """Module to run for hidden states; the masked-LM model by default."""
        return self._model

    def _normalize(self, sequence):
        """Spelling this model's tokenizer expects; RNA (T->U) for the family."""
        return sequence.upper().replace('T', 'U')

    def _tokenize(self, sequence):
        seq = self._normalize(sequence)
        inputs = self._tokenizer(seq, return_tensors='pt', **self._tokenizer_kwargs)
        return {k: v.to(self._device) for k, v in inputs.items()}

    def get_attention(self, sequence, include_special=False):
        inputs = self._tokenize(sequence)
        L = len(sequence)
        offset = self._prefix(inputs)
        with torch.no_grad():
            out = self._model(**inputs, output_attentions=True)
        attn = torch.stack(out.attentions).detach().cpu().numpy()[:, 0]
        if include_special:
            return attn
        end = offset + L
        return attn[:, :, offset:end, offset:end]

    def get_logits(self, sequence):
        inputs = self._tokenize(sequence)
        L = len(sequence)
        offset = self._prefix(inputs)
        with torch.no_grad():
            out = self._model(**inputs)
        logits = out.logits[0].detach().cpu().numpy()
        end = offset + L
        return logits[offset:end, :][:, self._base_token_ids]

    def get_masked_log_probs(self, sequence, mask_pos):
        inputs = self._tokenize(sequence)
        offset = self._prefix(inputs)
        inputs['input_ids'][0, mask_pos + offset] = self._mask_token_id
        with torch.no_grad():
            out = self._model(**inputs)
        logits = out.logits[0]
        log_probs = torch.log_softmax(logits, dim=-1)
        return log_probs[mask_pos + offset, self._base_token_ids].cpu().numpy()

    def get_embeddings(self, sequence, layers=None):
        inputs = self._tokenize(sequence)
        L = len(sequence)
        offset = self._prefix(inputs)
        with torch.no_grad():
            out = self._encoder(**inputs, output_hidden_states=True)
        hidden_states = out.hidden_states
        if layers is None:
            layers = list(range(len(hidden_states)))
        end = offset + L
        return {l: hidden_states[l][0, offset:end, :].detach().cpu().numpy() for l in layers}

class PaddedBatchEmbeddings:
    """Opt-in true batched ``get_embeddings_batch`` for the HF masked-LM family."""

    def get_embeddings_batch(self, sequences, layers=None):
        normalized = [self._normalize(sequence) for sequence in sequences]
        inputs = self._tokenizer(normalized, return_tensors='pt', padding=True)
        inputs = {key: value.to(self._device) for key, value in inputs.items()}
        with torch.no_grad():
            out = self._model(**inputs, output_hidden_states=True)
        hidden_states = out.hidden_states
        if layers is None:
            layers = list(range(len(hidden_states)))
        offset = self._read_prefix
        return [{layer: hidden_states[layer][idx, offset:offset + len(sequence), :].detach().cpu().numpy() for layer in layers} for idx, sequence in enumerate(normalized)]
