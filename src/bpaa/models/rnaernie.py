"""rnaernie model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
import torch
from .multimolecule import _MultiMoleculeModel

class RNAErnieModel(_MultiMoleculeModel):
    """RNAErnie wrapper (multimolecule port of the PaddlePaddle checkpoint, 86M params)."""

    def __init__(self, model_name='multimolecule/rnaernie', device='auto'):
        from multimolecule import RnaErnieForMaskedLM
        super().__init__(model_name, RnaErnieForMaskedLM, device)
        self._assert_tied()

    def _assert_tied(self):
        """Fail loudly if ``lm_head.decoder`` did not inherit the embedding rows."""
        word_embeddings = self._model.model.embeddings.word_embeddings.weight
        decoder = self._model.lm_head.decoder.weight
        if decoder.data_ptr() != word_embeddings.data_ptr() and (not torch.equal(decoder, word_embeddings)):
            raise RuntimeError("RNAErnie loaded with an untied lm_head.decoder: the checkpoint ships no lm_head.decoder.weight, so it must share storage with model.embeddings.word_embeddings, and every logit read-out is otherwise random. Check transformers' weight-tying API.")

    def _check_length(self, sequence):
        limit = self._model.config.max_position_embeddings - 2
        if len(sequence) > limit:
            raise ValueError(f"Sequence of {len(sequence)} nt is over {self.name}'s limit of {limit} nt ({limit + 2} learned positions incl. <cls>/<eos>)")

    def _tokenize(self, sequence):
        self._check_length(sequence)
        return super()._tokenize(sequence)

    def get_embeddings_batch(self, sequences, layers=None):
        for sequence in sequences:
            self._check_length(sequence)
        return super().get_embeddings_batch(sequences, layers=layers)

    @property
    def num_layers(self):
        return self._model.config.num_hidden_layers

    @property
    def num_heads(self):
        return self._model.config.num_attention_heads

    @property
    def name(self):
        return 'RNAErnie'
