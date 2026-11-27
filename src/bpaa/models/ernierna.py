"""ernierna model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
import contextlib
from .multimolecule import _MultiMoleculeModel

class ErnieRNAModel(_MultiMoleculeModel):
    """ERNIE-RNA wrapper (structure-enhanced RNA language model, 86M params)."""

    def __init__(self, model_name='multimolecule/ernierna', device='auto'):
        from multimolecule import ErnieRnaForMaskedLM
        super().__init__(model_name, ErnieRnaForMaskedLM, device)

    @property
    def num_layers(self):
        return 12

    @property
    def num_heads(self):
        return 12

    @property
    def name(self):
        return 'ERNIE-RNA'

    @contextlib.contextmanager
    def bias_ablation(self):
        """Zero ERNIE's injected Watson-Crick attention bias for the duration."""
        proj = self._model.model.pairwise_bias_proj

        def zero_out(module, inputs, output):
            return output * 0.0
        handle = proj.register_forward_hook(zero_out)
        try:
            yield
        finally:
            handle.remove()
