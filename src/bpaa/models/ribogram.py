"""ribogram model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
import hashlib
import importlib.util
import os
import sys
from numbers import Integral
from pathlib import Path
import torch
from .base import RNAModelBase
RIBOGRAM_SRC_DEFAULT = model_root('ribogram')

def _load_backend(source_path):
    """Import the official package privately, preserving relative imports."""
    source = Path(source_path).expanduser().resolve()
    package = source / 'ribogram'
    if not (package / '__init__.py').is_file():
        raise FileNotFoundError(f"RiboGRAM source package not found at {package}. See README.md. or set source_path / BPAA_RIBOGRAM_SRC to the directory containing the author's ribogram/ package. See README.md.")
    name = '_bpaa_ribogram_' + hashlib.sha256(str(source).encode()).hexdigest()[:16]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, package / '__init__.py', submodule_search_locations=[str(package)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            for key in list(sys.modules):
                if key == name or key.startswith(name + '.'):
                    del sys.modules[key]
            raise
    return sys.modules[name]

class RiboGRAMModel(RNAModelBase):
    """Official RiboGRAM MLM (12 layers, 20 heads, hidden dimension 1280)."""
    supports_special_attention = True
    n_special_prefix = 1
    n_special_suffix = 1

    def __init__(self, checkpoint_path=None, source_path=None, device='auto', architecture='RiboGRAM', model_config=None):
        source = Path(source_path or os.environ.get('BPAA_RIBOGRAM_SRC', RIBOGRAM_SRC_DEFAULT)).expanduser()
        backend = _load_backend(source)
        architecture = backend.Architecture.parse(architecture)
        if not architecture.is_base_model:
            raise ValueError('RiboGRAMModel supports RiboGRAM, PLM-CDS and PLM-mRNA only; interaction checkpoints require paired inputs.')
        self._architecture = architecture.value
        checkpoint = checkpoint_path or os.environ.get('BPAA_RIBOGRAM_CHECKPOINT')
        checkpoint = Path(checkpoint).expanduser() if checkpoint else source / 'checkpoints' / f'{self._architecture}.pkl'
        if checkpoint.is_dir():
            checkpoint = checkpoint / f'{self._architecture}.pkl'
        if not checkpoint.is_file():
            raise FileNotFoundError(f'RiboGRAM checkpoint not found: {checkpoint}. See README.md. --with-weights or pass checkpoint_path. See README.md.')
        self._checkpoint_path = str(checkpoint.resolve())
        self._source_path = str(source.resolve())
        self._alphabet, self._batch_converter, self._model = backend.load_model_and_alphabet(checkpoint, architecture=architecture, strict=True, weights_only=True, model_config=backend.ModelConfig(**model_config or {}))
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self._device = torch.device(device)
        self._model = self._model.to(self._device).eval()
        self._base_token_ids = [self._alphabet.get_idx(base) for base in 'ACGU']
        self._mask_token_id = self._alphabet.mask_idx

    @staticmethod
    def _normalize(sequence):
        if not isinstance(sequence, str) or not sequence:
            raise ValueError('RiboGRAM expects a nonempty RNA sequence string')
        normalized = sequence.upper().replace('T', 'U')
        if not normalized.isascii() or not normalized.isalpha():
            raise ValueError('RiboGRAM sequences must contain nucleotide letters only; whitespace, gaps and literal special tokens change RNA offsets')
        return normalized

    def _tokenize(self, sequence):
        sequence = self._normalize(sequence)
        _, _, tokens = self._batch_converter([('rna', sequence)])
        return tokens.to(self._device)

    def _layers(self, layers):
        layers = list(range(self.num_layers + 1)) if layers is None else list(layers)
        if any((not isinstance(layer, Integral) or isinstance(layer, bool) or (not 0 <= layer <= self.num_layers) for layer in layers)):
            raise ValueError(f'Embedding layers must be integers in 0..{self.num_layers}')
        return layers

    def get_attention(self, sequence, include_special=False):
        tokens = self._tokenize(sequence)
        with torch.no_grad():
            out = self._model(tokens, need_head_weights=True)
        attention = out['attentions'][0].detach().float().cpu().numpy()
        if include_special:
            return attention
        return attention[:, :, 1:len(sequence) + 1, 1:len(sequence) + 1]

    def get_logits(self, sequence):
        tokens = self._tokenize(sequence)
        with torch.no_grad():
            out = self._model(tokens)
        return out['logits'][0, 1:len(sequence) + 1, self._base_token_ids].detach().float().cpu().numpy()

    def get_masked_log_probs(self, sequence, mask_pos):
        tokens = self._tokenize(sequence)
        if not isinstance(mask_pos, Integral) or isinstance(mask_pos, bool) or (not 0 <= mask_pos < len(sequence)):
            raise ValueError('mask_pos must be a 0-based integer within the RNA sequence')
        tokens[0, int(mask_pos) + 1] = self._mask_token_id
        with torch.no_grad():
            out = self._model(tokens)
        log_probs = out['logits'][0, int(mask_pos) + 1].float().log_softmax(-1)
        return log_probs[self._base_token_ids].detach().cpu().numpy()

    def get_embeddings(self, sequence, layers=None):
        layers = self._layers(layers)
        tokens = self._tokenize(sequence)
        with torch.no_grad():
            out = self._model(tokens, repr_layers=layers)
        return {layer: out['hidden_representations'][layer][0, 1:len(sequence) + 1].detach().float().cpu().numpy() for layer in layers}

    def get_embeddings_batch(self, sequences, layers=None):
        layers = self._layers(layers)
        sequences = [self._normalize(sequence) for sequence in sequences]
        if not sequences:
            return []
        _, _, tokens = self._batch_converter(list(enumerate(sequences)))
        with torch.no_grad():
            out = self._model(tokens.to(self._device), repr_layers=layers)
        return [{layer: out['hidden_representations'][layer][index, 1:len(sequence) + 1].detach().float().cpu().numpy() for layer in layers} for index, sequence in enumerate(sequences)]

    @property
    def num_layers(self):
        return self._model.num_layers

    @property
    def num_heads(self):
        return self._model.attention_heads

    @property
    def head_dim(self):
        return self._model.embed_dim // self.num_heads

    @property
    def name(self):
        return self._architecture

    def _get_self_attn(self, layer_idx):
        return self._model.layers[layer_idx].self_attn

    @property
    def _out_proj_attr(self):
        return 'out_proj'
