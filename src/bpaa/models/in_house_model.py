"""in_house model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
from bpaa.paths import checkpoint_root, configured_path
import contextlib
from functools import cached_property, lru_cache
import hashlib
import json
from pathlib import Path
import torch
from .base import RNAModelBase
from ._utils import registered_hooks, resolve_device
from .in_house import InHouseConfig, load_in_house
IN_HOUSE_ARTIFACT_MANIFEST = Path(__file__).with_name('in_house') / 'artifacts.json'
IN_HOUSE_VARIANT_FOLDERS = {'rope': 'baseline', 'absolute': 'absolute', 'pairwise-all': 'prior_recurrence', 'pairwise-single': 'single_recurrent_channel', 'pairwise-all-zero': 'recurrence_only', 'one-head': 'one_head', 'lower-window': 'lower_window', 'upper-window': 'upper_window', 'ddl': 'ddl', 'attnres-block2': 'attnres_block2'}

def in_house_artifact_root():
    """Resolve the portable artifact root at call time, including env overrides."""
    return configured_path('BPAA_IN_HOUSE_ROOT', checkpoint_root())

def in_house_inference_files():
    """in_house inference source files."""
    return (Path(__file__).resolve(), *sorted(Path(__file__).with_name('in_house').glob('*.py')))

@lru_cache(maxsize=1)
def _artifact_metadata_index():
    manifest = json.loads(IN_HOUSE_ARTIFACT_MANIFEST.read_text())
    if manifest['schema_version'] != 1:
        raise ValueError('Unsupported in_house checkpoint manifest schema.')
    return {row['weight_sha256']: row for row in manifest['artifacts']}

def get_in_house_artifact_metadata(checkpoint_path, sha256=None):
    if sha256 is None:
        digest = hashlib.sha256()
        with Path(checkpoint_path).open('rb') as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(chunk)
        sha256 = digest.hexdigest()
    row = _artifact_metadata_index().get(sha256)
    return dict(row) if row is not None else None

class InHouseModel(RNAModelBase):
    _DEFAULT_CKPT = str(in_house_artifact_root() / 'baseline/model.safetensors')
    _DEFAULT_CONFIG = str(in_house_artifact_root() / 'baseline/config.json')
    _ABS_CKPT = str(in_house_artifact_root() / 'absolute/model.safetensors')
    _ABS_CONFIG = str(in_house_artifact_root() / 'absolute/config.json')
    supports_special_attention = True
    n_special_prefix = 1
    n_special_suffix = 1

    def __init__(self, checkpoint_path=None, config_path=None, device='auto', variant='rope'):
        if variant not in IN_HOUSE_VARIANT_FOLDERS:
            raise ValueError(f'variant must be one of {tuple(IN_HOUSE_VARIANT_FOLDERS)}, got {variant!r}')
        folder = in_house_artifact_root() / IN_HOUSE_VARIANT_FOLDERS[variant]
        checkpoint_path = checkpoint_path if checkpoint_path is not None else folder / 'model.safetensors'
        config_path = config_path if config_path is not None else folder / 'config.json'
        for path, label in ((checkpoint_path, 'checkpoint'), (config_path, 'config')):
            if not Path(path).is_file():
                raise FileNotFoundError(f'in_house {label} not found: {path}. Supply checkpoint_path/config_path or set BPAA_IN_HOUSE_ROOT to the in_house weights directory.')
        self._checkpoint_path = str(Path(checkpoint_path).resolve())
        self._config_path = str(Path(config_path).resolve())
        config = InHouseConfig.from_file(self._config_path)
        expected_position = 'absolute' if variant == 'absolute' else 'rope'
        expected_pairwise = {'rope': (False, None, False), 'absolute': (False, None, False), 'pairwise-all': (True, 'all', False), 'pairwise-single': (True, 'single', False), 'pairwise-all-zero': (True, 'all', True), 'one-head': (False, None, False), 'lower-window': (True, 'all', True), 'upper-window': (True, 'all', True), 'ddl': (True, 'all', True), 'attnres-block2': (False, None, False)}[variant]
        mode = config.pairwise_bias_mode if config.pairwise_bias else None
        if config.position_embedding_type != expected_position:
            raise RuntimeError(f'in_house variant={variant!r} expects position_embedding_type={expected_position!r}, got {config.position_embedding_type!r} in {self._config_path}')
        if (config.pairwise_bias, mode, config.pairwise_prior_zero) != expected_pairwise:
            raise RuntimeError(f"in_house variant={variant!r} disagrees with the config's prior/recurrence settings.")
        if variant == 'one-head' and config.num_attention_heads != 1:
            raise RuntimeError('The one-head variant requires num_attention_heads=1.')
        if variant == 'lower-window' and (not (config.pairwise_start_layer == 0 and 0 < config.pairwise_end_layer < config.num_hidden_layers)):
            raise RuntimeError('The lower-window variant requires recurrence confined to early layers.')
        if variant == 'upper-window' and (not (config.pairwise_start_layer > 0 and config.pairwise_end_layer == 0)):
            raise RuntimeError('The upper-window variant requires recurrence confined to late layers.')
        self._device = resolve_device(device)
        self._model, self._tokenizer = load_in_house(self._checkpoint_path, self._config_path, self._device)
        self._base_token_ids = list(self._tokenizer.base_token_ids)
        self._pad_token_id = self._tokenizer.pad_token_id
        self._mask_token_id = self._tokenizer.mask_token_id
        self._pos_type, self._pairwise_mode = (config.position_embedding_type, mode)
        self._final_norm_last_layer = False

    @property
    def inference_code_paths(self):
        return in_house_inference_files()

    @cached_property
    def artifact_metadata(self):
        return get_in_house_artifact_metadata(self._checkpoint_path)

    @staticmethod
    def _cfg_get(cfg, key, default):
        return cfg.get(key, default) if isinstance(cfg, dict) else getattr(cfg, key, default)

    @property
    def position_embedding_type(self):
        return self._pos_type

    @property
    def pairwise_bias_mode(self):
        return self._pairwise_mode

    @property
    def num_layers(self):
        return self._model.config.num_hidden_layers

    @property
    def num_heads(self):
        return self._model.config.num_attention_heads

    @property
    def head_dim(self):
        return self._model.config.hidden_size // self.num_heads

    @property
    def name(self):
        return 'in_house'

    def _get_self_attn(self, layer_idx):
        return self._model.transformer_encoder[layer_idx]

    @property
    def _out_proj_attr(self):
        return 'wo'

    def _tokenize(self, sequence):
        return self._tokenizer.encode_bases(sequence).unsqueeze(0).to(self._device)

    def _forward(self, base_ids, output_hidden_states=False, output_attentions=False):
        return self._model(base_ids, output_hidden_states=output_hidden_states, output_attentions=output_attentions)

    def _force_sdpa_attention(self):
        """Use the SDPA attention path."""
        return contextlib.nullcontext()

    def bias_ablation(self):
        return self._model.bias_ablation()

    def reset_recurrence(self):
        return self._model.reset_recurrence()

    def set_final_norm_last_layer(self, enabled=True):
        if not self._model.config.layer_norm_before_last_layer:
            raise RuntimeError('This checkpoint has no final decoder normalization.')
        self._final_norm_last_layer = bool(enabled)

    def _padded_batch(self, sequences):
        if not sequences:
            raise ValueError('A in_house batch must contain at least one sequence.')
        tokens = [self._tokenizer.encode_bases(sequence) for sequence in sequences]
        ids = torch.full((len(tokens), max((len(row) for row in tokens))), self._pad_token_id, dtype=torch.long, device=self._device)
        mask = torch.full(ids.shape, -torch.inf, dtype=torch.float32, device=self._device)
        for index, row in enumerate(tokens):
            ids[index, :len(row)] = row.to(self._device)
            mask[index, :len(row)] = 0
        return ([len(sequence) for sequence in sequences], ids, mask)

    def _embedding_states(self, base_ids, output):
        hidden = [self._model.base_encoder(base_ids), *output.hidden_states]
        if self._final_norm_last_layer:
            hidden[-1] = self._model.layer_norm_2(hidden[-1])
        return hidden

    def get_attention(self, sequence, include_special=False):
        with torch.no_grad():
            output = self._forward(self._tokenize(sequence), output_attentions=True)
        attention = torch.stack(output.attentions)[:, 0].cpu().numpy()
        return attention if include_special else attention[:, :, 1:len(sequence) + 1, 1:len(sequence) + 1]

    def get_logits(self, sequence):
        with torch.no_grad():
            logits = self._forward(self._tokenize(sequence)).logits
        return logits[0, 1:len(sequence) + 1, self._base_token_ids].cpu().numpy()

    def get_masked_log_probs(self, sequence, mask_pos):
        if not 0 <= mask_pos < len(sequence):
            raise ValueError('mask_pos is outside the RNA sequence.')
        ids = self._tokenize(sequence)
        ids[0, mask_pos + 1] = self._mask_token_id
        with torch.no_grad():
            probabilities = self._forward(ids).logits.log_softmax(-1)
        return probabilities[0, mask_pos + 1, self._base_token_ids].cpu().numpy()

    def get_embeddings(self, sequence, layers=None):
        layers = list(range(self.num_layers + 1)) if layers is None else list(layers)
        ids = self._tokenize(sequence)
        with torch.no_grad():
            hidden = self._embedding_states(ids, self._forward(ids, output_hidden_states=True))
        return {layer: hidden[layer][0, 1:len(sequence) + 1].cpu().numpy() for layer in layers}

    def get_embeddings_batch(self, sequences, layers=None):
        layers = list(range(self.num_layers + 1)) if layers is None else list(layers)
        lengths, ids, mask = self._padded_batch(sequences)
        with torch.no_grad():
            hidden = self._embedding_states(ids, self._model(ids, mask, output_hidden_states=True))
        return [{layer: hidden[layer][index, 1:length + 1].cpu().numpy() for layer in layers} for index, length in enumerate(lengths)]
