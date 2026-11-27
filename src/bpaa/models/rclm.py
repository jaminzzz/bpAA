"""rclm model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
import contextlib
import os
import sys
from types import SimpleNamespace
import numpy as np
import torch
from .base import RNAModelBase
from ._utils import normalize_rna, quiet_stdout, resolve_device

def _msarow_qk_bias(msa, m, z):
    """Pre-nonlinearity MSARow components, matching ``EvoMSA.MSARow.forward``."""
    N, L, _ = m.shape
    m_norm = msa.norm1(m)
    shape = (N, L, msa.N_head, msa.c)
    q = msa.qlinear(m_norm).reshape(shape)
    k = msa.klinear(m_norm).reshape(shape)
    v = msa.vlinear(m_norm).reshape(shape)
    g = torch.sigmoid(msa.glinear(m_norm)).reshape(shape)
    qk = torch.einsum('bqhc,bvhc->bqvh', q, k) * msa.sq_c
    b = msa.zlinear(msa.norm_z(z))
    return (qk, b, v, g)

def _msarow_finish(msa, att, v, g):
    """Post-softmax tail of ``MSARow.forward``: ``o = olinear(einsum(att,v)*g)``."""
    N, L, H, c = v.shape
    o = torch.einsum('bqvh,bvhc->bqhc', att, v) * g
    return msa.olinear(o.reshape(N, L, -1))

class RCLMModel(RNAModelBase):
    """DRfold2 RNA Composite Language Model wrapper."""
    _code = {'A': 0, 'G': 1, 'C': 2, 'U': 3, 'a': 0, 'g': 1, 'c': 2, 'u': 3, 'T': 3, 't': 3, '-': 4}

    def __init__(self, weight_path=str(model_root('rclm') / 'epoch_67000'), cfg_dir=str(source_root('rclm') / 'cfg_95'), device='auto'):
        self._device = resolve_device(device)
        self._cfg_dir = os.path.abspath(cfg_dir)
        self._weight_path = os.path.abspath(weight_path)
        if not os.path.isdir(self._cfg_dir):
            raise FileNotFoundError(f'RCLM cfg_dir does not exist: {self._cfg_dir}')
        if not os.path.isfile(self._weight_path):
            raise FileNotFoundError(f'RCLM weight file does not exist: {self._weight_path}')
        from ._rclm_backend import load_backend
        Model = load_backend(self._cfg_dir)
        self._config = {'s_in_dim': 5, 'z_in_dim': 2, 's_dim': 512, 'z_dim': 128, 'N_elayers': 18}
        with quiet_stdout():
            self._model = Model.RNA2nd(self._config)
        state = torch.load(self._weight_path, map_location='cpu')
        self._missing_keys, self._unexpected_keys = self._model.load_state_dict(state, strict=False)
        self._model.to(self._device).eval()
        self._base_token_ids = [0, 2, 1, 3]
        self._mask_token_id = self._code['-']
        self._model.config = SimpleNamespace(hidden_size=self._config['s_dim'], pair_hidden_size=self._config['z_dim'], num_hidden_layers=self._config['N_elayers'], num_attention_heads=16)

    @property
    def num_layers(self):
        return self._config['N_elayers']

    @property
    def num_heads(self):
        return 16

    @property
    def head_dim(self):
        return 16

    @property
    def name(self):
        return 'RCLM'

    @property
    def load_report(self):
        return {'missing_keys': list(self._missing_keys), 'unexpected_keys': list(self._unexpected_keys)}

    def _get_self_attn(self, layer_idx):
        raise NotImplementedError('RCLM does not expose standard self-attention modules.')

    @contextlib.contextmanager
    def _patch_msarow(self, layers, *, edit_bias=None, capture=None):
        """Replace ``MSARow.forward`` on ``layers`` for the duration of the block."""
        from RNALM2.EvoMSA import SignedSqrt
        evos = self._model.evmodel.evos

        def make_patched_forward(msa, layer_idx):

            def patched_forward(m, z):
                qk, b, v, g = _msarow_qk_bias(msa, m, z)
                if edit_bias is not None:
                    b = edit_bias(msa, b, layer_idx)
                att = torch.nn.functional.softmax(SignedSqrt(qk + b[None, :, :, :]), dim=2)
                if capture is not None:
                    capture[layer_idx] = att[0].permute(2, 0, 1).detach().cpu().numpy()
                return _msarow_finish(msa, att, v, g)
            return patched_forward
        originals = {}
        try:
            for k in layers:
                originals[k] = evos[k].msa_row.forward
                evos[k].msa_row.forward = make_patched_forward(evos[k].msa_row, k)
            yield
        finally:
            for k, original in originals.items():
                evos[k].msa_row.forward = original
    BIAS_MODES = ('zero', 'mean', 'transpose', 'shuffle', 'custom')

    def zbias_weight(self, layer):
        """Per-head readout ``w_h`` of EvoBlock ``layer``: ``(N_head, z_dim)``."""
        if not 0 <= layer < self.num_layers:
            raise ValueError(f'layer {layer} out of range (0..{self.num_layers - 1}); z_bias readers exist for blocks 0..N-1, since z_layers[N] is terminal and read by no msa_row')
        return self._model.evmodel.evos[layer].msa_row.zlinear.linear.weight

    def zbias(self, sequence, layers=None, *, normed_z=False):
        """The additive pair bias ``b = zlinear(norm_z(z))`` per EvoBlock."""
        layers = list(range(self.num_layers)) if layers is None else list(layers)
        for k in layers:
            if not 0 <= k < self.num_layers:
                raise ValueError(f'layer {k} out of range (0..{self.num_layers - 1})')
        with torch.no_grad():
            _, z_layers = self._forward_layers(sequence)
            bias, znorm = ({}, {})
            for k in layers:
                msa = self._model.evmodel.evos[k].msa_row
                zn = msa.norm_z(z_layers[k])
                bias[k] = msa.zlinear(zn).detach().cpu().numpy()
                if normed_z:
                    znorm[k] = zn.detach().cpu().numpy()
        return (bias, znorm) if normed_z else bias

    @contextlib.contextmanager
    def bias_intervention(self, mode='zero', *, layers=None, heads=None, transform=None, attn_out=None, seed=0):
        """Intervene on RCLM's pair-bias ``b`` for the duration of the context."""
        if mode not in self.BIAS_MODES:
            raise ValueError(f'mode must be one of {self.BIAS_MODES}, got {mode!r}')
        if mode == 'custom' and transform is None:
            raise ValueError("mode='custom' requires transform=fn(b, layer) -> b'")
        if mode != 'custom' and transform is not None:
            raise ValueError(f"transform= is only used with mode='custom' (got mode={mode!r})")
        evos = self._model.evmodel.evos
        n_layers = len(evos)
        target_layers = sorted(set(range(n_layers) if layers is None else layers))
        bad = [k for k in target_layers if not 0 <= k < n_layers]
        if bad:
            raise ValueError(f'layer(s) {bad} out of range (0..{n_layers - 1})')
        head_idx = None
        if heads is not None:
            head_idx = sorted({int(h) for h in heads})
            bad = [h for h in head_idx if not 0 <= h < self.num_heads]
            if bad:
                raise ValueError(f'head(s) {bad} out of range (0..{self.num_heads - 1})')
        gen = torch.Generator(device='cpu').manual_seed(seed)

        def apply_mode(b, layer_idx):
            if mode == 'zero':
                return torch.zeros_like(b)
            if mode == 'mean':
                return b.mean(dim=(0, 1), keepdim=True).expand_as(b)
            if mode == 'transpose':
                return b.transpose(0, 1)
            if mode == 'shuffle':
                L_q, L_k, n_head = b.shape
                row = b.transpose(1, 2)
                perms = torch.stack([torch.randperm(L_k, generator=gen) for _ in range(L_q * n_head)], dim=0).reshape(L_q, n_head, L_k).to(b.device)
                return torch.gather(row, 2, perms).transpose(1, 2)
            return transform(b, layer_idx)

        def edit_bias(msa, b, layer_idx):
            b_new = apply_mode(b, layer_idx)
            if head_idx is not None:
                keep = torch.ones(msa.N_head, dtype=torch.bool, device=b.device)
                keep[head_idx] = False
                b_new = torch.where(keep.view(1, 1, -1), b, b_new)
            return b_new
        with self._patch_msarow(target_layers, edit_bias=edit_bias, capture=attn_out):
            yield

    def bias_ablation(self):
        """Zero RCLM's pair-bias ``b`` across every EvoBlock."""
        return self.bias_intervention(mode='zero')

    def _normalize_sequence(self, sequence):
        return normalize_rna(sequence)

    def _features(self, sequence, mask_pos=None):
        seq = self._normalize_sequence(sequence)
        seqnpy = np.zeros(len(seq), dtype=np.int64) + self._mask_token_id
        chars = np.array(list(seq))
        for key, value in self._code.items():
            seqnpy[chars == key.upper().replace('T', 'U')] = value
        aa = np.eye(self._mask_token_id + 1, dtype=np.float32)[seqnpy]
        mask = torch.zeros(len(seq), dtype=torch.float32, device=self._device)
        if mask_pos is not None:
            if mask_pos < 0 or mask_pos >= len(seq):
                raise IndexError(f'mask_pos out of range: {mask_pos}')
            mask[mask_pos] = 1.0
            aa[mask_pos] = 0.0
            aa[mask_pos, self._mask_token_id] = 1.0
        return {'aa': torch.from_numpy(aa).to(self._device), 'idx': torch.arange(len(seq), dtype=torch.long, device=self._device) + 1, 'mask': mask}

    def _forward_layers(self, sequence, mask_pos=None):
        inputs = self._features(sequence, mask_pos=mask_pos)
        s, z = self._model.emb(inputs)
        m = s[None, ...]
        s_layers = [s]
        z_layers = [z]
        for block in self._model.evmodel.evos:
            m, z = block(m, z)
            s_layers.append(m[0])
            z_layers.append(z)
        return (s_layers, z_layers)

    def get_attention(self, sequence):
        """Extract (num_layers, num_heads, L, L) attention from RCLM."""
        n_layers = self.num_layers
        L = len(sequence)
        attn_maps = {}
        with self._patch_msarow(range(n_layers), capture=attn_maps):
            with torch.no_grad():
                self._forward_layers(sequence)
        if len(attn_maps) != n_layers:
            raise RuntimeError(f'Expected {n_layers} attention maps, got {len(attn_maps)}')
        attn = np.stack([attn_maps[l] for l in range(n_layers)], axis=0)
        if attn.shape[2] != L or attn.shape[3] != L:
            raise RuntimeError(f'RCLM attention shape {attn.shape} does not match L={L}')
        return attn

    def get_logits(self, sequence):
        with torch.no_grad():
            s_layers, _ = self._forward_layers(sequence)
            logits = self._model.seq_head(s_layers[-1])
            log_probs = torch.log_softmax(logits, dim=-1)
        return log_probs[:, self._base_token_ids].detach().cpu().numpy()

    def get_masked_log_probs(self, sequence, mask_pos):
        with torch.no_grad():
            s_layers, _ = self._forward_layers(sequence, mask_pos=mask_pos)
            logits = self._model.seq_head(s_layers[-1])
            log_probs = torch.log_softmax(logits, dim=-1)
        return log_probs[mask_pos, self._base_token_ids].detach().cpu().numpy()

    def get_embeddings(self, sequence, layers=None):
        if layers is None:
            layers = list(range(self.num_layers + 1))
        with torch.no_grad():
            s_layers, _ = self._forward_layers(sequence)
        return {layer: s_layers[layer].detach().cpu().numpy() for layer in layers}

    def get_pair_embeddings(self, sequence, layers=None):
        """Return RCLM pair representations z for requested layers."""
        if layers is None:
            layers = list(range(self.num_layers + 1))
        with torch.no_grad():
            _, z_layers = self._forward_layers(sequence)
        return {layer: z_layers[layer].detach().cpu().numpy() for layer in layers}
