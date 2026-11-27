"""eva model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
import contextlib
import os
import sys
import torch
from .base import AutoregressiveModelBase
from ._utils import clean_sequence, reduce_token_logprobs, registered_hooks, require_cuda, resolve_layer_request, store_norm_alias, validate_bases
EVA_SRC_DEFAULT = str(source_root('eva'))
EVA_CKPT_DEFAULT = str(model_root('eva') / 'EVA_1.4B_CLM')

class EVAModel(AutoregressiveModelBase):
    """EVA autoregressive RNA generative model wrapper (appendix counterpart to Evo2)."""
    _causal_label = 'EVA'

    def __init__(self, checkpoint_path=None, device='auto', eva_src=None, dtype=torch.bfloat16):
        require_cuda(device, 'EVAModel requires CUDA (megablocks dMoE is GPU-only).')
        import json
        from pathlib import Path
        eva_src = eva_src or os.environ.get('EVA_SRC', EVA_SRC_DEFAULT)
        if eva_src not in sys.path:
            sys.path.insert(0, eva_src)
        ckpt = Path(checkpoint_path or os.environ.get('EVA_CKPT', EVA_CKPT_DEFAULT))
        if not (ckpt / 'config.json').exists():
            raise FileNotFoundError(f"EVA checkpoint not found at {ckpt} (need config.json + tokenizer.json + model_weights.pt). Download with `huggingface-cli download GENTEL-Lab/EVA --include 'EVA_1.4B_CLM/*'`.")
        from eva.config import EvaConfig
        from eva.causal_lm import EvaForCausalLM
        from eva.lineage_tokenizer import LineageRNATokenizer
        self._device = torch.device('cuda:0')
        torch.cuda.set_device(self._device)
        self._name = f'EVA-{ckpt.name}'
        self._checkpoint_path = ckpt / 'model_weights.pt'
        self._config_path = ckpt / 'config.json'
        tokenizer = LineageRNATokenizer.from_pretrained(str(ckpt))
        with (ckpt / 'config.json').open() as fh:
            cfg_dict = json.load(fh)
        cfg = EvaConfig(tokenizer=tokenizer, **cfg_dict)
        cfg.moe_world_size = 1
        try:
            import grouped_gemm
            cfg.moe_grouped_gemm = True
        except Exception:
            cfg.moe_grouped_gemm = False
            if cfg.intermediate_size % 128 != 0:
                raise RuntimeError(f"grouped_gemm is not installed and ffn_hidden_size={cfg.intermediate_size} is not divisible by 128, so the megablocks stk 'sparse' kernel cannot run this checkpoint. Install grouped_gemm (pip install grouped_gemm==0.1.6) or use a checkpoint whose intermediate_size is a multiple of 128.")
        raw = torch.load(ckpt / 'model_weights.pt', map_location='cpu', weights_only=False)
        weights = raw['model'] if 'model' in raw and isinstance(raw['model'], dict) else raw
        cfg.vocab_size = weights['model.embed_tokens.weight'].shape[0]
        model = EvaForCausalLM(cfg)
        missing, unexpected = model.load_state_dict(weights, strict=False)
        if missing:
            raise RuntimeError(f'EVA load_state_dict missing {len(missing)} keys, e.g. {missing[:3]}')
        model.to(self._device)
        if dtype == torch.bfloat16:
            model.bfloat16()
        elif dtype == torch.float16:
            model.half()
        self._model = model.eval()
        self._tokenizer = tokenizer
        self._config = cfg
        self._num_layers = int(cfg.num_hidden_layers)
        self._num_heads = int(cfg.num_attention_heads)
        self._hidden_size = int(cfg.hidden_size)
        self._head_dim = self._hidden_size // self._num_heads
        self._bos_id = tokenizer.encode('<bos>')[0]
        self._eos_id = tokenizer.encode('<eos>')[0]
        self._five_id = tokenizer.encode('5')[0]
        self._three_id = tokenizer.encode('3')[0]
        self._base_token_ids = [tokenizer.encode(b)[0] for b in ['A', 'C', 'G', 'U']]

    @property
    def num_layers(self):
        return self._num_layers

    @property
    def num_heads(self):
        return self._num_heads

    @property
    def head_dim(self):
        return self._head_dim

    @property
    def name(self):
        return self._name

    def _get_self_attn(self, layer_idx):
        """Return the Attention module at layer_idx (0-based)."""
        return self._model.model.layers[layer_idx].attention

    @property
    def _out_proj_attr(self):
        return 'o_proj'

    def _encode(self, sequence):
        """Wrap and tokenize one RNA sequence as EVA's scorer does."""
        seq = clean_sequence(sequence, uracil=True)
        validate_bases(seq, 'ACGUNX', 'EVA')
        L = len(seq)
        ids = self._tokenizer.encode(f'<bos>5{seq}3<eos>')
        if len(ids) != L + 4 or ids[0] != self._bos_id or ids[1] != self._five_id or (ids[-2] != self._three_id) or (ids[-1] != self._eos_id):
            raise RuntimeError(f'EVA tokenization of a length-{L} sequence did not match the expected <bos> 5 seq 3 <eos> layout (got {len(ids)} tokens).')
        return (ids, L)

    def _forward_inputs(self, ids):
        input_ids = torch.tensor([ids], dtype=torch.long, device=self._device)
        position_ids = torch.arange(len(ids), dtype=torch.long, device=self._device).unsqueeze(0)
        sequence_ids = torch.zeros((1, len(ids)), dtype=torch.long, device=self._device)
        return (input_ids, position_ids, sequence_ids)

    @contextlib.contextmanager
    def _autocast(self):
        model_dtype = next(self._model.parameters()).dtype
        if model_dtype in (torch.bfloat16, torch.float16):
            with torch.autocast(device_type='cuda', dtype=model_dtype):
                yield
        else:
            yield

    def get_attention(self, sequence):
        """Return reconstructed causal attention over RNA positions."""
        from eva.attention import repeat_kv
        ids, L = self._encode(sequence)
        input_ids, position_ids, sequence_ids = self._forward_inputs(ids)
        layers = self._model.model.layers
        captured = {}

        def make_hook(idx, attn_mod):

            def hook(_module, args, kwargs, _output):
                hs = kwargs.get('hidden_states', args[0] if args else None)
                pid = kwargs.get('position_ids')
                q, k, _v = attn_mod.prepare_qkv(hs, pid, past_key_value=None, use_cache=False)
                q = q.transpose(1, 2)
                k = repeat_kv(k.transpose(1, 2), attn_mod.num_key_value_groups)
                scores = torch.matmul(q.float(), k.float().transpose(2, 3))
                scores = scores / attn_mod.head_dim ** 0.5
                S = scores.shape[-1]
                causal = torch.triu(torch.ones(S, S, dtype=torch.bool, device=scores.device), diagonal=1)
                scores = scores.masked_fill(causal, float('-inf'))
                captured[idx] = torch.softmax(scores, dim=-1)[0].detach().cpu().float()
            return hook
        with registered_hooks() as handles:
            handles.extend((layers[i].attention.register_forward_hook(make_hook(i, layers[i].attention), with_kwargs=True) for i in range(self._num_layers)))
            with torch.no_grad(), self._autocast():
                self._model(input_ids=input_ids, position_ids=position_ids, sequence_ids=sequence_ids)
        attn = torch.stack([captured[i] for i in range(self._num_layers)]).numpy()
        return attn[:, :, 2:2 + L, 2:2 + L]

    def get_logits(self, sequence):
        """Autoregressive next-token log-probs over [A, C, G, U] per RNA position."""
        ids, L = self._encode(sequence)
        input_ids, position_ids, sequence_ids = self._forward_inputs(ids)
        with torch.no_grad(), self._autocast():
            out = self._model(input_ids=input_ids, position_ids=position_ids, sequence_ids=sequence_ids)
        logits = out.logits[0].float()
        rows = logits[2:2 + L]
        log_probs = torch.log_softmax(rows, dim=-1)
        return log_probs[:, self._base_token_ids].detach().cpu().numpy()

    def get_embeddings(self, sequence, layers=None):
        """Per-position hidden states over RNA positions."""
        layers, wanted, include_norm = resolve_layer_request(layers, self._num_layers)
        ids, L = self._encode(sequence)
        input_ids, position_ids, sequence_ids = self._forward_inputs(ids)
        model_layers = self._model.model.layers
        tensors = {}
        with registered_hooks() as handles:
            if 0 in wanted:

                def emb_pre_hook(_module, args, kwargs):
                    hs = kwargs.get('hidden_states', args[0] if args else None)
                    tensors[0] = hs.detach().float().cpu()
                handles.append(model_layers[0].register_forward_pre_hook(emb_pre_hook, with_kwargs=True))
            for layer in wanted:
                if isinstance(layer, int) and 1 <= layer <= self._num_layers:

                    def make_block_hook(layer_id):

                        def hook(_module, _args, output):
                            hs = output[0] if isinstance(output, tuple) else output
                            tensors[layer_id] = hs.detach().float().cpu()
                        return hook
                    handles.append(model_layers[layer - 1].register_forward_hook(make_block_hook(layer)))
            if include_norm:

                def norm_hook(_module, _args, output):
                    value = output[0] if isinstance(output, tuple) else output
                    store_norm_alias(tensors, wanted, value.detach().float().cpu(), self._num_layers + 1)
                handles.append(self._model.model.norm.register_forward_hook(norm_hook))
            with torch.no_grad(), self._autocast():
                self._model(input_ids=input_ids, position_ids=position_ids, sequence_ids=sequence_ids)
        return {layer: tensors[layer][0, 2:2 + L].numpy() for layer in layers}

    def score_sequence(self, sequence, reduce_method='sum'):
        """Autoregressive log-likelihood of the RNA bases (excludes specials)."""
        ids, L = self._encode(sequence)
        input_ids, position_ids, sequence_ids = self._forward_inputs(ids)
        with torch.no_grad(), self._autocast():
            out = self._model(input_ids=input_ids, position_ids=position_ids, sequence_ids=sequence_ids)
        logits = out.logits[0].float()
        log_probs = torch.log_softmax(logits[:-1], dim=-1)
        targets = input_ids[0, 1:]
        tok_lp = log_probs.gather(1, targets.unsqueeze(-1)).squeeze(-1)
        base_lp = tok_lp[1:1 + L]
        return reduce_token_logprobs(base_lp, reduce_method)
