"""Native forwards and reversible head interventions."""
import contextlib
import numpy as np
import torch
from bpaa.analysis.jacobian import categorical_jacobian_to_contact
from bpaa.utils.rna_utils import average_product_correction
def _layer_norm(embedding, delta=1e-08):
    mean = embedding.mean(axis=0, keepdims=True)
    std = embedding.std(axis=0, keepdims=True)
    return (embedding - mean) / (std + delta)
def softmax(logits):
    """Row-wise softmax over the last axis."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)

def _normalize_probs(logits, epsilon):
    """Convert raw logits to clipped probabilities."""
    probs = softmax(logits) + epsilon
    probs = probs / probs.sum(axis=-1, keepdims=True)
    return np.clip(probs, 1e-06, 1 - 1e-06)
@contextlib.contextmanager
def intervene(model, key, heads):
    if not heads:
        yield
        return
    if key not in {'rclm', 'evo2', 'lucaone'}:
        with model.ablate_heads(heads):
            yield
        return
    grouped = {}
    for layer, head in heads:
        grouped.setdefault(layer - 1, []).append(head - 1)
    handles = []
    try:
        for layer, selected in grouped.items():
            if key == 'rclm':
                attn = model._model.evmodel.evos[layer].msa_row
                projection, dim = (attn.olinear, attn.c)
            elif key == 'lucaone':
                attn = model._get_self_attn(layer)
                projection, dim = (attn.out_proj, model.head_dim)
            else:
                attn = model._model.blocks[model.attention_block_idxs[layer]].inner_mha_cls
                projection, dim = (attn.out_proj, model.head_dim)

            def zero(module, inputs, selected=selected, dim=dim):
                x = inputs[0].clone()
                for head in selected:
                    x[..., head * dim:(head + 1) * dim] = 0
                return (x,) + tuple(inputs[1:])
            handles.append(projection.register_forward_pre_hook(zero))
        yield
    finally:
        for handle in handles:
            handle.remove()

@contextlib.contextmanager
def anchored_msa(model, key, sequence):
    if key != 'rnamsm':
        yield
        return
    context = model._msa_lookup.get(sequence)
    if context is None:
        raise ValueError('RNA-MSM requires a real MSA context for every query.')
    original = model._lookup_msa

    def fixed_context(variant):
        assert len(variant) == len(sequence)
        return [variant] + list(context)[:255]
    model._lookup_msa = fixed_context
    try:
        yield
    finally:
        model._lookup_msa = original

def _array(value):
    return value.detach().float().cpu().numpy()

def joint_forward(model, key, sequences):
    """Native logits and final embeddings, sharing forwards where possible."""
    n = len(sequences[0])
    assert all((len(s) == n for s in sequences))
    with torch.no_grad():
        if key in {'rnafm', 'ribogram'}:
            _, _, tokens = model._batch_converter(list(enumerate(sequences)))
            output = model._model(tokens.to(model._device), repr_layers=[model.num_layers])
            hidden_key = 'representations' if key == 'rnafm' else 'hidden_representations'
            logits = _array(output['logits'][:, 1:n + 1][:, :, model._base_token_ids])
            emb = _array(output[hidden_key][model.num_layers][:, 1:n + 1])
        elif key in {'ernierna', 'rinalmo', 'structrfm', 'mprna', 'lucaone', 'aido-rna', 'rnaernie', 'rnaelectra'}:
            if key == 'lucaone':
                encoded = [model._tokenize(s) for s in sequences]
                inputs = {k: torch.cat([v[k] for v in encoded], dim=0) for k in encoded[0]}
            else:
                normalized = [model._normalize(s) for s in sequences]
                kwargs = dict(getattr(model, '_tokenizer_kwargs', {}))
                inputs = model._tokenizer(normalized, return_tensors='pt', padding=True, **kwargs)
                inputs = {k: v.to(model._device) for k, v in inputs.items()}
            offset = model._prefix(inputs)
            output = model._model(**inputs, output_hidden_states=True)
            states = model._hidden_states(output) if key == 'rnaelectra' else output.hidden_states
            emb = _array(states[-1][:, offset:offset + n])
            logits = None if key == 'rnaelectra' else _array(output.logits[:, offset:offset + n][:, :, model._base_token_ids])
        elif key in {'rnaverse', 'limber', 'ribospan'}:
            normalized = [model._normalize(sequence) for sequence in sequences]
            data = [{'seq': sequence} for sequence in normalized] if key == 'rnaverse' else normalized
            inputs = {k: v.to(model._device) for k, v in model._tokenizer(data, padding=True, return_tensors='pt').items()}
            output = model._model(**inputs, output_hidden_states=True)
            logits = _array(output.logits[:, 1:n + 1][:, :, model._base_token_ids])
            emb = _array(output.hidden_states[-1][:, 1:n + 1])
        elif key in {'resm', 'protrna'}:
            tokens = torch.as_tensor(np.stack([model._encode(sequence) for sequence in sequences]), device=model._device)
            output = model._model(tokens, repr_layers=[model.num_layers], return_contacts=False)
            logits = _array(output['logits'][:, 1:n + 1][:, :, model._base_token_ids])
            emb = _array(output['representations'][model.num_layers][:, 1:n + 1])
        elif key == 'in_house':
            tokens = torch.cat([model._tokenize(sequence) for sequence in sequences])
            output = model._forward(tokens, output_hidden_states=True)
            logits = _array(output.logits[:, 1:n + 1][:, :, model._base_token_ids])
            emb = _array(model._embedding_states(tokens, output)[-1][:, 1:n + 1])
        elif len(sequences) > 1:
            outputs = [joint_forward(model, key, [s]) for s in sequences]
            logits = np.concatenate([o[0] for o in outputs])
            emb = np.concatenate([o[1] for o in outputs])
        elif key == 'nucleicbert':
            logits_t, _, states = model._forward(model._tokenize(sequences[0]))
            logits = _array(logits_t[:, 1:n + 1][:, :, model._base_token_ids])
            emb = _array(states[model.num_layers][0, :, 1:n + 1])
        elif key == 'rnamsm':
            inputs = model._tokenize_msa(model._lookup_msa(sequences[0]))
            with model._quiet(), model._discard_column_attention():
                output = model._model(**inputs, output_hidden_states=True)
            logits = _array(output.logits[:, 0, 1:n + 1][:, :, model._base_token_ids])
            emb = _array(output.hidden_states[-1][:, 0, 1:n + 1])
        elif key == 'rclm':
            states, _ = model._forward_layers(sequences[0])
            logits = _array(model._model.seq_head(states[-1]).log_softmax(-1)[:, model._base_token_ids])[None]
            emb = _array(states[-1])[None]
        elif key == 'rnagenesis':
            output = model._forward(model._tokenize(sequences[0]), output_hidden_states=True)
            logits = _array(model._model.output_layer(output.last_hidden_state)[:, 0, model._base_token_ids])[None]
            emb = _array(output.hidden_states[model.num_layers][:, 0])[None]
        elif key == 'glm2':
            output = model._model(**model._tokenize(sequences[0]), output_hidden_states=True, return_dict=True)
            logits = _array(output.logits[:, 1:][:, :, model._base_token_ids])
            emb = _array(output.hidden_states[-1][:, 1:])
        elif key == 'omnibiote':
            captured = []
            handle = model._model.transformer.ln_f.register_forward_hook(lambda m, a, o: captured.append(_array(o[:, 1:-1])))
            try:
                logits = np.asarray(model.get_logits(sequences[0]))[None]
            finally:
                handle.remove()
            emb = captured[0]
        else:
            sequence = sequences[0]
            layer = getattr(model, 'num_model_layers', model.num_layers)
            logits = np.asarray(model.get_logits(sequence))[None]
            emb = np.asarray(model.get_embeddings(sequence, layers=[layer])[layer])[None]
    assert emb.shape[:2] == (len(sequences), n) and np.isfinite(emb).all(), (key, emb.shape)
    if logits is not None:
        assert logits.shape == (len(sequences), n, 4) and np.isfinite(logits).all(), (key, logits.shape)
    return (logits, emb)

def all_maps(model, key, sequence, batch_size):
    logits, emb = joint_forward(model, key, [sequence])
    n = len(sequence)
    reference = None if logits is None else logits[0]
    reference_emb = _layer_norm(emb[0])
    redial = np.zeros((n, n))
    if reference is not None:
        jac = np.zeros((n, 4, n, 4), dtype=np.float32)
        nda = np.zeros((n, n))
        probs = _normalize_probs(reference, 1e-10)
        logp, logcomp = (np.log2(probs), np.log2(1 - probs))
    jobs = [(i, b, sequence[:i] + base + sequence[i + 1:]) for i, native in enumerate(sequence) for b, base in enumerate('ACGU') if base != native]
    for start in range(0, len(jobs), batch_size):
        chunk = jobs[start:start + batch_size]
        values, embeddings = joint_forward(model, key, [j[2] for j in chunk])
        for index, (i, b, variant) in enumerate(chunk):
            redial[i] += np.linalg.norm(reference_emb - _layer_norm(embeddings[index]), axis=-1)
            if reference is not None:
                jac[i, b] = values[index] - reference
                p = _normalize_probs(values[index], 1e-10)
                effect = np.log2(p) - np.log2(1 - p) - logp + logcomp
                np.maximum(nda[i], np.abs(effect).max(axis=-1), out=nda[i])
    redial = average_product_correction(redial)
    redial = 0.5 * (redial + redial.T)
    redial -= redial.min()
    if redial.max() > 0:
        redial /= redial.max()
    maps = dict(REDIAL=redial)
    if reference is not None:
        np.fill_diagonal(nda, 0)
        maps.update(JAC=categorical_jacobian_to_contact(jac), NDA=nda)
    return (maps, len(jobs) + 1)
