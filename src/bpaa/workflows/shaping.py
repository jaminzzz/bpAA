"""Final in_house endpoints, mechanism ablations, and layer statistics."""
import contextlib
from pathlib import Path
import numpy as np
from bpaa.analysis.contact import calibrated_pixel_metrics, scoreable
from bpaa.io import save_table


@contextlib.contextmanager
def mechanism(model, mode):
    if mode == 'intact':
        yield
    elif mode == 'prior_off':
        with model.bias_ablation():
            yield
    elif mode == 'carry_off':
        with model.reset_recurrence():
            yield
    elif mode == 'ddl_off':
        blocks = model._model.transformer_encoder
        gates = [b.pairwise_ddl_gate for b in blocks]
        if not any(gate is not None for gate in gates):
            raise ValueError('ddl_off requires a DDL checkpoint.')
        try:
            for block in blocks:
                block.pairwise_ddl_gate = None
            yield
        finally:
            for block, gate in zip(blocks, gates):
                block.pairwise_ddl_gate = gate
    else:
        raise ValueError(f'Unknown mechanism: {mode}')


def layer_statistics(attention):
    a = np.asarray(attention, dtype=np.float64)
    mass = a.sum(-1, keepdims=True)
    p = np.divide(a, mass, out=np.zeros_like(a), where=mass > 0)
    entropy = -(p * np.log2(np.maximum(p, 1e-300))).sum(-1) / np.log2(a.shape[-1])
    entropy[mass[..., 0] <= 0] = np.nan
    rows = []
    for layer in range(len(a)):
        for head in range(a.shape[1]):
            row = dict(layer=layer + 1, head=head + 1, normalized_entropy=float(np.nanmean(entropy[layer, head])))
            if layer:
                x, y = p[layer - 1, head], p[layer, head]
                midpoint = (x + y) * .5
                h_mid = -(midpoint * np.log2(np.maximum(midpoint, 1e-300))).sum(-1)
                h_x = -(x * np.log2(np.maximum(x, 1e-300))).sum(-1)
                h_y = -(y * np.log2(np.maximum(y, 1e-300))).sum(-1)
                row['adjacent_jsd'] = float(np.maximum(0, (h_mid - .5 * (h_x + h_y)).mean()))
            rows.append(row)
    return rows


def evaluate(records, model, selected_head, threshold, modes, out, masked_stride=0):
    rows, layers, masked = [], [], []
    l, h = selected_head
    for mode in modes:
        with mechanism(model, mode):
            for record in records:
                attention = model.get_attention(record['sequence'])
                metrics = calibrated_pixel_metrics(attention[l - 1, h - 1], record, threshold) if scoreable(record) else {}
                rows.append(dict(id=record['id'], mechanism=mode, **metrics))
                layers.extend(dict(id=record['id'], mechanism=mode, **r) for r in layer_statistics(attention))
                if masked_stride:
                    for index in range(0, len(record['sequence']), masked_stride):
                        base = record['sequence'][index]
                        if base in 'ACGU':
                            value = model.get_masked_log_probs(record['sequence'], index)['ACGU'.index(base)]
                            masked.append(dict(id=record['id'], mechanism=mode, position=index, native_log_probability=float(value)))
    save_table(Path(out) / 'per_rna.csv', rows)
    save_table(Path(out) / 'layer_statistics.csv', layers)
    if masked:
        save_table(Path(out) / 'masked_log_probabilities.csv', masked)
    return rows
