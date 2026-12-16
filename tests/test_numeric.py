import numpy as np
import pytest
from bpaa.analysis.contact import attention_scores, calibrated_pixel_metrics
from bpaa.analysis.scores import apc
from bpaa.analysis.calibration import counts_over_thresholds, f1_from_counts
from bpaa.workflows.agreement import bpaa
from bpaa.workflows.shaping import layer_statistics


def test_full_sequence_correction_before_observed_restriction():
    a = np.arange(64, dtype=np.float32).reshape(8, 8) / 64
    observed = np.array([0, 2, 4, 5, 7])
    record = dict(observed_indices=observed)
    actual = attention_scores(a, record)
    expected = apc(a + a.T)[np.ix_(observed, observed)]
    np.testing.assert_array_equal(actual, expected)
    assert not np.allclose(actual, apc((a + a.T)[np.ix_(observed, observed)]))


def test_threshold_equality_and_epsilon():
    scores = np.array([[.1, .5, .5, .9]])
    truth = np.array([False, True, False, True])
    tp, fp, fn = counts_over_thresholds(scores, truth, [.5, .6])
    np.testing.assert_array_equal(tp, [[2, 1]])
    np.testing.assert_array_equal(fp, [[1, 0]])
    np.testing.assert_array_equal(fn, [[0, 1]])
    perfect = f1_from_counts(np.array([1]), np.array([0]), np.array([0]))[0][0]
    assert .99999 < perfect < 1


def test_agreement_undefined_constant_head():
    a = np.ones((2, 8, 8), dtype=float)
    assert np.isnan(bpaa(a))
    with pytest.raises(ValueError):
        bpaa(a[:1])


def test_entropy_and_adjacent_divergence():
    attention = np.ones((2, 1, 8, 8), dtype=np.float64) / 8
    rows = layer_statistics(attention)
    assert rows[0]['normalized_entropy'] == 1
    assert 'adjacent_jsd' not in rows[0]
    assert rows[1]['adjacent_jsd'] == 0


def test_agreement_is_invariant_to_reference_labels():
    rng = np.random.default_rng(4)
    a = rng.random((3, 12, 12))
    result = bpaa(a)
    vectors = apc(a + a.swapaxes(-1, -2))[:, *np.triu_indices(12, 4)]
    expected = np.corrcoef(vectors)[np.triu_indices(3, 1)].mean()
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)


def test_hybrid_final_embedding_uses_physical_model_depth():
    from bpaa.analysis.perturbation import joint_forward
    class Hybrid:
        num_layers = 1
        num_model_layers = 2
        def get_logits(self, sequence):
            return np.ones((len(sequence),4),dtype=np.float32)
        def get_embeddings(self, sequence, layers):
            assert layers == [2]
            return {2:np.ones((len(sequence),8),dtype=np.float32)}
    logits,embeddings=joint_forward(Hybrid(),'hybrid-fixture',['ACGUACGU'])
    assert logits.shape == (1,8,4)
    assert embeddings.shape == (1,8,8)


def test_intervention_greedy_orders_continuous_scores_before_sigmoid():
    from bpaa.analysis.contact import legacy_intervention_metrics
    matrix = np.zeros((8, 8), dtype=np.float32)
    matrix[0, 4] = matrix[4, 0] = 90
    matrix[0, 7] = matrix[7, 0] = 100
    truth = np.zeros((8, 8), dtype=bool)
    truth[0, 7] = truth[7, 0] = True
    record = dict(observed_indices=np.arange(8), contact=truth)
    result = legacy_intervention_metrics(matrix, record, already_apc=True)
    assert result['greedy_f1'] == 1.
    assert result['fixed_05_pixel_f1'] == 2 / 3
