"""Constructed mathematical checks only; no real data or scientific fits."""

import json

import numpy as np
import unittest
import tempfile
from pathlib import Path

from virtualst.method_construction_20261016.mean_bridge import (
    MeanBridge,
    PositiveImageCoefficientHead,
    ReferenceMeanDictionary,
)


def dictionary():
    return ReferenceMeanDictionary(
        np.array([[4., 1.], [1., 4.], [2., 3.], [3., 2.]]),
        ("a", "b", "q", "r"),
        ("constructed-reference",),
        {"assay": "constructed count means", "origin": "hand-specified"},
    )


def bridge(weights=None):
    if weights is None:
        weights = np.array([[.2, -.1, .3], [-.3, .4, .1]])
    return MeanBridge(dictionary(), PositiveImageCoefficientHead(weights),
                      ("a", "b"), "caller supplied constructed fit-only features")



class MeanBridgeConstructedChecks(unittest.TestCase):
    def test_masked_native_zero_count_score_gradient_matches_finite_difference(self):
        model = bridge()
        x = np.array([[1., .4, -.2], [1., -.7, .3], [1., .2, .8]])
        y = np.array([[0., 3.], [2., np.nan], [np.nan, 0.]])
        mask = np.array([[True, True], [True, False], [False, True]])
        weights = np.array([.2, .3, .5])
        result = model.anchor_loss_and_gradient(x, y, mask, weights)
        numeric = np.empty_like(model.head.W)
        eps = 1e-6
        for index in np.ndindex(numeric.shape):
            plus, minus = model.head.W.copy(), model.head.W.copy()
            plus[index] += eps
            minus[index] -= eps
            fp = bridge(plus).anchor_loss_and_gradient(x, y, mask, weights).loss
            fm = bridge(minus).anchor_loss_and_gradient(x, y, mask, weights).loss
            numeric[index] = (fp - fm) / (2 * eps)
        np.testing.assert_allclose(result.gradient, numeric, rtol=2e-6, atol=2e-9)
        means = model.query_means(x, ("a", "b"))
        safe_y = np.where(mask, y, 0.)
        expected = np.sum(weights[:, None] *
                          np.where(mask, means - safe_y * np.log(means), 0.))
        np.testing.assert_allclose(result.loss, expected, rtol=1e-14)
        # Unobserved entries carry no target information, even arbitrary finite values.
        altered = np.where(mask, y, 987654.)
        other = model.anchor_loss_and_gradient(x, altered, mask, weights)
        assert other.loss == result.loss
        np.testing.assert_array_equal(other.gradient, result.gradient)


    def test_program_major_coefficient_and_query_jacobians(self):
        model = bridge()
        x = np.array([[1., .4, -.2], [1., -.7, .3]])
        j = model.head.coefficient_jacobian(x)
        qj = model.query_count_mean_gradients(x, ("r", "a"))
        assert j.shape == (2, 2, 6)
        assert qj.shape == (2, 2, 6)
        eps = 1e-6
        for parameter in range(6):
            plus, minus = model.head.W.copy(), model.head.W.copy()
            plus.reshape(-1)[parameter] += eps
            minus.reshape(-1)[parameter] -= eps
            bp = bridge(plus)
            bm = bridge(minus)
            np.testing.assert_allclose(j[:, :, parameter],
                (bp.coefficients(x) - bm.coefficients(x)) / (2 * eps),
                rtol=2e-6, atol=1e-9)
            np.testing.assert_allclose(qj[:, :, parameter],
                (bp.query_means(x, ("r", "a")) - bm.query_means(x, ("r", "a"))) /
                (2 * eps), rtol=2e-6, atol=1e-9)
        np.testing.assert_array_equal(j[:, 0, 3:], 0.)
        np.testing.assert_array_equal(j[:, 1, :3], 0.)


    def test_query_order_and_regional_additivity_are_on_means_not_features(self):
        model = bridge()
        x = np.array([[1., 2., -.4], [1., -1., .3], [1., .2, .8]])
        beta = model.coefficients(x)
        requested = ("r", "a", "q", "r")
        means = model.query_means(x, requested)
        np.testing.assert_allclose(means,
            model.dictionary.readout(beta, requested))
        np.testing.assert_allclose(means[:, 0], means[:, 3])
        np.testing.assert_allclose(means.sum(axis=0),
            model.dictionary.readout(beta.sum(axis=0, keepdims=True), requested)[0])
        assert not np.allclose(model.coefficients(x.sum(axis=0, keepdims=True)),
                               beta.sum(axis=0, keepdims=True))


    def test_linear_tower_identity_for_constructed_conditional_means(self):
        ref = dictionary()
        latent_states = np.array([[.2, 1.4], [2.3, .1], [.7, .8]])
        probabilities = np.array([.25, .35, .4])
        mean_of_readouts = probabilities @ ref.readout(latent_states, ("q", "r"))
        readout_of_mean = ref.readout(
            (probabilities @ latent_states)[None, :], ("q", "r"))[0]
        np.testing.assert_allclose(mean_of_readouts, readout_of_mean, atol=1e-15)


    def test_frozen_dictionary_copies_provenance_and_validates_shapes(self):
        raw = np.array([[4., 1.], [1., 4.], [2., 3.]])
        provenance = {"origin": "constructed"}
        ref = ReferenceMeanDictionary(raw, ("a", "b", "q"), ("source-1",), provenance)
        expected = raw / raw.sum(axis=0)
        raw[0, 0] = 999.
        provenance["origin"] = "changed"
        np.testing.assert_array_equal(ref.B, expected)
        np.testing.assert_allclose(ref.B.sum(axis=0), 1.)
        assert ref.provenance["origin"] == "constructed"
        with self.assertRaises(ValueError):
            ref.B[0, 0] = .5
        with self.assertRaises(ValueError):
            ref.B.setflags(write=True)
        with self.assertRaises(TypeError):
            ref.provenance["origin"] = "mutated"
        with self.assertRaisesRegex(ValueError, "unique"):
            ReferenceMeanDictionary(np.ones((2, 1)), ("a", "a"), ("s",), {})
        with self.assertRaisesRegex(ValueError, "row"):
            ReferenceMeanDictionary(np.array([[0., 0.], [1., 1.]]),
                                    ("a", "b"), ("s",), {})
        with self.assertRaisesRegex(ValueError, "column"):
            ReferenceMeanDictionary(np.array([[1., 0.], [1., 0.]]),
                                    ("a", "b"), ("s",), {})
        with self.assertRaisesRegex(ValueError, "ancestry"):
            ReferenceMeanDictionary(np.ones((2, 1)), ("a", "b"), (), {})
        with self.assertRaisesRegex(ValueError, "unknown"):
            ref.readout(np.ones((1, 2)), ("missing",))
        with self.assertRaisesRegex(ValueError, "shape"):
            ref.readout(np.ones((2, 3)), ("q",))
        with self.assertRaisesRegex(ValueError, "program"):
            MeanBridge(ref, PositiveImageCoefficientHead(np.ones((3, 1))),
                       ("a",), "constructed")


    def test_anchor_only_interface_rejects_full_gene_labels_and_bad_support(self):
        model = bridge()
        x = np.ones((2, 3))
        y = np.array([[0., 2.], [1., 0.]])
        mask = np.ones_like(y, dtype=bool)
        weights = np.array([.4, .6])
        with self.assertRaisesRegex(ValueError, "anchor"):
            model.anchor_loss_and_gradient(x, np.ones((2, 4)),
                                           np.ones((2, 4), dtype=bool), weights)
        with self.assertRaisesRegex(ValueError, "normalized"):
            model.anchor_loss_and_gradient(x, y, mask, np.ones(2))
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            model.anchor_loss_and_gradient(x, y, mask, np.array([-.1, 1.1]))
        with self.assertRaisesRegex(ValueError, "observed"):
            model.anchor_loss_and_gradient(x, y,
                np.array([[False, False], [True, True]]), weights)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            model.anchor_loss_and_gradient(x, -np.ones_like(y), mask, weights)
        with self.assertRaisesRegex(ValueError, "boolean"):
            model.anchor_loss_and_gradient(x, y, mask.astype(int), weights)
        with self.assertRaisesRegex(ValueError, "unique"):
            MeanBridge(dictionary(), model.head, ("a", "a"), "constructed")


    def test_full_rank_completion_and_nullspace_ambiguity(self):
        ref = dictionary()
        beta = np.array([[.3, 1.2], [2.1, .4]])
        a = ref.rows(("a", "b"))
        q = ref.rows(("q", "r"))
        assert np.linalg.matrix_rank(a) == 2
        anchors = ref.readout(beta, ("a", "b"))
        completed = anchors @ (q @ np.linalg.inv(a)).T
        np.testing.assert_allclose(completed, ref.readout(beta, ("q", "r")))
        ambiguous = ReferenceMeanDictionary(
            np.array([[1., 1.], [1., 0.], [0., 1.]]),
            ("anchor", "q1", "q2"), ("constructed",), {})
        b1, b2 = np.array([[1., 2.]]), np.array([[2., 1.]])
        np.testing.assert_allclose(ambiguous.readout(b1, ("anchor",)),
                                   ambiguous.readout(b2, ("anchor",)))
        assert not np.allclose(ambiguous.readout(b1, ("q1", "q2")),
                               ambiguous.readout(b2, ("q1", "q2")))


    def test_numerical_contract_and_bounded_constructed_update(self):
        ref = ReferenceMeanDictionary(np.ones((1, 1)), ("a",), ("constructed",), {})
        head = PositiveImageCoefficientHead(np.array([[-690.]]), max_abs_logit=700.)
        model = MeanBridge(ref, head, ("a",), "constructed")
        result = model.anchor_loss_and_gradient(np.ones((1, 1)), np.ones((1, 1)),
                                               np.ones((1, 1), dtype=bool), np.ones(1))
        assert np.isfinite(result.loss)
        np.testing.assert_allclose(result.gradient, [[-1.]], rtol=1e-12)
        ignored = model.anchor_loss_and_gradient(np.ones((2, 1)),
            np.array([[1.], [1e308]]), np.ones((2, 1), dtype=bool), np.array([1., 0.]))
        assert ignored.loss == result.loss
        np.testing.assert_array_equal(ignored.gradient, result.gradient)
        with self.assertRaisesRegex(ValueError, "logit"):
            bridge().coefficients(np.full((1, 3), 1e6))
        with self.assertRaisesRegex(ValueError, "finite"):
            PositiveImageCoefficientHead(np.array([[np.inf]]))
        x, y = np.ones((1, 3)), np.array([[1., 0.]])
        before = bridge()
        after, old_result = before.anchor_gradient_step(
            x, y, np.ones((1, 2), dtype=bool), np.ones(1), learning_rate=.01)
        new_result = after.anchor_loss_and_gradient(
            x, y, np.ones((1, 2), dtype=bool), np.ones(1))
        assert new_result.loss < old_result.loss
        assert not np.shares_memory(before.head.W, after.head.W)

    def test_count_score_targets_arithmetic_mean_without_sampling_assumption(self):
        ref = ReferenceMeanDictionary(np.ones((1, 1)), ("a",), ("constructed",), {})
        scores = []
        for proposed_mean in (.5, 1., 2.):
            w = np.log(np.expm1(proposed_mean))
            model = MeanBridge(ref, PositiveImageCoefficientHead(np.array([[w]])),
                               ("a",), "constructed identical image feature")
            result = model.anchor_loss_and_gradient(np.ones((2, 1)),
                np.array([[0.], [2.]]), np.ones((2, 1), dtype=bool), np.array([.5, .5]))
            scores.append(result.loss)
            if proposed_mean == 1.:
                np.testing.assert_allclose(result.gradient, 0., atol=1e-15)
        assert scores[1] < scores[0]
        assert scores[1] < scores[2]


    def test_no_pickle_persistence_round_trip_and_metadata_binding(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        tmp_path = Path(temporary.name)
        model = bridge()
        model.save(tmp_path / "bridge")
        meta = json.loads((tmp_path / "bridge.json").read_text(encoding="utf-8"))
        assert meta["anchor_ids"] == ["a", "b"]
        assert meta["reference_sources"] == ["constructed-reference"]
        assert "counts" not in meta and "query_labels" not in meta
        with np.load(tmp_path / "bridge.npz", allow_pickle=False) as arrays:
            assert set(arrays.files) == {"B", "W"}
            assert all(arrays[key].dtype != object for key in arrays.files)
        restored = MeanBridge.load(tmp_path / "bridge")
        x = np.array([[1., .2, -.3]])
        np.testing.assert_array_equal(restored.query_means(x, ("r", "q")),
                                      model.query_means(x, ("r", "q")))
        meta["anchor_ids"] = ["q", "r"]
        (tmp_path / "bridge.json").write_text(json.dumps(meta), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "integrity"):
            MeanBridge.load(tmp_path / "bridge")


if __name__ == "__main__":
    unittest.main()
