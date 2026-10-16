"""Constructed fit-only learning fixtures, never clinical/real numeric data."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from virtualst.method_construction_20261016.query_pilot_v001.learning import (
    ProgramMeanCheckpoint, WeightedPCAProjection, fit_program_means, source_balanced_weights,
    _penalized_loss,
)
from virtualst.method_construction_20261016.mean_bridge import (
    MeanBridge, PositiveImageCoefficientHead, ReferenceMeanDictionary,
)
from virtualst.method_construction_20261016.training import ArmijoOptions


PROGRAMS = {"A2": ("CXCL9", "CXCL10"), "B4": ("CD3D", "CD3E", "CD8A", "CD8B")}
PRODUCER = "constructed H-only producer, ordered four channels"


def fixture():
    h = np.array([[0., 0., 1., 5.], [1., 0., 2., 5.], [2., 1., 0., 5.],
        [3., 1., 4., 5.], [4., 3., 1., 5.], [5., 2., 3., 5.],
        [6., 4., 2., 5.], [7., 6., 4., 5.], [8., 5., 6., 5.]])
    cases = ("B1",) * 4 + ("C1",) * 3 + ("D1",) * 2
    ids = tuple(f"{case}:constructed:{i}" for i, case in enumerate(cases))
    return h, cases, ids, source_balanced_weights(cases)


def projection():
    h, cases, ids, weights = fixture()
    return WeightedPCAProjection.fit(h, weights, fit_row_ids=ids, fit_case_ids=cases,
        feature_producer_identity=PRODUCER, fit_boundary="constructed B-D H-only fitting rows",
        ancestry={"contract": "constructed fixture only"}, n_components=2)


def checkpoint(options=None):
    h, cases, ids, _ = fixture()
    selected = np.array([0, 4, 7])
    return fit_program_means(projection(), h[selected], np.array([[0., 3.], [2., 0.], [4., 1.]]),
        np.ones(3, dtype=bool), np.ones(3) / 3,
        fit_row_ids=tuple(ids[i] for i in selected), fit_case_ids=tuple(cases[i] for i in selected),
        feature_producer_identity=PRODUCER, program_definitions=PROGRAMS,
        training_ancestry={"counts_contract": "constructed complete six-gene sums"},
        fit_boundary="constructed complete fitting rows only",
        options=options or ArmijoOptions(max_accepted_steps=4))


class LearningFixtures(unittest.TestCase):
    def test_source_balance_weights_and_weighted_standardization_pca_geometry(self):
        h, cases, _, weights = fixture()
        for case in ("B1", "C1", "D1"):
            self.assertAlmostEqual(weights[np.array(cases) == case].sum(), 1 / 3)
        model = projection()
        expected_center = weights @ h
        expected_scale = np.sqrt(weights @ (h - expected_center) ** 2)
        expected_scale[-1] = 1.
        np.testing.assert_allclose(model.center, expected_center, atol=1e-14)
        np.testing.assert_allclose(model.scale, expected_scale, atol=1e-14)
        standardized = model.standardize(h, feature_producer_identity=PRODUCER)
        np.testing.assert_allclose(weights @ standardized, 0., atol=1e-14)
        np.testing.assert_allclose(weights @ standardized[:, :3] ** 2, 1., atol=1e-14)
        np.testing.assert_array_equal(standardized[:, 3], 0.)
        scores = model.transform(h, feature_producer_identity=PRODUCER)
        np.testing.assert_allclose(scores.T @ (weights[:, None] * scores),
                                   np.diag(model.singular_values ** 2), atol=1e-13)
        np.testing.assert_allclose(model.components @ model.components.T, np.eye(2), atol=1e-14)

    def test_default_eight_components_never_shrinks_silently(self):
        h, cases, ids, weights = fixture()
        with self.assertRaisesRegex(ValueError, "components"):
            WeightedPCAProjection.fit(h, weights, fit_row_ids=ids, fit_case_ids=cases,
                feature_producer_identity=PRODUCER, fit_boundary="constructed",
                ancestry={"origin": "constructed"})
        rng = np.random.default_rng(17)
        large_toy = rng.normal(size=(24, 20))
        cases = ("B1",) * 8 + ("C1",) * 8 + ("D1",) * 8
        accepted = WeightedPCAProjection.fit(large_toy, source_balanced_weights(cases),
            fit_row_ids=tuple(f"constructed:{i}" for i in range(24)), fit_case_ids=cases,
            feature_producer_identity="constructed20channels", fit_boundary="constructed",
            ancestry={"origin": "constructed"})
        self.assertEqual(accepted.components.shape, (8, 20))
        with self.assertRaisesRegex(ValueError, "rank"):
            WeightedPCAProjection.fit(np.ones((9, 4)), fixture()[3], fit_row_ids=fixture()[2],
                fit_case_ids=fixture()[1], feature_producer_identity=PRODUCER,
                fit_boundary="constructed", ancestry={"origin": "constructed"}, n_components=2)

    def test_fit_only_ids_producer_and_source_law_are_explicit(self):
        h, cases, ids, weights = fixture()
        model = projection()
        before = model.identity
        unseen = np.array([[11., -2., 3., 7.]])
        self.assertEqual(model.transform(unseen, feature_producer_identity=PRODUCER).shape, (1, 2))
        self.assertEqual(model.identity, before)
        with self.assertRaisesRegex(ValueError, "producer"):
            model.transform(unseen, feature_producer_identity="other encoder")
        with self.assertRaisesRegex(ValueError, "B1.*C1.*D1"):
            source_balanced_weights(("B1", "C1", "E1"))
        with self.assertRaisesRegex(ValueError, "balanced"):
            WeightedPCAProjection.fit(h, np.ones(9) / 9, fit_row_ids=ids, fit_case_ids=cases,
                feature_producer_identity=PRODUCER, fit_boundary="constructed",
                ancestry={"origin": "constructed"}, n_components=2)
        h[:] = 999.
        np.testing.assert_allclose(model.center, fixture()[3] @ fixture()[0], atol=1e-14)

    def test_positive_native_program_head_complete_mask_unit_exposure(self):
        model = checkpoint()
        predictions = model.predict_means(np.array([[1., 2., 3., 5.], [7., 2., 1., 5.]]),
                                          feature_producer_identity=PRODUCER)
        self.assertEqual(predictions.shape, (2, 2))
        self.assertTrue(np.isfinite(predictions).all() and (predictions > 0).all())
        self.assertEqual(tuple(model.program_definitions), ("A2", "B4"))
        self.assertEqual(model.fit_metadata["exposure"], "unit; no observed library total")
        self.assertEqual(model.fit_metadata["initialization_origin"], "fitting_program_counts_only")
        np.testing.assert_allclose(model.initial_program_means, [2., 4 / 3], atol=1e-15)
        self.assertEqual(model.head.W.shape, (2, 5))
        self.assertEqual(model.fit_metadata["l2_lambda"], 1.)
        self.assertEqual(model.fit_metadata["penalty_intercept_index"], 0)
        self.assertEqual(model.fit_metadata["objects"], 1)
        self.assertEqual(model.projection.fit_costs["standardizer"]["objects"], 1)
        self.assertEqual(model.projection.fit_costs["pca"]["objects"], 1)
        self.assertEqual(model.fit_metadata["accepted_steps"], 4)
        self.assertGreaterEqual(model.fit_metadata["seconds"], 0.)
        self.assertEqual(model.fit_metadata["status"], "max_steps")
        for before, after in zip(model.training_trace, model.training_trace[1:]):
            self.assertLess(after["loss"], before["loss"])
            self.assertEqual(before["next_step_size"], .5 ** before["next_step_halvings"])
            self.assertLessEqual(after["loss"], before["loss"] -
                1e-4 * before["next_step_size"] * before["gradient_norm"] ** 2)

    def test_full_feature_l2_objective_gradient_excludes_intercept(self):
        pca = projection()
        h = fixture()[0][[0, 4, 7]]
        full = pca.standardize(h, feature_producer_identity=PRODUCER)
        features = np.column_stack((np.ones(3), full))
        y, weights = np.array([[0., 3.], [2., 0.], [4., 1.]]), np.ones(3) / 3
        w = np.array([[.1, .2, -.1, .05, 0.], [-.2, -.15, .1, 0., .04]])
        fixed = ReferenceMeanDictionary(np.eye(2), ("A2", "B4"),
            ("fixed program identity, no RNA reference",), {"origin": "constructed"})

        def objective(parameter, penalty):
            model = MeanBridge(fixed, PositiveImageCoefficientHead(parameter),
                               ("A2", "B4"), "constructed")
            return _penalized_loss(model, features, y, weights, penalty)

        raw_loss, raw_gradient = objective(w, 0.)
        loss, gradient = objective(w, 1.)
        self.assertAlmostEqual(loss - raw_loss, .5 * np.sum(w[:, 1:] ** 2))
        np.testing.assert_array_equal(gradient[:, 0], raw_gradient[:, 0])
        np.testing.assert_allclose(gradient[:, 1:] - raw_gradient[:, 1:], w[:, 1:], atol=1e-15)
        numeric = np.empty_like(w)
        eps = 1e-6
        for index in np.ndindex(w.shape):
            plus, minus = w.copy(), w.copy()
            plus[index] += eps
            minus[index] -= eps
            numeric[index] = (objective(plus, 1.)[0] - objective(minus, 1.)[0]) / (2 * eps)
        np.testing.assert_allclose(gradient, numeric, atol=2e-9, rtol=2e-6)

    def test_head_rejects_incomplete_rows_extra_genes_and_foreign_feature_rows(self):
        h, cases, ids, _ = fixture()
        subset = np.array([0, 4, 7])
        args = dict(projection=projection(), H=h[subset], program_counts=np.ones((3, 2)),
            complete_native_rows=np.ones(3, dtype=bool), row_weights=np.ones(3) / 3,
            fit_row_ids=tuple(ids[i] for i in subset), fit_case_ids=tuple(cases[i] for i in subset),
            feature_producer_identity=PRODUCER, program_definitions=PROGRAMS,
            training_ancestry={"origin": "constructed"}, fit_boundary="constructed",
            options=ArmijoOptions(max_accepted_steps=0))
        with self.assertRaisesRegex(ValueError, "complete"):
            fit_program_means(**{**args, "complete_native_rows": np.array([True, False, True])})
        with self.assertRaisesRegex(ValueError, "two"):
            fit_program_means(**{**args, "program_counts": np.ones((3, 6))})
        with self.assertRaisesRegex(ValueError, "integer"):
            fit_program_means(**{**args, "program_counts": np.ones((3, 2)) * .5})
        changed_h = h[subset].copy()
        changed_h[0, 0] += 1.
        with self.assertRaisesRegex(ValueError, "feature.*identity"):
            fit_program_means(**{**args, "H": changed_h})
        with self.assertRaisesRegex(ValueError, "subset"):
            fit_program_means(**{**args, "fit_row_ids": ("E1:new", ids[4], ids[7])})
        with self.assertRaisesRegex(ValueError, "case"):
            fit_program_means(**{**args, "fit_case_ids": ("C1", "B1", "D1")})
        with self.assertRaisesRegex(ValueError, "program"):
            fit_program_means(**{**args, "program_definitions": {"A2": ("wrong",), "B4": PROGRAMS["B4"]}})

    def test_exact_projection_and_checkpoint_reload_binds_actual_parameters_and_ancestry(self):
        work = Path("work/query_pilot_v001/constructed_learning_artifacts")
        work.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=work) as temporary:
            stem = Path(temporary) / "checkpoint"
            pca_stem = Path(temporary) / "projection"
            model = checkpoint()
            model.save(stem)
            model.projection.save(pca_stem)
            restored = ProgramMeanCheckpoint.load(stem)
            restored_pca = WeightedPCAProjection.load(pca_stem)
            h = fixture()[0]
            np.testing.assert_array_equal(model.predict_means(h, feature_producer_identity=PRODUCER),
                restored.predict_means(h, feature_producer_identity=PRODUCER))
            np.testing.assert_array_equal(model.projection.transform(h, feature_producer_identity=PRODUCER),
                restored_pca.transform(h, feature_producer_identity=PRODUCER))
            self.assertEqual(model.identity, restored.identity)
            self.assertEqual(model.projection.identity, restored_pca.identity)
            self.assertEqual(dict(model.training_ancestry), dict(restored.training_ancestry))
            with np.load(Path(str(stem) + ".npz"), allow_pickle=False) as arrays:
                self.assertIn("head_W", arrays.files)
                self.assertTrue(all(arrays[key].dtype != object for key in arrays.files))
                self.assertNotIn("program_counts", arrays.files)
                saved = {key: arrays[key].copy() for key in arrays.files}
            saved["head_W"][0, 0] += .1
            np.savez(Path(str(stem) + ".npz"), **saved)
            with self.assertRaisesRegex(ValueError, "integrity"):
                ProgramMeanCheckpoint.load(stem)
            metadata = json.loads(Path(str(pca_stem) + ".json").read_text(encoding="utf-8"))
            metadata["projection"]["feature_producer_identity"] = "changed"
            Path(str(pca_stem) + ".json").write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "integrity"):
                WeightedPCAProjection.load(pca_stem)


if __name__ == "__main__":
    unittest.main()
