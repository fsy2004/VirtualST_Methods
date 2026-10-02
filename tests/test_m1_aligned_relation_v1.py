"""One D141 author receipt: exactly 12 fit callbacks and two solve oracles.

Invoke this file once. It is a small generic behavior/mathematics check, never
HER2ST efficacy, a resource fixture, or an invitation to run historic suites.
"""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys
import unittest

import numpy as np

MODULE_PATH = Path(__file__).resolve().parents[1] / "src" / "m1_aligned_relation_v1.py"
spec = importlib.util.spec_from_file_location("d141_new_learner", MODULE_PATH)
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)

RECEIPT = {"callbacks": 0, "independent_linear_solve_oracles": 0,
           "checks": [], "counters": {}, "scientific_utility": "NOT_TESTED"}


def image(patient: str, n: int, constant: bool = False) -> dict:
    e = np.zeros((n, 768))
    if not constant:
        t = np.arange(n, dtype=float)
        e[:, :4] = np.column_stack((t / n, np.sin(t + .2), np.cos(2 * t), (t % 3) / 3))
        e[-1] = e[-2]  # exact duplicate endpoint functions, all rows retained
    he = np.zeros((n, 4))
    he[:, 1] = 1.
    he[:, 2] = 1.
    if not constant:
        he[:, 0] = np.arange(n) / n
        # Keep duplicate endpoints exactly equal in all predictor coordinates.
        he[-1] = he[-2]
    xy = np.column_stack((np.arange(n) % 3, np.arange(n) // 3)).astype(float)
    return {"patient": patient, "native_ids": tuple(f"{i:03d}" for i in range(n)),
            "embeddings": e, "he_metadata": he, "grid_coordinates": xy,
            "source_pins": {"generic": "toy-only"}}


def truth(img: dict, invalid: bool = False) -> dict:
    n = len(img["native_ids"])
    yy = .2 + .07 * np.sin(np.arange(n) + (0 if img["patient"] == "P" else .4))
    valid = np.ones(n, dtype=bool)
    if invalid:
        valid[-1] = False
        yy[-1] = np.nan
    return {"patient": img["patient"], "native_ids": img["native_ids"],
            "y_fraction": yy, "valid": valid}


class D141AuthorChecks(unittest.TestCase):
    def test_single_bounded_receipt(self):
        c = RECEIPT["counters"]
        imgs = {p: image(p, n) for p, n in (("P", 7), ("Q", 6))}
        truths = {p: truth(img, invalid=(p == "P")) for p, img in imgs.items()}
        prep = m.prepare(imgs, truths, ("P", "Q"), c)  # callback 1 baseline
        models = {arm: m.fit(prep, arm, .01, c) for arm in m.ARMS}  # callbacks 2..5
        self.assertEqual(c["callbacks_started"], 5)
        self.assertEqual(c["accepted_baseline_fits"], 1)
        self.assertEqual(c["accepted_correction_fits"], 4)
        self.assertEqual(prep.nuisance["R"].shape, (8, 5))
        self.assertEqual(prep.nuisance["baseline_dimension"], 10)
        self.assertEqual(prep.nuisance["software"], m.SOFTWARE)
        RECEIPT["checks"].append("full768+4 exact-zero drop, F-only PCG64/scales/shared baseline")

        # Independent explicit pairs on this tiny fixture, outside production.
        G = np.zeros((28, 28)); g = np.zeros(28)
        E_G = np.zeros_like(models["EDGE_GAUSSIAN_FINITE"].G)
        E_g = np.zeros_like(models["EDGE_GAUSSIAN_FINITE"].g)
        edge = models["EDGE_GAUSSIAN_FINITE"].block
        for obj in prep.patients.values():
            v = obj["valid"]
            ids = obj["image"]["native_ids"]
            valid_indices = sorted(np.flatnonzero(v), key=lambda i: ids[i])
            z, muA, muV = obj["z"], obj["z"].mean(axis=0), obj["z"][v].mean(axis=0)
            delta = muA - muV
            rows, labels, edge_rows = [], [], []
            aa, bb = m._endpoint_columns(obj, edge, c)
            all_u = aa.mean(axis=0)[None, :] * bb - bb.mean(axis=0)[None, :] * aa
            v_u = aa[v].mean(axis=0)[None, :] * bb - bb[v].mean(axis=0)[None, :] * aa
            label_by_i = dict(zip(np.flatnonzero(v), obj["residual"]))
            for ii, i in enumerate(valid_indices):
                for j in valid_indices[ii + 1:]:
                    row = np.array([z[i] @ E @ z[j] + delta @ E @ (z[j] - z[i]) for E in m.BASES])
                    reversed_row = np.array([z[j] @ E @ z[i] + delta @ E @ (z[i] - z[j]) for E in m.BASES])
                    np.testing.assert_allclose(reversed_row, -row, atol=2e-15)
                    raw_edge = aa[i] * bb[j] - bb[i] * aa[j]
                    raw_edge += (all_u[j] - v_u[j]) - (all_u[i] - v_u[i])
                    edge_rows.append(np.concatenate((raw_edge @ edge["normalized_whitening"], row)))
                    rows.append(row)
                    labels.append(label_by_i[j] - label_by_i[i])
            X, d, EX = np.stack(rows), np.array(labels), np.stack(edge_rows)
            G += X.T @ X / (2 * len(d)); g += X.T @ d / (2 * len(d))
            E_G += EX.T @ EX / (2 * len(d)); E_g += EX.T @ d / (2 * len(d))
        np.testing.assert_allclose(models["ALIGNED28"].G, G, rtol=2e-12, atol=2e-13)
        np.testing.assert_allclose(models["ALIGNED28"].g, g, rtol=2e-12, atol=2e-13)
        np.testing.assert_allclose(models["EDGE_GAUSSIAN_FINITE"].G, E_G, rtol=2e-11, atol=2e-12)
        np.testing.assert_allclose(models["EDGE_GAUSSIAN_FINITE"].g, E_g, rtol=2e-11, atol=2e-12)
        RECEIPT["independent_linear_solve_oracles"] += 1
        oracle = np.linalg.solve(G + .01 * np.eye(28), g)
        np.testing.assert_allclose(oracle, models["ALIGNED28"].coefficient, rtol=2e-12, atol=2e-12)
        RECEIPT["independent_linear_solve_oracles"] += 1
        oracle = np.linalg.solve(E_G + .01 * np.eye(len(E_g)), E_g)
        np.testing.assert_allclose(oracle, models["EDGE_GAUSSIAN_FINITE"].coefficient, rtol=2e-10, atol=2e-11)
        RECEIPT["checks"].append("aligned28 and Gaussian+exact28 pair-free statistics equal independent explicit-pair objectives/solves")

        # The edge exact28 block is unchanged, including the cross-statistic.
        np.testing.assert_allclose(edge["G"][-28:, -28:], G, atol=2e-13)
        np.testing.assert_allclose(edge["g"][-28:], g, atol=2e-13)
        native = models["NEIGHBOR_GLOBAL_NATIVE_FINITE"].block
        np.testing.assert_allclose(native["G"][-28:, -28:], models["NATIVE28"].G, atol=2e-13)
        np.testing.assert_allclose(native["g"][-28:], models["NATIVE28"].g, atol=2e-13)
        for block in (edge, native):
            W, K = block["whitening"], block["landmark_Gram"]
            np.testing.assert_allclose(W.T @ K @ W, np.eye(len(K)), atol=1e-10)
            self.assertLessEqual(block["span_certificate"]["whitening_residual"], 1e-10)
        RECEIPT["checks"].append("full RKHS landmark norm and unaltered exact28 inclusion in both controls")

        # Deployed fields remain complete, all-image centered and query-free.
        held = image("H", 8)
        for model in models.values():
            out = m.predict(model, held, c)
            self.assertEqual(out["native_ids"], held["native_ids"])
            self.assertEqual(len(out["raw_field"]), 8)
            self.assertAlmostEqual(float(out["correction_field"].mean()), 0., places=12)
            np.testing.assert_array_equal(out["clipped_field"], np.clip(out["raw_field"], 0, 1))
            restored = m.model_from_state(m.model_state(model))
            saved = m.predict(restored, held, c)
            np.testing.assert_array_equal(saved["raw_field"], out["raw_field"])
            self.assertLessEqual(model.certificate["original_equation_normalized_residual"], 1e-10)
        with self.assertRaises(m.ContractError):
            m.predict(models["ALIGNED28"], {**held, "valid": np.ones(8, dtype=bool)}, c)
        RECEIPT["checks"].append("whole image-only fields, raw cancellation, final one clip, saved-state exact reconstruction, truth rejection")

        # Native-coordinate exact distance ties, undirected union, native ID.
        tie = image("T", 6, constant=True)
        tie["grid_coordinates"] = np.array([[0,0],[1,0],[-1,0],[0,1],[0,-1],[1,1]], dtype=float)
        neighbors = m._neighbors(tie, c)
        self.assertEqual(neighbors[5], [0, 1, 2, 3])
        self.assertTrue(all(i in neighbors[j] for i, row in enumerate(neighbors) for j in row))
        RECEIPT["checks"].append("native four-nearest-neighbor exact ties and undirected union")

        # Pure analytical adverses/nulls; no further fit or solve.
        z = np.zeros((3, 8)); z[0, 0] = .5; z[1, 1] = .5
        q = m._potential(z, c); qc = q - q.mean(axis=0)
        hn = 3 * qc.T @ qc / 3
        ha = hn + m._cycle_stats(z, c) / 3
        self.assertAlmostEqual(hn[0, 0], 2 * .5**4 / 9)
        self.assertAlmostEqual(ha[0, 0], .5**4 / 3)
        common_g = 2 * .2 * .5**2 / 9
        self.assertLess(common_g / (ha[0, 0] + .01), common_g / (hn[0, 0] + .01))
        two = np.zeros((10, 8)); two[:5, 0] = .5; two[5:, 1] = .5
        np.testing.assert_allclose(m._cycle_stats(two, c), np.zeros((28, 28)), atol=1e-15)
        symmetric = np.zeros((4, 8)); symmetric[:, 0] = [-.5, -.2, .2, .5]
        np.testing.assert_array_equal(m._potential(symmetric, c), np.zeros((4, 28)))
        RECEIPT["checks"].append("two-cluster exact native tie, three-code extra shrinkage, zero-mean null")

        constant_images = {p: image(p, 5, constant=True) for p in ("P", "Q")}
        constant_truths = {p: truth(img) for p, img in constant_images.items()}
        zero = m.prepare(constant_images, constant_truths, ("P", "Q"), c)  # callback 6
        self.assertEqual(zero.nuisance["R"].shape, (8, 0))
        self.assertEqual(zero.nuisance["baseline_dimension"], 0)
        for arm in ("EDGE_GAUSSIAN_FINITE", "NEIGHBOR_GLOBAL_NATIVE_FINITE"):
            model = m.fit(zero, arm, .1, c)  # callbacks 7,8
            self.assertEqual(model.block["gaussian_dimension"], 0)
            self.assertEqual(model.block["energy"], 0.)
            np.testing.assert_array_equal(model.coefficient, np.zeros(28))
            out = m.predict(model, constant_images["P"], c)
            self.assertEqual(len(out["raw_field"]), 5)
        RECEIPT["checks"].append("d=0, zero edge function and constant native RKHS block retain rows and exact28")

        with self.assertRaises(m.ContractError):
            m.prepare(imgs, {**truths, "held": truths["P"]}, ("P", "Q"), c)  # callback 9
        with self.assertRaises(m.ContractError):
            m.fit(prep, "ALIGNED28", .001, c)  # callback 10
        wrong = copy.deepcopy(truths)
        wrong["P"]["native_ids"] = tuple(reversed(wrong["P"]["native_ids"]))
        with self.assertRaises(m.ContractError):
            m.prepare(imgs, wrong, ("P", "Q"), c)  # callback 11
        bad_images = copy.deepcopy(imgs)
        bad_images["P"]["count_present"] = np.ones(7, dtype=bool)
        with self.assertRaises(m.ContractError):
            m.prepare(bad_images, truths, ("P", "Q"), c)  # callback 12
        self.assertEqual(c["callbacks_started"], 12)
        self.assertEqual(c["baseline_fit_callbacks"], 5)
        self.assertEqual(c["correction_fit_callbacks"], 7)
        self.assertEqual(c["failed_baseline_fits"], 3)
        self.assertEqual(c["failed_correction_fits"], 1)
        self.assertEqual(RECEIPT["independent_linear_solve_oracles"], 2)
        RECEIPT["checks"].append("exact role join, ID-order join, frozen lambda and excluded count feature fail closed and count attempts")
        RECEIPT["callbacks"] = c["callbacks_started"]


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(D141AuthorChecks)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    RECEIPT["callbacks"] = RECEIPT["counters"].get("callbacks_started", 0)
    RECEIPT["unittest_success"] = result.wasSuccessful()
    RECEIPT["software"] = m.SOFTWARE
    print("D141_AUTHOR_RECEIPT=" + json.dumps(RECEIPT, sort_keys=True))
    sys.exit(0 if result.wasSuccessful() else 1)
