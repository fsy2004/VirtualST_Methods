"""Unit contracts and real paired-cohort stability checks for Stage 2B."""
import inspect
import os
import runpy
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

os.environ.update(OPENBLAS_NUM_THREADS="8", OMP_NUM_THREADS="8", PYTHONDONTWRITEBYTECODE="1")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from virtualst.baselines.models import grouped_folds
from virtualst.baselines.strong import DecoupledRidge, LinearHead
from virtualst.data.loaders import Slide, load_her2st, load_stnet
from virtualst.models.barrier_operator import (
    DESIGNS, BarrierPredictor, ImageDesign, TrainingDesign, center, cross_patient_sum,
    laplacian, orthogonalize, program_prior, program_subspace, resolvent, shrinkage,
)


def toy_slides():
    rng = np.random.default_rng(9)
    patients = ("a", "b", "a", "c", "heldout")
    slides = []
    for i, patient in enumerate(patients):
        n = 19 + i
        counts = rng.poisson(4, size=(n, 25))
        slides.append(Slide(str(i), patient, tuple(map(str, range(counts.shape[1]))),
                            counts, rng.normal(size=(n, 8)), rng.normal(size=(n, 2)),
                            np.arange(n), counts.sum(axis=1), {}))
    return slides


def toy_baseline():
    rng = np.random.default_rng(12)
    return DecoupledRidge(LinearHead("slide", rng.normal(size=(16, 5)), rng.normal(size=5)),
                          LinearHead("spatial", rng.normal(size=(24, 5)), np.zeros(5)))


def cut_graph():
    xy = np.column_stack((np.r_[np.arange(6), 15 + np.arange(6)], np.zeros(12)))
    z = np.repeat([[-10.], [10.]], 6, axis=0)
    image = ImageDesign.from_image(z, xy)
    crossing = (image.i < 6) & (image.j >= 6)
    return image, crossing, z


class Stage2BContracts(unittest.TestCase):
    def test_resolvent_symmetry_mean_degree_and_exact_residual(self):
        image, crossing, z = cut_graph()
        self.assertTrue(crossing.any())
        for w in (image.geometry, image.geometry * np.where(crossing, .2, 1.)):
            lap, _ = laplacian(image, w)
            dense = lap.toarray()
            np.testing.assert_array_equal(dense, dense.T)
            self.assertAlmostEqual(np.trace(dense) / len(z), 1., places=14)
            np.testing.assert_allclose(dense.sum(axis=1), 0., atol=1e-14)
            self.assertGreater(np.linalg.eigvalsh(dense)[1], 0.)
            fields, errors = resolvent(lap, z)
            self.assertTrue(all(f.dtype == np.float64 for f in fields))
            self.assertLess(max(errors), 1e-6)

    def test_morphological_jump_reduces_cross_cut_diffusion(self):
        image, crossing, z = cut_graph()
        sq = ((z[image.i] - z[image.j]) ** 2).sum(axis=1)
        lap_iso, _ = laplacian(image, image.geometry)
        lap_bar, _ = laplacian(image, image.geometry * np.exp(-sq / (2 * 10.)))
        impulse = np.r_[np.ones(6), np.zeros(6)][:, None]
        iso, _ = resolvent(lap_iso, impulse)
        bar, _ = resolvent(lap_bar, impulse)
        for a, b in zip(iso, bar):
            self.assertGreater(a[6:].sum(), b[6:].sum())
            self.assertGreater(b[6:].sum(), 0.)
        self.assertTrue(np.all(sq[crossing] == 400))

    def test_zero_dof_recovers_both_ridge_heads_bitwise(self):
        slides = toy_slides()
        imgs = [ImageDesign.from_image(s.embeddings, s.xy) for s in slides[:-1]]
        fit = TrainingDesign.fit(slides[:-1], imgs)
        baseline = toy_baseline()
        p = fit.q["interaction"].shape[1]
        smoother, actual_dof = shrinkage(p, fit.programs, 0., 3.)
        self.assertEqual(actual_dof, 0.)
        coeff = smoother @ np.ones((p, 5))
        model = BarrierPredictor(baseline, fit.image_model, "interaction", coeff)
        h, xy = slides[-1].embeddings, slides[-1].xy
        expected, actual = baseline.predict(h, xy), model.predict(h, xy)
        self.assertEqual(expected.dtype, actual.dtype)
        self.assertEqual(expected.tobytes(), actual.tobytes())

    def test_cross_patient_moment_cancels_every_self_term(self):
        rng = np.random.default_rng(23)
        md = rng.normal(size=(4, 11, 43))
        reference = sum(a @ b.T for i, a in enumerate(md) for j, b in enumerate(md) if i != j)
        np.testing.assert_allclose(cross_patient_sum(md), reference, atol=1e-13, rtol=1e-13)
        for i in range(4):
            noise = np.zeros_like(md)
            noise[i] = 1e120 * md[i]
            moment = cross_patient_sum(noise)
            np.testing.assert_array_equal(moment, np.zeros((11, 11)))
            p, positive, top = program_subspace(moment)
            self.assertEqual((p.shape[1], positive, top), (0, 0, [0.] * 8))

    def test_damped_projection_and_prior_equations(self):
        rng = np.random.default_rng(6)
        x = center(rng.normal(size=(41, 38)))
        x[:, -2:] = x[:, :2] + 1e-10 * x[:, -2:]
        blocks = [center(rng.normal(size=(len(x), p))) for p in (12, 11, 14)]
        w = rng.uniform(.5, 1.5, len(x))
        w /= w.sum()
        projections, scores, damping = orthogonalize(x, blocks, w)
        gx = x.T @ (w[:, None] * x)
        self.assertAlmostEqual(damping, .01 * np.trace(gx) / x.shape[1], places=14)
        for key, u in zip(DESIGNS, blocks):
            q = scores[key]
            t = projections[key].T
            np.testing.assert_allclose((gx + damping * np.eye(x.shape[1])) @ t, x.T @ (w[:, None] * u),
                                       atol=1e-13, rtol=1e-12)
            np.testing.assert_allclose(q.T @ (w[:, None] * q), np.eye(q.shape[1]), atol=1e-11)
        vectors, positive, _ = program_subspace(np.diag([11, 10, 9, 8, 7, 6, 5, 5, 5, 1, -1]))
        self.assertEqual((vectors.shape[1], positive), (6, 10))
        smooth, dof = shrinkage(11, vectors, 12., 3.)
        self.assertAlmostEqual(dof, .8 * 11, places=12)
        self.assertLess(np.max(np.linalg.eigvalsh(smooth)), 1.)

    def test_blocked_prior_matches_dense_gene_and_patient_formula(self):
        slides = toy_slides()[:-1]
        weights = [np.full(len(s.library), 1 / (3 * (2 if s.patient == "a" else 1) * len(s.library)))
                   for s in slides]
        rng = np.random.default_rng(17)
        q = rng.normal(size=(sum(len(w) for w in weights), 12))
        s, _, diagnostics = program_prior(slides, weights, q, block_size=7)
        w = np.concatenate(weights)
        counts = np.concatenate([r.counts for r in slides])
        lib = np.concatenate([r.library for r in slides])
        prior = (w @ counts) / (w @ lib)
        bounds = np.cumsum([len(a) for a in weights])[:-1]
        a = np.log1p(10000 * (counts + 500 * prior) / (lib[:, None] + 500))
        a = np.concatenate([center(x) for x in np.split(a, bounds)])
        a = np.clip(a / np.maximum(np.sqrt(w @ (a ** 2)), .1), -3., 3.)
        a = np.concatenate([center(x) for x in np.split(a, bounds)])
        pat = np.repeat([r.patient for r in slides], [len(r.library) for r in slides])
        md = [(q[pat == d] * (w[pat == d] / w[pat == d].sum())[:, None]).T @ a[pat == d]
              for d in np.unique(pat)]
        total = sum(md)
        expect = (total @ total.T - sum(x @ x.T for x in md)) / (3 * 2 * a.shape[1])
        self.assertEqual(diagnostics["auxiliary_genes"], 25)
        # The production path sorts exact native gene IDs. Both moments sum all columns.
        np.testing.assert_allclose(s, expect, atol=1e-14, rtol=1e-11)

    def test_heldout_poison_cannot_alter_training_state_or_prediction(self):
        clean = toy_slides()
        h = clean[-1]
        poisoned = clean[:-1] + [replace(h, counts=h.counts + 20_000, library=h.library + 500_000)]
        baseline = toy_baseline()

        def train_and_predict(slides):
            train = [s for s in slides if s.patient != "heldout"]
            images = [ImageDesign.from_image(s.embeddings, s.xy) for s in train]
            fit = TrainingDesign.fit(train, images)
            residual = np.concatenate([center(s.counts[:, :5] - baseline.predict(s.embeddings, s.xy))
                                       for s in train])
            moment = fit.residual_moments(residual)["interaction"]
            smooth, _ = shrinkage(len(moment), fit.programs, 6., 3.)
            k = np.eye(len(moment)) + 3 * (fit.programs @ fit.programs.T)
            beta = smooth @ moment
            query = slides[-1]
            query_image = ImageDesign.from_image(query.embeddings, query.xy)
            model = BarrierPredictor(baseline, fit.image_model, "interaction", beta)
            self.assertEqual(list(inspect.signature(model.predict).parameters), ["embeddings", "xy"])
            with self.assertRaises(TypeError):
                model.predict(query.embeddings, query.xy, library_size=query.library)
            with self.assertRaises(TypeError):
                model.predict(query.embeddings, query.xy, Y=query.counts)
            return [query_image.centered @ fit.image_model.basis, fit.image_model.m,
                    *(fit.image_model.projections[key].T for key in DESIGNS),
                    *(fit.q[key] for key in DESIGNS), fit.s, k, beta,
                    model.predict(query.embeddings, query.xy)]

        for original, changed in zip(train_and_predict(clean), train_and_predict(poisoned)):
            np.testing.assert_array_equal(original, changed)

    def test_inner_cv_grid_scores_equal_direct_patient_mse(self):
        root = Path(__file__).resolve().parents[1]
        cli = runpy.run_path(str(root / "scripts/03_stage2b_barrier_operator.py"))
        rng = np.random.default_rng(71)
        cls = cli["Benchmark"]
        bench = cls.__new__(cls)
        bench.slides = [SimpleNamespace(patient=p, paired_rows=lambda x: x)
                        for p in ("p", "p", "q")]
        sizes = [9, 14, 11]
        base = {i: rng.normal(size=(n, 1500)).astype(np.float32) for i, n in enumerate(sizes)}
        bench.predict_baseline = lambda fit, i: base[i]
        targets = {i: rng.normal(size=a.shape).astype(np.float32) for i, a in base.items()}
        targets[1][:, ::7] = np.nan
        q = {i: {key: rng.normal(size=(n, 12)) for key in DESIGNS} for i, n in enumerate(sizes)}
        fit = SimpleNamespace(programs=np.eye(12)[:, :8])
        moments = {key: rng.normal(size=(12, 1500)) for key in DESIGNS}
        actual = bench.inner_scores(None, fit, moments, range(len(sizes)), q, targets)
        for arm, key in enumerate(cli["ARM_DESIGNS"], 2):
            grid = cli["GRID"][arm]
            for part, slide_ids in zip(actual[arm], ((0, 1), (2,))):
                self.assertEqual(part.shape, (len(grid), 6))
                for j, (h, eta) in enumerate(grid):
                    beta = shrinkage(12, fit.programs, h, eta)[0] @ moments[key]
                    sq = np.concatenate([(targets[i] - (base[i] + q[i][key] @ beta)) ** 2
                                         for i in slide_ids])
                    mse = np.nanmean(sq.reshape(-1, 6, 250), axis=(0, 2))
                    np.testing.assert_allclose(part[j], mse, atol=1e-12, rtol=0)

    def test_real_heldout_q_stability_in_both_cohorts(self):
        for load, folds in ((load_stnet, 5), (load_her2st, 8)):
            with self.subTest(cohort=load.__name__):
                slides = load()
                train, test = grouped_folds([s.patient for s in slides], folds, 42)[0]
                tr = [s for s in slides if s.patient in train]
                fit = TrainingDesign.fit(tr, [ImageDesign.from_image(s.embeddings, s.xy) for s in tr])
                self.assertTrue(all(p.T.shape[0] == 2304 for p in fit.image_model.projections.values()))
                self.assertGreater(fit.diagnostics["ridge_projection"], 0.)
                self.assertLess(max(fit.diagnostics["weighted_whitening_max_error"].values()), 1e-8)
                for heldout in (s for s in slides if s.patient in test):
                    image = ImageDesign.from_image(heldout.embeddings, heldout.xy)
                    q, diag = fit.image_model.query(image)
                    self.assertLess(max(max(x) for x in diag["cholesky_relative_residual"].values()), 1e-6)
                    for key, part in q.items():
                        self.assertTrue(np.isfinite(part).all())
                        np.testing.assert_allclose(part.mean(axis=0), 0., atol=1e-12)
                        self.assertGreater(diag["q_query_rms"][key], 0.)
                        # Training unit RMS sets the natural scale for catastrophic amplification.
                        self.assertLess(diag["q_query_rms"][key], 10.)
                print(f"{load.__name__}: real held-out Q and float64 Cholesky passed", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
