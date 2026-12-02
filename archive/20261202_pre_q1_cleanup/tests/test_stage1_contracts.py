"""Stage 1 real-data loader, leakage, decomposition and inference contracts."""
import inspect
import os
import sys
import unittest
from dataclasses import replace
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["OMP_NUM_THREADS"] = "8"

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from virtualst.baselines.models import ALPHAS, RidgeDesign, Scaler, constant, grouped_folds, import_cuda
from virtualst.data.loaders import GeneMoments, load_stnet, read_json, ROOT
from virtualst.eval.metrics import slide_scores


def check_ridge_path(test, slide, torch=None):
    for shape in ((64, 96), (160, 96)):
        with test.subTest(shape=shape):
            n, p = shape
            x = slide.embeddings[:n, :p].copy()
            x[:, -1] = x[:, 0]
            y = np.log1p(slide.counts[:n, :12].astype(np.float32))
            ridge = RidgeDesign(x, torch)
            z = ridge.scaler.transform(x).astype(np.float64)
            query = ridge.scaler.transform(slide.embeddings[n:n + 20, :p])
            mean = y.mean(axis=0, dtype=np.float64).astype(np.float32)
            expected = z.T @ (y - mean)
            gram = z.T @ z
            path = list(ridge.path(y))
            test.assertEqual(tuple(alpha for alpha, _, _ in path), ALPHAS)
            for alpha, beta, intercept in path:
                direct = np.linalg.solve(gram + (n * alpha) * np.eye(p), expected)
                np.testing.assert_array_equal(intercept, mean)
                np.testing.assert_allclose(beta, direct, atol=1e-5, rtol=0)
                np.testing.assert_allclose(query @ beta + intercept,
                                           query @ direct + mean, atol=1e-5, rtol=0)


class Stage1Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.slides = load_stnet(sections=("BC23209_C1", "BC23268_C1", "BC23269_C1"))

    def test_zero_patient_overlap(self):
        spec = read_json(ROOT / "DATA_MANIFEST.json")["datasets"]["STNet"]
        with_ids = [read_json(p)["patient"]
                    for p in (ROOT / spec["counts_dir"]).glob("*/counts.json")]
        folds = grouped_folds(with_ids, 5, 42)
        self.assertEqual(folds, grouped_folds(with_ids[::-1], 5, 42))
        self.assertEqual(sorted(p for _, test in folds for p in test), sorted(set(with_ids)))
        self.assertEqual(len(set(with_ids)), 23)
        for train, test in folds:
            self.assertFalse(set(train) & set(test))
            for inner_train, inner_test in grouped_folds(train, 3, 42):
                self.assertFalse(set(inner_train) & set(inner_test))
                self.assertFalse((set(inner_train) | set(inner_test)) & set(test))

    def test_gene_selection_and_scaler_use_training_only(self):
        train = [0, 1]
        assessment = self.slides[-1]
        poison = assessment.counts.copy()
        poison[:, :800] += 100_000
        poisoned = replace(assessment, counts=poison, library=poison.sum(axis=1, dtype=np.int64))
        a = GeneMoments(self.slides, [s.library for s in self.slides])
        b = GeneMoments([*self.slides[:-1], poisoned], [self.slides[0].library, self.slides[1].library, poisoned.library])
        for panel in ("top250_mean", "top250_hvg"):
            np.testing.assert_array_equal(a.rank(train, panel), b.rank(train, panel))
            self.assertFalse(np.array_equal(a.rank([0, 1, 2], panel), b.rank([0, 1, 2], panel)))
        x = np.stack([s.embeddings[:30] for s in self.slides]).reshape(90, 768)
        candidate = x.copy()
        candidate[60:] *= -1000
        indices = np.arange(60)
        clean, changed = Scaler.fit(x, indices), Scaler.fit(candidate, indices)
        np.testing.assert_array_equal(clean.mean, changed.mean)
        np.testing.assert_array_equal(clean.std, changed.std)
        self.assertFalse(np.array_equal(clean.std, Scaler.from_training(candidate).std))

    def test_exact_mse_decomposition(self):
        training, _, held_out = self.slides
        genes = sorted(set(training.genes) & set(held_out.genes))[:250]
        t = training.counts[:, [training.genes.index(g) for g in genes]].astype(np.float32)
        y = held_out.counts[:, [held_out.genes.index(g) for g in genes]]
        model = RidgeDesign(training.embeddings).predictors(t, [.1], [len(genes)], "spot")[0]
        output = model.predict(held_out.embeddings, held_out.xy)
        s = slide_scores(y, output)
        np.testing.assert_allclose(s["total_mse"], s["between_slide_bias_mse"] + s["within_slide_mse"],
                                   atol=1e-6, rtol=0)
        self.assertGreater(s["between_slide_bias_mse"].sum(), 0)
        self.assertGreater(s["within_slide_mse"].sum(), 0)

    def test_ridge_path_matches_direct_solve(self):
        check_ridge_path(self, self.slides[0])

    def test_cuda_ridge_path_matches_direct_solve(self):
        try:
            torch = import_cuda()
        except (ImportError, OSError, RuntimeError) as error:
            self.skipTest(str(error))
        check_ridge_path(self, self.slides[0], torch)

    def test_inference_api_accepts_only_he_and_coordinates(self):
        source, _, query = self.slides
        model = constant(source.counts[:, :250])
        self.assertEqual(tuple(inspect.signature(model.predict).parameters), ("embeddings", "xy"))
        self.assertEqual(model.predict(query.embeddings, query.xy).shape,
                         (len(query.embeddings), 250))
        for prohibited in ("Y", "library_size"):
            with self.assertRaises(TypeError):
                model.predict(query.embeddings, query.xy, **{prohibited: query.counts})


if __name__ == "__main__":
    unittest.main()
