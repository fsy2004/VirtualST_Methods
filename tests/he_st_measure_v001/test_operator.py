import json
import unittest
import numpy as np
import torch
from virtualst.he_st_measure_v001.operator import SupportOperator


class OperatorChecks(unittest.TestCase):
    def setUp(self):
        self.A = np.array([[2., 0., .5], [0., .3, 1.2]], dtype=np.float64)
        self.op = SupportOperator.from_dense(self.A, support_ids=("s0", "s1"), atom_ids=("a0", "a1", "a2"))

    def test_forward_and_adjoint_preserve_unequal_mass(self):
        v = np.array([[1., 2.], [3., 4.], [5., 6.]])
        q = np.array([[.2, -.3], [.7, .8]])
        np.testing.assert_allclose(self.op.forward(v), self.A @ v, atol=1e-15)
        np.testing.assert_allclose(self.op.adjoint(q), self.A.T @ q, atol=1e-15)
        self.assertAlmostEqual(float(np.sum(self.op.forward(v) * q)), float(np.sum(v * self.op.adjoint(q))), places=13)
        np.testing.assert_array_equal(self.op.forward(np.ones(3)), np.array([2.5, 1.5]))

    def test_torch_pixel_downstream_gradient_uses_sparse_adjoint(self):
        v = torch.tensor([[.4, .8], [.9, 1.1], [1.4, .3]], dtype=torch.float64, requires_grad=True)
        q = torch.tensor([[.2, -.3], [.7, .8]], dtype=torch.float64)
        (self.op.forward(v) * q).sum().backward()
        np.testing.assert_allclose(v.grad.numpy(), self.A.T @ q.numpy(), atol=1e-15)
        np.testing.assert_allclose(self.op.adjoint(q).numpy(), self.A.T @ q.numpy(), atol=1e-15)

    def test_structural_zeros_and_immutable_state(self):
        self.assertEqual(self.op.nnz, 4)
        np.testing.assert_array_equal(self.op.to_dense(), self.A)
        with self.assertRaises(ValueError):
            self.op.values.flags.writeable = True
        self.A[0, 0] = 99.
        self.assertEqual(self.op.to_dense()[0, 0], 2.)

    def test_json_roundtrip_bound_identity(self):
        saved = json.loads(json.dumps(self.op.to_jsonable(), allow_nan=False))
        loaded = SupportOperator.from_jsonable(saved)
        self.assertEqual(loaded.identity, self.op.identity)
        saved["values"][0] += 1.
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            SupportOperator.from_jsonable(saved)

    def test_invalid_empty_negative_nonfinite_and_duplicate_ids(self):
        for a in ([[0., 0.]], [[1., -1.]], [[float("nan"), 1.]]):
            with self.subTest(a=a), self.assertRaises(ValueError):
                SupportOperator.from_dense(a)
        with self.assertRaises(ValueError):
            SupportOperator.from_dense(np.eye(2), support_ids=("same", "same"))
        with self.assertRaises(ValueError):
            SupportOperator(np.array([0, 0]), np.array([0, 0]), np.array([1., 1.]), (1, 1), ("s",), ("a",))

    def test_dtype_dimension_and_nonfinite_rejection(self):
        for value in (np.ones(3, dtype=np.float32), np.ones(2), np.array([1., float("inf"), 2.])):
            with self.assertRaises(ValueError):
                self.op.forward(value)
        with self.assertRaises(ValueError):
            self.op.forward(torch.ones(3, dtype=torch.float32))


if __name__ == "__main__":
    unittest.main()
