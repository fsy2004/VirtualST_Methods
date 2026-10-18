"""Constructed first-order learning contracts for the D260/v005 repair.

The finite integer law and the actual neural graph are separate checks.  The
neural check uses one fixed, explicitly nondegenerate constructed current state;
it establishes neither universal random-network escape nor fitted efficacy.
ROOT alone executes this file in its integrated NEW-source check set.
"""
from fractions import Fraction
import unittest

import torch
from torch.nn import functional as F

from v002_fixture import BASE_REFERENCE, backbone_factory, make_batch, make_preprocessing
from virtualst.native_relation_v001.model import (
    NativeRelationModel as FrozenRelationModel,
    RelationConfig as FrozenRelationConfig,
)
from virtualst.native_relation_v002.contracts import NativeImageEncoder
from virtualst.native_relation_v002.model import NativeRelationModel, RelationConfig


_X = (-2, -1, 0, 1, 2)
_Y = (112, 52, 172, 52, 112)
_FIXED_NETWORK_SEED = 37


def _average(values):
    return sum(values, Fraction(0)) / 5


def _finite_loss(parameters):
    """The specified finite family, with an explicit H-only g(x) reader."""
    a0, a1, a2, epsilon, readout = parameters.unbind()
    x = parameters.new_tensor(_X)
    y = parameters.new_tensor(_Y)
    g = y - 100
    u = x + epsilon * x.pow(3)
    centered_y = y - y.mean()
    covariance2 = ((u.square() - u.square().mean()) * centered_y).mean()
    base = parameters.new_tensor(100.)
    inverse_softplus100 = base + torch.log(-torch.expm1(-base))
    logit = (inverse_softplus100 + a0 + a1*x + a2*x.square()
             + readout * torch.asinh(covariance2) * g)
    prediction = F.softplus(logit)
    return (prediction-y).square().mean(), prediction, inverse_softplus100


def _model(model_type, config_type):
    encoder = NativeImageEncoder(backbone_factory(BASE_REFERENCE),
        base_reference=BASE_REFERENCE, adapt_late=True, device="cpu")
    return model_type(encoder, make_preprocessing(),
        config=config_type(width=8, heads=2, probe_width=1, code_width=4,
                           seed=_FIXED_NETWORK_SEED, mode="query"))


def _reference_graph_at_constant_current_probe(model):
    """Real reference probe graph at u=0, with nonconstant reference counts.

    Zeroing the common probe output defines a current state with exact C=0.
    Its weight tangents remain available through the actual image-only probe.
    The ordinary v002 relation-readout initialization is left untouched.
    """
    with torch.no_grad():
        model.probe_output.weight.zero_()
        model.probe_output.bias.zero_()
    reference = make_batch("constant_probe_reference", "p1", n=5, offset=.07)
    query = make_batch("new_query", "new_patient", n=1, offset=.19)
    probe_outputs = []
    handle = model.probe_output.register_forward_hook(
        lambda _module, _inputs, output: probe_outputs.append(output))
    try:
        zeta = model.probe(reference)
    finally:
        handle.remove()
    u, = probe_outputs
    values = zeta.new_tensor([1., 2., 4., 3., 5.])
    centered_zeta = zeta-zeta.mean(0)
    genes = len(model.gene_ids)
    a = zeta.mean(0).reshape(1, 1, 2).expand(1, genes, 2)
    v = centered_zeta.square().mean(0).reshape(1, 1, 2).expand(1, genes, 2)
    C = (centered_zeta*(values-values.mean())[:, None]).mean(0)
    C = C.reshape(1, 1, 2).expand(1, genes, 2)
    available = torch.ones((1, genes), dtype=torch.bool)
    codes = model.codes_from_moments(a, v, C, available)
    encoded = model.encode(query)
    mean, direct = model.means_from_codes(encoded, codes)
    # Invert the actual softplus for an explicit code-to-logit Jacobian.
    selected = mean[0, 0]
    logit = selected + torch.log(-torch.expm1(-selected))
    jacobian_code, jacobian_C = torch.autograd.grad(logit, (codes, C), retain_graph=True)
    # One positive constructed target gives a nonzero residual without summing
    # possibly cancelling query/patient/gene contributions.  No fit is run.
    target = direct[0, 0].detach()+1
    loss = (selected-target).square()
    da, dv, dC, dzeta, du, probe_gradient, readout_gradient = torch.autograd.grad(
        loss, (a, v, C, zeta, u, model.probe_output.weight,
               model.relation_readout.weight))
    return dict(zeta=zeta.detach(), C=C.detach(), codes=codes.detach(),
        mean=mean.detach(), direct=direct.detach(), jacobian_code=jacobian_code.detach(),
        jacobian_C=jacobian_C.detach(), da=da.detach(), dv=dv.detach(), dC=dC.detach(),
        dzeta=dzeta.detach(), u=u.detach(), du=du.detach(),
        probe_gradient=probe_gradient.detach(),
        readout_gradient=readout_gradient.detach(), values=values)


class LearningContractsV002Tests(unittest.TestCase):
    def test_exact_integer_law_and_accessible_covariance_tangent(self):
        x = tuple(map(Fraction, _X))
        y = tuple(map(Fraction, _Y))
        g = tuple(35*t**4-155*t**2+72 for t in x)
        self.assertEqual(g, tuple(map(Fraction, (12, -48, 72, -48, 12))))
        self.assertEqual(y, tuple(100+t for t in g))
        self.assertTrue(all(t.denominator == 1 and t >= 0 for t in y))
        for power in (0, 1, 2, 3):
            self.assertEqual(_average(t**power*h for t, h in zip(x, g)), 0)
        self.assertEqual(_average(t**4*h for t, h in zip(x, g)), Fraction(288, 5))
        self.assertEqual(_average(t**6*h for t, h in zip(x, g)), 288)
        self.assertEqual(_average(h*h for h in g), 2016)
        self.assertEqual(2*Fraction(576, 5)*2016, Fraction(2322432, 5))
        for epsilon in (Fraction(-1, 8), Fraction(0), Fraction(1, 10)):
            u = tuple(t+epsilon*t**3 for t in x)
            # E[g]=0, so these uncentered products equal centered covariances.
            self.assertEqual(_average(t*h for t, h in zip(u, g)), 0)
            self.assertEqual(_average(t*t*h for t, h in zip(u, g)),
                             Fraction(576, 5)*epsilon+288*epsilon**2)
        # A scale-only probe cannot use this direction: both polynomial
        # covariance coefficients are identically zero for every scale.
        self.assertEqual(_average(t*h for t, h in zip(x, g)), 0)
        self.assertEqual(_average(t*t*h for t, h in zip(x, g)), 0)

    def test_finite_family_is_first_order_stationary_at_zero_readout(self):
        parameters = torch.zeros(5, dtype=torch.float64, requires_grad=True)
        loss, prediction, _ = _finite_loss(parameters)
        gradient, = torch.autograd.grad(loss, parameters)
        torch.testing.assert_close(prediction, torch.full_like(prediction, 100.), rtol=0., atol=0.)
        self.assertEqual(float(loss.detach()), 2016.)
        # The direct gradients cancel nonzero float64 reduction terms.  The
        # exact Fraction identities above establish the mathematical zeros;
        # 1e-12 allows only roundoff at this fixed count/polynomial scale.
        torch.testing.assert_close(gradient[:3], torch.zeros_like(gradient[:3]),
                                   rtol=0., atol=1e-12)
        torch.testing.assert_close(gradient[3:], torch.zeros_like(gradient[3:]),
                                   rtol=0., atol=0.)

    def test_nonzero_readout_retains_null_value_and_exact_probe_derivative(self):
        for readout in (.25, -.4):
            with self.subTest(readout=readout):
                parameters = torch.tensor([0., 0., 0., 0., readout],
                    dtype=torch.float64, requires_grad=True)
                loss, prediction, inverse_softplus100 = _finite_loss(parameters)
                gradient, = torch.autograd.grad(loss, parameters)
                torch.testing.assert_close(prediction, torch.full_like(prediction, 100.), rtol=0., atol=0.)
                expected = -(2322432/5)*readout*torch.sigmoid(inverse_softplus100)
                torch.testing.assert_close(gradient[3], expected, rtol=1e-13, atol=1e-10)
                torch.testing.assert_close(gradient[:3],
                    torch.zeros(3, dtype=torch.float64), rtol=0., atol=1e-12)
                torch.testing.assert_close(gradient[4],
                    torch.zeros_like(gradient[4]), rtol=0., atol=0.)
                self.assertGreater(float(gradient[3].detach().abs()), 0.)

    def test_actual_fixed_query_graph_keeps_C0_reference_gradient(self):
        repaired = _model(NativeRelationModel, RelationConfig)
        frozen = _model(FrozenRelationModel, FrozenRelationConfig)
        repaired_state, frozen_state = repaired.state_dict(), frozen.state_dict()
        for name, value in frozen_state.items():
            if name == "relation_readout.weight" or name.startswith("readout_adapter."):
                continue
            self.assertIn(name, repaired_state)
            torch.testing.assert_close(repaired_state[name], value, rtol=0., atol=0., msg=name)
        self.assertGreater(float(repaired.relation_readout.weight.detach().norm()), 0.)
        self.assertTrue(torch.equal(frozen.relation_readout.weight,
                                    torch.zeros_like(frozen.relation_readout.weight)))
        new = _reference_graph_at_constant_current_probe(repaired)
        old = _reference_graph_at_constant_current_probe(frozen)
        torch.testing.assert_close(new["direct"], old["direct"], rtol=0., atol=0.)
        for graph in (new, old):
            for name in ("zeta", "C", "codes", "da", "dv", "readout_gradient"):
                torch.testing.assert_close(graph[name], torch.zeros_like(graph[name]), rtol=0., atol=0., msg=name)
            torch.testing.assert_close(graph["mean"], graph["direct"], rtol=0., atol=0.)
            expected_zeta = ((graph["values"]-graph["values"].mean())[:, None]
                             * graph["dC"].sum((0, 1))[None, :]/5)
            torch.testing.assert_close(graph["dzeta"], expected_zeta, rtol=1e-12, atol=1e-13)
            # Capture u from the actual probe_output forward, then check the
            # actual autograd derivative through zeta=[u,u^2].  At this state
            # u=0, so the square-feature adjoint contributes exactly zero.
            expected_u = (graph["dzeta"][:, :1]
                          + 2*graph["u"]*graph["dzeta"][:, 1:])
            torch.testing.assert_close(graph["du"], expected_u, rtol=1e-12, atol=1e-13)
        # These are checked properties of this one chosen state, not a theorem
        # that every finite pseudorandom initialization has a useful tangent.
        for name in ("jacobian_code", "jacobian_C", "dzeta", "probe_gradient"):
            self.assertTrue(bool(torch.isfinite(new[name]).all()), name)
            self.assertGreater(float(new[name].abs().sum()), 1e-14, name)
            torch.testing.assert_close(old[name], torch.zeros_like(old[name]), rtol=0., atol=0., msg=name)
        # At u=0 the square-probe tangent vanishes; the nonzero linear-C
        # sensitivity and actual probe weight gradient expose the live route.
        self.assertGreater(float(new["jacobian_C"][0, 0, 0].abs()), 1e-14)


if __name__ == "__main__":
    unittest.main()
