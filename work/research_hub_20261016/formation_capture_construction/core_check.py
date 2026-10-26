"""Invented core derivative check; run only after coordinated source freeze.

No tissue inputs, optimization, efficacy claims or routine-suite invocation.
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from virtualst.formation_capture.core import FormationCapture, SolverConfig


def main():
    torch.set_num_threads(1)
    torch.manual_seed(804)
    torch.set_default_dtype(torch.float64)
    model = FormationCapture(3, 4, 3, 2, hidden=5,
        solver=SolverConfig(rtol=1e-12, atol=1e-14, max_iter=64), gene_chunk=2).double()
    features = torch.tensor([[.1, -.3, .4], [.5, .2, -.7], [-.6, .8, .1], [.3, -.2, -.9]])
    areas = torch.tensor([.5, 1., .75, 1.25])
    edges = torch.tensor([[0, 0, 1, 2], [1, 2, 3, 3]])
    weights = torch.tensor([.8, 1.1, .6, .9])
    contact = torch.tensor([[0., .5, .5, 0.], [.5, 0., 0., .5], [.5, 0., 0., .5], [0., .5, .5, 0.]]).to_sparse().coalesce()
    capture = torch.tensor([[.6, .2, 0., 0.], [0., .3, .4, .1], [.1, 0., .2, .7]]).to_sparse().coalesce()
    kwargs = dict(features=features, areas=areas, edge_index=edges, edge_weight=weights, contact=contact, capture=capture)
    eps = torch.tensor([[[.8, -.5, .3], [-.7, .4, -.8], [.6, .2, -.4], [-.3, .7, .5]],
                        [[-.8, .5, -.3], [.7, -.4, .8], [-.6, -.2, .4], [.3, -.7, -.5]]])

    def draw():
        mu, logs = model.prior(features, areas)
        return mu[None] + logs.exp()[None] * eps

    def dense(w):
        z = w[..., 0].exp()
        p = torch.cat((w[..., 1:], torch.zeros_like(w[..., :1])), -1).softmax(-1)
        e, r, b = model.profiles()
        t = z[..., None] * (p @ e)
        ew = model.conductances(features, edges, weights)
        incidence = torch.zeros(4, 4)
        incidence[torch.arange(4), edges[0]] = 1
        incidence[torch.arange(4), edges[1]] = -1
        lap = incidence.T @ torch.diag(ew) @ incidence
        tau = torch.nn.functional.softplus(model.raw_tau)
        u = torch.stack([torch.linalg.solve(torch.diag(areas) + tau[k] * lap, t[..., k].T).T for k in range(2)], -1)
        eta = model.raw_eta.sigmoid()
        c = eta * torch.einsum("ab,lbk->lak", contact.to_dense(), t / areas[None, :, None]) + (1-eta) * u
        x = model.log_gamma.exp() * (p @ r) * c
        omega = torch.cat((torch.ones_like(x[..., :1]), x), -1) / (1+x.sum(-1, keepdim=True))
        formed = torch.einsum("la,las,lak,skg->lag", z, p, omega, b)
        return torch.einsum("ia,lag->lig", capture.to_dense(), formed)

    def score(rates):
        return (rates.square() * torch.linspace(.3, 1.7, 12).reshape(1, 3, 4)).sum()

    w = draw()
    result = model(w, **kwargs)
    reference = dense(w)
    torch.testing.assert_close(result, reference, atol=1e-11, rtol=1e-10)
    params = dict(model.named_parameters())
    gradients = torch.autograd.grad(score(result), tuple(params.values()))
    dense_gradients = torch.autograd.grad(score(dense(draw())), tuple(params.values()))
    gradient_max = 0.
    for actual, expected in zip(gradients, dense_gradients):
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=2e-8)
        gradient_max = max(gradient_max, float((actual-expected).abs().max()))
    selected = {"raw_sender": (0, 0), "raw_receiver": (1, 1), "raw_profiles": (1, 1, 2),
        "raw_tau": (0,), "raw_eta": (1,), "log_gamma": (0,),
        "interface_net.2.bias": (0,), "prior_net.2.bias": (0,)}
    fd_errors = {}
    analytical = dict(zip(params, gradients))
    for name, index in selected.items():
        parameter = params[name]
        original = float(parameter[index])
        step = 1e-5
        with torch.no_grad():
            parameter[index] = original + step
            plus = float(score(model(draw(), **kwargs)))
            parameter[index] = original - step
            minus = float(score(model(draw(), **kwargs)))
            parameter[index] = original
        numeric = (plus-minus)/(2*step)
        actual = float(analytical[name][index])
        error = abs(numeric-actual)
        assert error < 2e-8 + 2e-5*abs(numeric), (name, numeric, actual)
        fd_errors[name] = error
    # Prior scale path includes the -sigma_z^2/2 correction and sample path.
    index = (model.n_states,)
    parameter = params["prior_net.2.bias"]
    original = float(parameter[index])
    with torch.no_grad():
        parameter[index] = original + 1e-5
        plus = float(score(model(draw(), **kwargs)))
        parameter[index] = original - 1e-5
        minus = float(score(model(draw(), **kwargs)))
        parameter[index] = original
    assert abs((plus-minus)/2e-5-float(analytical["prior_net.2.bias"][index])) < 1e-7
    mu, logs = model.prior(features, areas)
    density = torch.nn.functional.softplus(model.prior_net(features)[:, 0]) + model.positive_floor
    torch.testing.assert_close((mu[:, 0]+.5*logs[:, 0].exp().square()).exp(), areas*density)
    with torch.no_grad():
        nonlinear = model(draw(), **kwargs).mean(0)
        plugin = model(draw().mean(0), **kwargs)
    discrepancy = float((nonlinear-plugin).abs().max())
    assert discrepancy > 1e-5, discrepancy
    assert model.work["adjoint_calls"] > 0
    assert model.work["primal_max_tolerance_ratio"] <= 1
    assert model.work["adjoint_max_tolerance_ratio"] <= 1
    print(json.dumps(dict(status="PASS_INVENTED_CORE_ONLY", dense_gradient_max_error=gradient_max,
        finite_difference_errors=fd_errors, nonlinear_mean_discrepancy=discrepancy, work=model.work), indent=2))


if __name__ == "__main__":
    main()
