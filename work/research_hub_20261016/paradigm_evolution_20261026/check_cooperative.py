"""One targeted invented cooperative-law contract; authored, not run by worker.

Root may execute only after coordinated source freeze. No scientific evidence.
"""
import json
import torch

from virtualst.formation_capture.core import FormationCapture
from virtualst.formation_capture.cooperative import CooperativeFormationCapture


def main():
    torch.manual_seed(392)
    dtype = torch.float64
    model = CooperativeFormationCapture(2, 3, n_states=2, n_channels=2,
        hidden=4, prior_mode="external").to(dtype=dtype)
    x = torch.tensor([[.2, 3.], [4., .7]], dtype=dtype, requires_grad=True)
    p = torch.tensor([[.3, .7], [.6, .4]], dtype=dtype, requires_grad=True)
    omega = model.occupancy_probabilities(x, p)
    raw = torch.stack((torch.ones_like(x[:, 0]), x[:, 0], x[:, 1], x.prod(-1)), -1)
    torch.testing.assert_close(omega, raw / raw.sum(-1, keepdim=True))
    torch.testing.assert_close(omega[:, 3], (x / (1 + x)).prod(-1))
    # Known analytic derivative of the AND coordinate.
    derivative = torch.autograd.grad(omega[:, 3].sum(), x)[0]
    expected = torch.stack((x[:, 1] / (1 + x[:, 1]) / (1 + x[:, 0]).square(),
                            x[:, 0] / (1 + x[:, 0]) / (1 + x[:, 1]).square()), -1)
    torch.testing.assert_close(derivative, expected)

    areas = torch.tensor([1., .7, .4], dtype=dtype)
    edges = torch.tensor([[0, 1], [1, 2]])
    edge_weight = torch.tensor([.8, 1.1], dtype=dtype)
    contact = torch.tensor([[0., 1., 0.], [.4, 0., .6], [0., 1., 0.]], dtype=dtype).to_sparse()
    capture = torch.tensor([[.7, .3, 0.], [0., .4, .6]], dtype=dtype).to_sparse()
    features = torch.tensor([[.2, -.3], [.8, .1], [-.4, .7]], dtype=dtype, requires_grad=True)
    w = torch.tensor([[[.3, -.2], [.1, .6], [-.3, .4]],
                      [[.2, .5], [-.2, -.3], [.4, .1]]], dtype=dtype, requires_grad=True)
    kwargs = dict(features=features, areas=areas, edge_index=edges,
                  edge_weight=edge_weight, contact=contact, capture=capture)
    for mode in ("independent", "pairwise", "exclusive"):
        candidate = CooperativeFormationCapture(2, 3, n_states=2, n_channels=2,
            hidden=4, prior_mode="external", occupancy=mode).to(dtype=dtype)
        rates = candidate(w, **kwargs)
        objective = (rates * torch.arange(1., 13., dtype=dtype).reshape(2, 2, 3)).sum()
        parameters = list(candidate.named_parameters())
        gradients = torch.autograd.grad(objective, [w, features] + [v for _, v in parameters])
        assert all(torch.isfinite(g).all() for g in gradients)
        assert all("prior_net" not in name and "raw_profiles" not in name for name, _ in parameters)
        restored = CooperativeFormationCapture(**candidate.config).to(dtype=dtype)
        restored.load_state_dict(candidate.state_dict())
        torch.testing.assert_close(restored(w, **kwargs), rates)

    # Exact exclusive reduction to the old full formation, including its field.
    old = FormationCapture(2, 3, n_states=2, n_channels=2, hidden=4).to(dtype=dtype)
    exclusive = CooperativeFormationCapture(2, 3, n_states=2, n_channels=2,
        hidden=4, prior_mode="independent", occupancy="exclusive").to(dtype=dtype)
    with torch.no_grad():
        target = exclusive.state_dict()
        for name, value in old.state_dict().items():
            if name in target:
                target[name].copy_(value)
        exclusive.profile_base.copy_(old.raw_profiles[:, 0])
        exclusive.profile_main.copy_(old.raw_profiles[:, 1:] - old.raw_profiles[:, :1])
    left, right = old(w, **kwargs), exclusive(w, **kwargs)
    torch.testing.assert_close(left, right, rtol=1e-10, atol=1e-11)
    gl = torch.autograd.grad(left.square().sum(), (w, features), retain_graph=True)
    gr = torch.autograd.grad(right.square().sum(), (w, features))
    for a, b in zip(gl, gr):
        torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-10)
    print(json.dumps({"status": "PASS", "scope": "invented exact configurations, full gradient connectivity, config reload, exclusive reduction", "scientific_efficacy": "UNMEASURED"}))


if __name__ == "__main__":
    main()
