"""One invented hierarchy variance/gradient check; ROOT runs only after writer freeze.

No image, dataset, model fitting or scientific efficacy result. Run with src on
PYTHONPATH. Covers unequal areas, exact implicit basis variance and -V/2 gradient.
"""
import json
import torch

from virtualst.formation_capture.evidence import EvidenceIdentity, FixedImageEvidence
from virtualst.formation_capture.hierarchy import AreaHierarchy, HierarchicalImagePrior


def main():
    torch.manual_seed(392)
    dtype = torch.float64
    areas = torch.tensor([1., 2., .5, 1.5], dtype=dtype)
    atom_ids = ("a", "b", "c", "d")
    edges = torch.tensor([[0, 1, 2], [1, 2, 3]])
    hierarchy = AreaHierarchy.build(areas=areas, atom_ids=atom_ids,
        parent_maps=((0, 0, 1, 1), (0, 0)), leaf_edge_index=edges,
        recipe_id="invented-area-tree", coordinate_id="invented-pixels")
    evidence = FixedImageEvidence(torch.linspace(-1, 1, 24, dtype=dtype).reshape(4, 2, 3),
        torch.tensor([[1., 1.], [1., 2.], [1., 1.], [2., 1.]], dtype=dtype), atom_ids,
        EvidenceIdentity("invented", "invented-pixels", "invented-patches", "none", "none", ("invented-only",)))
    model = HierarchicalImagePrior(3, 3, hidden=5, scale_min=.03, scale_max=.15).double()
    encoded = model.encode(evidence, hierarchy)
    # Each leading sample is one coefficient impulse: dense reference ONLY for A=4.
    basis = hierarchy.synthesize(torch.eye(4, dtype=dtype)[..., None])[..., 0].T
    orthogonal_error = (basis.T @ torch.diag(areas) @ basis - torch.eye(4, dtype=dtype)).abs().max()
    variance_reference = basis.square() @ encoded.coefficient_log_std.exp().square()
    variance_error = (variance_reference - encoded.atom_variance).abs().max()
    normalized_loading = basis.abs() * hierarchy.effective_areas.sqrt()[None, :]
    assert torch.allclose(normalized_loading.amax(0), torch.ones(4, dtype=dtype), atol=1e-12)
    assert orthogonal_error < 1e-12 and variance_error < 1e-12
    # Exact Gaussian expectation, not a Monte Carlo efficacy statement.
    zero = torch.zeros((1, 4, 3), dtype=dtype)
    wzero = model.sample_state(encoded, hierarchy, zero)
    expected_mass = torch.exp(wzero[0, :, 0] + .5 * encoded.atom_variance[:, 0])
    assert torch.allclose(expected_mass, areas * encoded.density, atol=1e-12)
    loss = wzero[..., 0].sum()
    parameter = model.scale_head[-1].bias
    analytic = torch.autograd.grad(loss, parameter)[0][0].item()
    base = parameter[0].item()
    eps = 1e-5
    values = []
    for displacement in (eps, -eps):
        with torch.no_grad():
            parameter[0] = base + displacement
        state = model.encode(evidence, hierarchy)
        values.append(model.sample_state(state, hierarchy, zero)[..., 0].sum().item())
    with torch.no_grad():
        parameter[0] = base
    finite_difference = (values[0] - values[1]) / (2 * eps)
    assert abs(analytic - finite_difference) < 1e-7
    # Full differentiable image conditioner, with no QueryInputs detachment.
    model.zero_grad(set_to_none=True)
    state = model.encode(evidence, hierarchy)
    fixed_eps = torch.linspace(-1, 1, 24, dtype=dtype).reshape(2, 4, 3)
    objective = model.sample_state(state, hierarchy, fixed_eps).square().mean() + state.fine_features.square().mean()
    objective.backward()
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    clone = HierarchicalImagePrior(**model.config).double()
    clone.load_state_dict(model.state_dict())
    actual = model.sample_state(state, hierarchy, fixed_eps)
    restored = clone.sample_state(clone.encode(evidence, hierarchy), hierarchy, fixed_eps)
    assert torch.equal(actual, restored)
    # Illegal grouping across a hole/component must fail rather than invent contact.
    try:
        AreaHierarchy.build(areas=areas, atom_ids=atom_ids, parent_maps=((0, 0, 1, 1),),
            leaf_edge_index=torch.tensor([[0], [1]]), recipe_id="disconnected", coordinate_id="invented-pixels")
    except ValueError:
        pass
    else:
        raise AssertionError("disconnected parent accepted")
    print(json.dumps(dict(status="passed", scope="invented hierarchy only", atoms=4,
        orthogonal_max_error=float(orthogonal_error.detach()),
        variance_max_error=float(variance_error.detach()), mean_correction_gradient=analytic,
        finite_difference=finite_difference, work=model.work), indent=2))


if __name__ == "__main__":
    main()
