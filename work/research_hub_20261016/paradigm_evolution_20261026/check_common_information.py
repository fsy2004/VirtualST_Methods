"""Authored, NOT EXECUTED: one invented information-boundary/gradient check.

Root may run only after an explicit collective verification release. No real
pixels, caches, pretrained weights, fitting or scientific efficacy claim.
"""
from dataclasses import replace
import json
import torch

from virtualst.native_image_learning import (
    EvidenceIdentity, SceneGeometry, SceneEvidence, EvidenceScaler,
    ImageEvidenceEncoder, PositiveNativeHead, native_mean_risk,
)


def identity(scene, recipe, layout="none"):
    return EvidenceIdentity(scene, "invented-source", recipe, "invented-tensors", "none",
        "fit-channel-moments", "all-supplied", "relative-pixels", ("invented-only",),
        token_layout=layout, supervision_ancestry="image_only")


def main():
    torch.manual_seed(394)
    dtype = torch.float64
    ids = ("a", "b", "c")
    xy = torch.tensor([[0., 0.], [1., 0.], [2., 0.]], dtype=dtype)
    edges = torch.tensor([[0, 1], [1, 2]])
    base = dict(unit_ids=ids, unit_coordinates=xy, edge_index=edges,
                edge_weight=torch.ones(2, dtype=dtype), full_domain_id="whole-invented",
                canonical_C0_id="invented-C0", coordinate_id="invented-pixels")
    native_g = SceneGeometry("native_index", native_ids=ids, native_coordinates=xy, **base)
    prefix = torch.linspace(-1., 1., 60, dtype=dtype).reshape(3, 5, 4)
    e0 = SceneEvidence("native_prefix", prefix, torch.ones((3, 5), dtype=dtype), native_g,
                       identity("prefix-scene", "prefix-v1", "cls_then_row_major"), grid_shape=(2, 2))
    scale0 = EvidenceScaler.fit([e0], fit_scene_ids=("prefix-scene",), scaler_id="scale0")
    encoder0 = ImageEvidenceEncoder(mode="native_prefix", input_width=4, hidden=8, heads=2).double()
    original = encoder0(e0, scale0)
    permutation = torch.tensor([0, 2, 1, 3, 4])
    permuted = SceneEvidence("native_prefix", prefix[:, permutation], e0.valid, native_g, e0.identity, grid_shape=(2, 2))
    rearranged = encoder0(permuted, scale0)
    arrangement_difference = (original.unit_features - rearranged.unit_features).abs().max().item()
    assert arrangement_difference > 1e-12, "ordered prefix became a permutation-invariant color/token bag"
    try:
        original.require_atoms()
    except ValueError:
        pass
    else:
        raise AssertionError("native prefix incorrectly admitted as atom evidence")

    a = torch.tensor([1., 2., 1.], dtype=dtype)
    c = torch.tensor([[1., .5, 0.], [0., .5, 1.]], dtype=dtype).to_sparse().coalesce()
    g = SceneGeometry("microdomain", native_ids=("n0", "n1"),
        native_coordinates=torch.tensor([[.25, 0.], [1.75, 0.]], dtype=dtype),
        areas=a, capture=c, reference_area_px2=1., capture_kind="probability", **base)
    tokens = torch.linspace(-.7, 1.2, 36, dtype=dtype).reshape(3, 4, 3)
    positions = torch.tensor([[-1., -1.], [1., -1.], [-1., 1.], [1., 1.]], dtype=dtype)
    e1 = SceneEvidence("ordered_tokens", tokens, torch.ones((3, 4), dtype=dtype), g,
                       identity("atom-scene", "ordered-v1"), positions=positions)
    scale = EvidenceScaler.fit([e1], fit_scene_ids=("atom-scene",), scaler_id="scale")
    encoder = ImageEvidenceEncoder(mode="ordered_tokens", input_width=3, hidden=8, heads=2).double()
    context = encoder(e1, scale)
    changed_capture = torch.tensor([[.3, .3, 0.], [0., .7, .5]], dtype=dtype).to_sparse().coalesce()
    g2 = replace(g, capture=changed_capture, canonical_C0_id="invented-C0-other")
    context2 = encoder(replace(e1, geometry=g2), scale)
    assert torch.equal(context.unit_features, context2.unit_features)
    assert torch.equal(context.full_summary, context2.full_summary)
    assert not torch.equal(context.capture_summary, context2.capture_summary)
    head = PositiveNativeHead(hidden=8, n_genes=2, pooling="attention").double()
    mu = head(context)
    subset = head(context, native_ids=("n1",))
    assert torch.allclose(subset, mu[1:2], atol=1e-12, rtol=1e-12)
    loss = native_mean_risk(mu, torch.tensor([[3., 1.], [2., 4.]], dtype=dtype), torch.ones((2, 2), dtype=torch.bool))
    loss.backward()
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in encoder.parameters())
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in head.parameters())
    clone = ImageEvidenceEncoder(**encoder.config).double()
    clone.load_state_dict(encoder.state_dict())
    restored_scale = EvidenceScaler.from_dict(scale.to_dict())
    assert torch.equal(context.unit_features, clone(e1, restored_scale).unit_features)
    anchors = encoder.encode_anchors([e1], (("atom-scene", "b"),), scale, encoder_state_id="same-state")
    assert torch.equal(anchors, context.kernel_features()[1:2])
    encoder.assert_current(context)
    with torch.no_grad():
        next(encoder.parameters()).add_(.001)
    try:
        encoder.assert_current(context)
    except ValueError:
        pass
    else:
        raise AssertionError("stale context accepted after parameter change")
    try:
        replace(e0, identity=replace(e0.identity, supervision_ancestry="fitting_rna", ancestry_fit_group_ids=("held-group",)))
    except ValueError:
        pass
    else:
        raise AssertionError("RNA-trained native prefix accepted as original image-only evidence")
    print(json.dumps(dict(status="passed", evidence="invented only", arrangement_difference=arrangement_difference,
                          capture_independent_source=True, complete_gradient=True,
                          encoder_work=encoder.work, head_work=head.work), indent=2))


if __name__ == "__main__":
    main()
