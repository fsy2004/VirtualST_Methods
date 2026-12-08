"""Wave 3 part 1 contracts for optical-only inference and source-only fitting."""

from dataclasses import replace
from io import BytesIO
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from virtualst.baselines import sota_2026_adapters as adapters
from virtualst.models.conditional_gene_router import ConditionalGeneRouter, ObservableSubspace
from virtualst.models.conservative_spatial_field import HaloConv, NativeTokenPyramid
from virtualst.server.highres_token_store import HighResTokenStore


DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
PRECISIONS = [(device, amp) for device in DEVICES for amp in (False, True)
              if device == "cpu" or not amp or torch.cuda.is_bf16_supported()]


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_coarse_halo_only_predicts_a_neighbor_dependent_tile_bias():
    halo = HaloConv(2, halo_mode="coarse_bias")
    mask = torch.tensor([[True, True], [False, True]])
    values = torch.tensor([[1., 1.], [2., 3.], [4., 5.]])
    with torch.no_grad():
        halo.conv.weight.zero_()
        halo.conv.weight[:, :, 1, 2] = torch.eye(2)
        halo.lift.weight.copy_(torch.eye(2))
    xy = torch.rand(3, 16, 2)
    baseline = halo(values, mask, xy)
    assert torch.equal(baseline, baseline[:, :1].expand_as(baseline))
    assert torch.equal(baseline[0, 0], values[1])
    values[1] += 7
    shifted = halo(values, mask, 1 - xy)
    assert torch.equal(shifted[0], values[1].expand_as(shifted[0]))

    with pytest.raises(ValueError, match="halo_mode"):
        HaloConv(2, halo_mode="invalid")
    with pytest.raises(ValueError, match="halo_mode"):
        NativeTokenPyramid(halo_mode="invalid", use_halo=False)


def test_coarse_halo_preserves_native_subcell_contrast_and_gradients():
    torch.manual_seed(82)
    midnight = torch.randn(2, 16, 16, 64, dtype=torch.float64, requires_grad=True)
    phikon = torch.randn(2, 14, 14, 64, dtype=torch.float64, requires_grad=True)
    store = HighResTokenStore.from_arrays(
        midnight.detach().numpy().astype(np.float16), phikon.detach().numpy().astype(np.float16),
        np.zeros((2, 3), dtype=np.float16), np.zeros((2, 2), dtype=np.float16),
        [[0, 0], [0, 1]], footprint_um=16.,
    )
    batch = replace(store.read_window([0]), midnight_spatial=midnight, phikon_spatial=phikon)
    pyramid = NativeTokenPyramid(token_width=4, cls_width=2, cls_dims=(3, 2), halo_mode="coarse_bias").double()
    full = pyramid(batch).h_a
    pyramid.use_halo = False
    local = pyramid(batch).h_a
    shift = full - local
    assert shift.abs().max() > 0
    torch.testing.assert_close(shift, shift[:, :1].expand_as(shift), rtol=0, atol=1e-15)
    contrast = full[:, 0] - full[:, -1]
    assert contrast.abs().max() > 0
    contrast.square().sum().backward()
    for tokens in (midnight, phikon):
        assert torch.isfinite(tokens.grad).all()
        assert tokens.grad[0].abs().sum() > 0
        torch.testing.assert_close(tokens.grad[1], torch.zeros_like(tokens.grad[1]), rtol=0, atol=1e-15)


def _reload(state):
    stream = BytesIO()
    torch.save(state, stream)
    stream.seek(0)
    return torch.load(stream, weights_only=True)


@pytest.mark.parametrize("device", DEVICES)
def test_hybrid_router_exact_e3_insertion_permutation_freeze_and_reload(device):
    torch.manual_seed(82)
    bank = torch.randn(7, 5, dtype=torch.float64, device=device)
    ids = tuple(range(len(bank)))
    weights = bank.new_tensor([.25, .75])
    subspace = ObservableSubspace(torch.eye(3, dtype=bank.dtype, device=device), ids[:2], weights,
                                  bank.new_zeros(3), {"source": "source-anchor-fixture"})

    def make_router():
        return ConditionalGeneRouter(ids, bank, subspace, hidden_dim=8).double()

    router = make_router()
    legacy = _reload(router.state_dict())
    prior = torch.randn(5, 3, dtype=bank.dtype, device=device, requires_grad=True)
    # Centering here intentionally differs from the router's weighted mean.
    center = bank[:2].mean(0)
    router.set_linear_prior(prior, center, prior_scale=.6, residual_scale=.8)
    assert router.has_linear_prior and not router.prior_weight.requires_grad

    phi = torch.randn(2, 16, 3, dtype=bank.dtype, device=device)
    area = 1 + torch.rand_like(phi[..., 0])
    queries = torch.stack((bank[0], bank[4] + .2, bank[1], bank[5] - .3, bank[3]))
    kept = [0, 2, 3]
    permutation = [4, 2, 0, 3, 1]
    full = router(phi, area, descriptors=queries)
    assert torch.equal(full[..., kept], router(phi, area, descriptors=queries[kept]))
    assert torch.equal(full[..., permutation], router(phi, area, descriptors=queries[permutation]))
    assert torch.equal(full[..., [0, 2]], router(phi, area, ids[:2]))
    full.square().sum().backward()
    assert prior.grad is None
    assert router.hypernetwork[0].weight.grad.abs().sum() > 0

    clone = make_router()
    clone.load_state_dict(_reload(router.state_dict()), strict=True)
    assert torch.equal(full, clone(phi, area, descriptors=queries))
    assert next(clone.parameters()).requires_grad

    expected_raw = torch.stack([.6 * ((row - center) @ prior) + .8 * router.hypernetwork(row)
                                for row in bank[:2]])
    router.freeze_reference()
    torch.testing.assert_close(router.anchor_mean_raw, weights @ expected_raw, rtol=1e-14, atol=1e-14)
    assert torch.equal(full, router(phi, area, descriptors=queries))
    assert torch.equal(full[..., kept], router(phi, area, descriptors=queries[kept]))
    assert torch.equal(full[..., permutation], router(phi, area, descriptors=queries[permutation]))
    clone.load_state_dict(_reload(router.state_dict()), strict=True)
    assert torch.equal(full, clone(phi, area, descriptors=queries))
    assert torch.equal(full[..., permutation], clone(phi, area, descriptors=queries[permutation]))
    assert not next(clone.parameters()).requires_grad

    clone.load_state_dict(legacy, strict=True)
    assert not clone.has_linear_prior and clone.prior_weight is None
    assert next(clone.parameters()).requires_grad


HIGH_RES = (adapters.iStarStyleSuperResHead, adapters.TRIPLEXStyleHighResHead,
            adapters.DeepSpotStyleHighResHead, adapters.BLEEPStyleHighResRetriever)
SPOT = (adapters.HisToGeneStyleSpotHead, adapters.BLEEPStyleSpotRetriever,
        adapters.TRIPLEXStyleSpotHead, adapters.DeepSpotStyleSpotHead)
CELL = (adapters.GHISTStyleCellHead, adapters.DeepSpot2CellStyleHead)
RETRIEVERS = (adapters.BLEEPStyleHighResRetriever, adapters.BLEEPStyleSpotRetriever)


@pytest.mark.parametrize("head", HIGH_RES + SPOT + CELL)
@pytest.mark.parametrize("device, amp", PRECISIONS)
def test_adapters_two_donor_optical_prediction_and_finite_backward(head, device, amp):
    torch.manual_seed(82)
    width, genes = 12, 7
    model = head(width, genes, hidden=16).to(device)
    shape = (2, 3, 4) if head in HIGH_RES else (13,)
    source = torch.randn(*shape, width, device=device, requires_grad=True)
    optical = torch.randn_like(source)
    source_expression = torch.rand(*shape, genes, device=device)
    xy = 80 * torch.rand(13, 2, device=device)
    edges = torch.stack((torch.arange(11, device=device), torch.arange(1, 12, device=device)))
    edge_weight = torch.linspace(0, 1, 11, device=device)
    if head in CELL:
        inputs = (optical, edges, edge_weight)
    elif head in SPOT and head not in RETRIEVERS:
        inputs = (optical, xy)
    else:
        inputs = (optical,)

    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=amp, cache_enabled=False):
        if head in RETRIEVERS:
            with pytest.raises(RuntimeError, match="source"):
                model(*inputs)
            loss = model.contrastive_loss(source, source_expression)
            model.set_reference(source_expression)
            bank = model.reference_expression.clone()
            assert not model.reference_expression.requires_grad

        with torch.no_grad():
            prediction = model(*inputs)
        assert prediction.shape == (*shape, genes)
        assert torch.isfinite(prediction).all()
        with pytest.raises(TypeError, match="target_expression"):
            model(*inputs, target_expression=object())

        source_prediction = model(source, *inputs[1:])
        if head in HIGH_RES:
            assert (prediction > 0).all()
            child_counts = source_expression.sum(dim=2)
            counts = source_expression.sum(dim=(1, 2))
            prediction_loss = adapters.iStarStyleSuperResHead.parent_loss(source_prediction, counts, poisson=True)
            manual = F.mse_loss(source_prediction.sum(dim=(1, 2)), counts)
            torch.testing.assert_close(adapters.iStarStyleSuperResHead.parent_loss(source_prediction, counts), manual)
            child_loss = F.mse_loss(source_prediction.sum(2), child_counts)
            torch.testing.assert_close(
                adapters.iStarStyleSuperResHead.parent_loss(source_prediction, child_counts), child_loss,
            )
        else:
            prediction_loss = F.mse_loss(source_prediction.float(), source_expression)

        if head in RETRIEVERS:
            assert torch.equal(model.reference_expression, bank)
            # The source-only training loss updates both encoders; the fixed-bank
            # prediction loss additionally exercises differentiable retrieval.
            loss = loss + prediction_loss
        elif head is adapters.GHISTStyleCellHead:
            loss = model.multitask_loss(source, edges, source_expression, edge_weight=edge_weight)
        else:
            loss = prediction_loss

    assert torch.isfinite(loss)
    loss.backward()
    assert source.grad is not None and torch.isfinite(source.grad).all()
    for parameter in model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize("head", RETRIEVERS)
def test_bleep_matches_softmax_top32_and_reloads_source_bank(head):
    torch.manual_seed(82)
    model = head(6, 3, hidden=8)
    source_profiles = torch.rand(45, 3)
    target_optical = torch.randn(3, 6)
    model.set_reference(source_profiles)
    score = F.normalize(model.optical(target_optical), dim=-1) @ model.reference_keys.T
    score, ids = score.topk(32, dim=1)
    expected = ((score / model.temperature).softmax(1)[..., None] * source_profiles[ids]).sum(1)
    source_profiles.zero_()
    torch.testing.assert_close(model(target_optical), expected)
    clone = head(6, 3, hidden=8)
    clone.load_state_dict(_reload(model.state_dict()))
    assert torch.equal(clone(target_optical), model(target_optical))


def test_histogene_chunks_large_slide_and_restores_spot_order():
    torch.manual_seed(82)
    model = adapters.HisToGeneStyleSpotHead(6, 3, hidden=8).eval()
    local, xy = torch.randn(1025, 6), torch.rand(1025, 2) * 500
    permutation = torch.randperm(len(local))
    windows = []
    hook = model.encoder.register_forward_pre_hook(lambda module, args: windows.append(len(args[0])))
    with torch.no_grad():
        output = model(local, xy)
        shuffled = model(local[permutation], xy[permutation])
    hook.remove()
    assert windows == [1024, 1, 1024, 1]
    assert torch.equal(shuffled, output[permutation])


def test_deepspot_subcell_pool_is_permutation_equivariant():
    torch.manual_seed(82)
    local = torch.randn(2, 3, 16, 8)
    model = adapters.DeepSpotStyleHighResHead(8, 5, hidden=12)
    order = torch.randperm(local.size(-2))
    torch.testing.assert_close(model(local[:, :, order]), model(local)[:, :, order])


@pytest.mark.parametrize("head", [adapters.TRIPLEXStyleHighResHead, adapters.DeepSpotStyleHighResHead])
def test_highres_precomputed_optical_ring_ignores_padding(head):
    torch.manual_seed(82)
    model = head(6, 3, hidden=8)
    local = torch.randn(2, 16, 6)
    ring = torch.randn(2, 16, 4, 6)
    padding = torch.arange(4).expand(2, 16, -1) == 0
    context = local.mean(1, keepdim=True).expand_as(local)
    scales = torch.stack((local, context), dim=-2)
    changed = ring.masked_fill(padding[..., None], 100.)
    if head is adapters.TRIPLEXStyleHighResHead:
        original = model(local, ring, context, padding=padding)
        altered = model(local, changed, context, padding=padding)
    else:
        original = model(local, scales, ring, padding=padding)
        altered = model(local, scales, changed, padding=padding)
    assert torch.equal(original, altered)
