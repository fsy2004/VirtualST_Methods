"""Tiny constructed field contracts; no scientific data or efficacy inference."""

from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import torch

from virtualst.fused_native_v001.contracts import AtomicCase
from virtualst.fused_native_v001.model import FusionModel
from virtualst.fused_native_v001.reference import ReferenceBank


DT = torch.float64
GENES = ("g0", "g1")


def case(case_id="a", patient="p0", *, targets=None, feature_dtype=DT, requires_grad=False):
    h = torch.tensor([[1.0, 0.2], [-0.4, 1.1], [0.7, -0.8]], dtype=feature_dtype, requires_grad=requires_grad)
    y = torch.tensor([[2.0, 0.0], [5.0, 7.0]], dtype=DT) if targets is None else targets
    return AtomicCase(
        case_id, patient, h, torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 1, 2]),
        torch.tensor([0.25, 0.75, 0.5, 1.5], dtype=DT), 2,
        y, ~torch.isnan(y), feature_identity="constructed-2d",
    )


def model(**kwargs):
    return FusionModel(2, GENES, hidden=4, shared_rank=2, latent_dim=2, **kwargs)


def bank():
    return ReferenceBank.from_cases([
        case("a", "p0"),
        case("b", "p1", targets=torch.tensor([[0.0, float("nan")], [8.0, 3.0]], dtype=DT)),
    ], GENES)


def assert_same_fields(a, b):
    assert torch.equal(a.m, b.m)
    assert torch.equal(a.L, b.L)
    assert torch.equal(a.reference_contribution, b.reference_contribution)
    assert torch.equal(a.reference_loading_contribution, b.reference_loading_contribution)


def test_json_constructor_seed_rng_and_zero_loading_comparator():
    torch.manual_seed(47)
    state_before = torch.random.get_rng_state().clone()
    m = model()
    assert torch.equal(state_before, torch.random.get_rng_state())
    reconstructed = FusionModel(**json.loads(json.dumps(m.config())))
    for name, value in m.state_dict().items():
        assert torch.equal(value, reconstructed.state_dict()[name]), name
    assert all(bool(torch.count_nonzero(p)) for p in m.loading_parameters())
    assert bool(torch.count_nonzero(m.loading_head.bias))
    assert bool(torch.count_nonzero(m.reference_loading_bias))
    zero = model(loading_init=0)
    for enabled in (False, True):
        fields = zero.fields(case().without_truth(), bank(), reference_enabled=enabled)
        assert torch.equal(fields.L, torch.zeros_like(fields.L))
    assert all(torch.equal(p, torch.zeros_like(p)) for p in zero.loading_parameters())


def test_positive_bounded_h_only_fields_exact_aggregation_and_mixed_dtype_gradient():
    query = case(feature_dtype=torch.float32, requires_grad=True).without_truth()

    class OnlyH:
        features = query.features
        patient_id = query.patient_id
        aggregate = query.aggregate

        def __getattr__(self, name):
            if name in {"targets", "observed", "posterior", "q"}:
                raise AssertionError(f"inference accessed forbidden {name}")
            raise AttributeError(name)

    m = model()
    fields = m.fields(OnlyH(), bank())
    assert fields.m.shape == (3, 2) and fields.L.shape == (3, 2, 2)
    assert bool((fields.m > 0).all()) and bool((fields.L.abs() <= 1.0).all())
    assert torch.equal(m.predict_mean(OnlyH(), bank()), query.aggregate(fields.m))
    fields.m.square().sum().backward()
    assert query.features.grad is not None
    assert query.features.grad.dtype == torch.float32
    assert bool(torch.isfinite(query.features.grad).all())
    assert bool((query.features.grad.abs() > 0).any())


def test_entire_reference_disable_missing_empty_and_zero_gate_are_exact():
    m, query = model(), case().without_truth()

    class PoisonBank:
        def __getattribute__(self, name):
            raise AssertionError(f"disabled bank was touched: {name}")

    fallback = m.fields(query)
    assert_same_fields(fallback, m.fields(query, PoisonBank(), reference_enabled=False))
    own_only = ReferenceBank.from_cases([case()], GENES)
    assert_same_fields(fallback, m.fields(query, own_only))
    with torch.no_grad():
        m.reference_gate.bias.fill_(-1e6)
        m.reference_mean_weight.fill_(3.0)
        m.reference_loading_weight.fill_(3.0)
    gated_off = m.fields(query, bank())
    assert_same_fields(fallback, gated_off)
    assert m.regularization(gated_off, reference=1.0).item() == 0.0


def test_patient_exclusion_covers_scale_and_values_with_changed_query_rna():
    m, query = model(), case().without_truth()
    original = bank()
    changed = ReferenceBank.from_cases([
        case("a", "p0", targets=torch.tensor([[2000.0, 9100.0], [5000.0, 0.0]], dtype=DT)),
        case("b", "p1", targets=torch.tensor([[0.0, float("nan")], [8.0, 3.0]], dtype=DT)),
    ], GENES)
    a, b = m.fields(query, original), m.fields(query, changed)
    assert_same_fields(a, b)
    assert torch.equal(original.view("p0").gene_scale, changed.view("p0").gene_scale)
    assert original.view("p0").effective_fit_patient_ids == ("p1",)


def test_mask_normalization_and_current_learned_key_projection():
    m = model()
    query = case("new", "new-patient").without_truth()
    view = SimpleNamespace(
        base_keys=torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]], dtype=DT),
        values=torch.tensor([[0.0, 0.0], [0.0, 0.5], [1.0, 0.0]], dtype=DT),
        value_mask=torch.tensor([[True, False], [False, True], [True, False]]),
        gene_scale=torch.tensor([2.0, 4.0], dtype=DT),
    )

    class FixedBank:
        gene_ids = GENES

        def view(self, exclude_patient=None):
            assert exclude_patient == "new-patient"
            return view

    calls = []
    handle = m.key_projection.register_forward_hook(lambda module, args, output: calls.append(args[0].detach().clone()))
    before = m.fields(query, FixedBank())
    # Only one row observes g1, so its dimensionless value is exactly .5;
    # other rows cannot dilute it regardless of their image similarity.
    retrieved, supported, _ = m._retrieved(query.features, view)
    torch.testing.assert_close(retrieved[:, 1], torch.full((3,), np.log1p(4.0 * 1.5), dtype=DT))
    assert bool(supported.all())
    with torch.no_grad():
        m.key_projection.weight.copy_(torch.tensor([[5.0, 0.0], [0.0, 0.1], [0.0, 0.0], [0.0, 0.0]], dtype=DT))
        m.reference_mean_weight.fill_(1.0)
    after = m.fields(query, FixedBank())
    current, _, _ = m._retrieved(query.features, view)
    assert not torch.allclose(retrieved[:, 0], current[:, 0])
    assert not torch.allclose(before.m, after.m)
    assert len(calls) == 8 and torch.equal(calls[-1], view.base_keys)
    handle.remove()


def test_common_mean_initialization_retains_nonzero_loading_and_gated_penalty():
    m, query, ref = model(), case().without_truth(), bank()
    before = [p.detach().clone() for p in m.loading_parameters()]
    metadata = m.initialize_mean(torch.tensor([0.0, 7.0], dtype=DT), epsilon=0.01)
    assert metadata["epsilonOnlyInitialization"] is True
    json.dumps(metadata)
    for old, p in zip(before, m.loading_parameters()):
        assert torch.equal(old, p)
    no_ref, with_ref = m.fields(query), m.fields(query, ref)
    torch.testing.assert_close(no_ref.m, torch.tensor([[0.01, 7.01]], dtype=DT).expand(3, 2), rtol=1e-15, atol=1e-15)
    assert torch.equal(no_ref.m, with_ref.m)
    assert bool(torch.count_nonzero(no_ref.L)) and bool(torch.count_nonzero(with_ref.L))
    # Zero mean correction still has an actual gated loading contribution.
    expected = with_ref.reference_contribution.square().mean() + with_ref.reference_loading_contribution.square().mean()
    assert torch.equal(m.regularization(with_ref, reference=1.0), expected)


def test_normalized_lognormal_exact_mean_and_separate_generated_sample_label():
    m, query = model(), case().without_truth()
    fields = m.fields(query)
    predicted = m.predict_mean(query)
    # Deterministic Gauss-Hermite integration of the *continuous* shared-Z
    # intensity, not a Monte Carlo efficacy campaign or a fitted data result.
    nodes, weights = np.polynomial.hermite.hermgauss(10)
    z = torch.tensor(np.stack(np.meshgrid(nodes, nodes, indexing="ij"), -1).reshape(-1, 2) * np.sqrt(2.0), dtype=DT)
    product_weights = torch.tensor(np.outer(weights, weights).reshape(-1) / np.pi, dtype=DT)
    lam = fields.m[None] * torch.exp(torch.einsum("jgq,sq->sjg", fields.L, z) - 0.5 * fields.L.square().sum(-1))
    integrated = query.aggregate(torch.einsum("s,sjg->jg", product_weights, lam))
    torch.testing.assert_close(integrated, predicted, rtol=1e-13, atol=1e-13)
    with torch.no_grad():
        m.loading_head.weight.mul_(5.0)
        m.loading_head.bias.add_(0.5)
    assert torch.equal(m.predict_mean(query), predicted)
    samples = m.sample_counts(query, n_samples=2, generator=torch.Generator().manual_seed(1))
    assert samples["label"] == "model_generated_normalized_lognormal_poisson_counts"
    assert samples["counts"].shape == (2, 2, 2)
    assert bool((samples["counts"] >= 0).all())
    assert torch.equal(samples["counts"], samples["counts"].round())


def test_reference_gene_order_mismatch_and_invalid_mean_rejected():
    m, query = model(), case().without_truth()
    wrong_bank = SimpleNamespace(gene_ids=("g1", "g0"))
    try:
        m.fields(query, wrong_bank)
    except ValueError as error:
        assert "gene_ids" in str(error)
    else:
        raise AssertionError("mismatched gene order was accepted")
    for invalid in (torch.tensor([-1.0, 2.0], dtype=DT), torch.tensor([float("nan"), 2.0], dtype=DT)):
        try:
            m.initialize_mean(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid initialization accepted")


def test_expected_feature_identity_is_shared_basis_and_accepts_fresh_h():
    m, query = model(), case().without_truth()
    m.expected_feature_identity = "constructed-2d"
    fresh = replace(query, case_id="fresh-h", patient_id="fresh-patient", features=query.features + 0.31)
    assert bool(torch.isfinite(m.predict_mean(fresh)).all())
    wrong = replace(fresh, feature_identity="different-basis")
    try:
        m.fields(wrong)
    except ValueError as error:
        assert "feature_identity" in str(error)
    else:
        raise AssertionError("incompatible feature basis accepted")


def test_saved_reference_control_false_overrides_explicit_true_without_bank_or_rna_access():
    m, query = model(), case().without_truth()
    assert m.reference_enabled is True
    fallback = m.fields(query, reference_enabled=False)
    m.reference_enabled = False

    class OnlyH:
        features = query.features
        patient_id = query.patient_id
        aggregate = query.aggregate

        def __getattr__(self, name):
            raise AssertionError(f"disabled-reference inference accessed {name}")

    class EvilBank:
        def __getattribute__(self, name):
            raise AssertionError(f"saved-disabled reference bank was touched: {name}")

    fields = m.fields(OnlyH(), EvilBank(), reference_enabled=True)
    assert_same_fields(fallback, fields)
    assert torch.equal(m.predict_mean(OnlyH(), EvilBank(), reference_enabled=True), query.aggregate(fallback.m))


def test_current_allowed_key_quality_changes_gate_same_h_m1_safe_and_config_roundtrip():
    m = model()
    query = replace(case("fresh", "fresh-patient").without_truth(), features=torch.tensor([[1.0, 0.0]] * 3, dtype=DT))

    class OnlyH:
        features = query.features
        patient_id = query.patient_id
        aggregate = query.aggregate

        def __getattr__(self, name):
            raise AssertionError(f"quality-gated inference accessed forbidden query state: {name}")

    class FixedBank:
        gene_ids = GENES

        def __init__(self, keys):
            self.allowed_view = SimpleNamespace(
                base_keys=torch.tensor(keys, dtype=DT).reshape(-1, 2),
                values=torch.tensor([[0.25, -0.25]] * len(keys), dtype=DT).reshape(-1, 2),
                value_mask=torch.ones((len(keys), 2), dtype=torch.bool),
                gene_scale=torch.tensor([2.0, 4.0], dtype=DT),
            )

        def view(self, exclude_patient=None):
            assert exclude_patient == query.patient_id
            return self.allowed_view

    with torch.no_grad():
        m.key_projection.weight.zero_()
        m.key_projection.weight[:2].copy_(torch.eye(2, dtype=DT))
        m.reference_gate.weight.zero_()
        m.reference_gate.weight[0, -2:].copy_(torch.tensor([2.0, -1.0], dtype=DT))
        m.reference_gate.bias.zero_()
        m.reference_mean_weight.fill_(0.5)
        m.reference_loading_weight.fill_(0.3)

    compatible = FixedBank([[1.0, 0.0], [1.0, 0.0]])
    incompatible = FixedBank([[-1.0, 0.0], [-1.0, 0.0]])
    a = m.fields(OnlyH(), compatible)
    b = m.fields(OnlyH(), incompatible)
    input_a, supported_a, quality_a = m._retrieved(query.features, compatible.allowed_view)
    input_b, supported_b, quality_b = m._retrieved(query.features, incompatible.allowed_view)
    assert torch.equal(input_a, input_b) and torch.equal(supported_a, supported_b)
    torch.testing.assert_close(quality_a, torch.tensor([[1.0, 1.0]] * 3, dtype=DT))
    torch.testing.assert_close(quality_b, torch.tensor([[-1.0, 1.0]] * 3, dtype=DT))
    torch.testing.assert_close(a.gate, torch.sigmoid(2.0 * quality_a[:, :1] - quality_a[:, 1:]))
    torch.testing.assert_close(b.gate, torch.sigmoid(2.0 * quality_b[:, :1] - quality_b[:, 1:]))
    assert bool((a.gate > b.gate).all())
    assert not torch.allclose(a.m, b.m) and not torch.allclose(a.L, b.L)

    # Entropy uses the same current scaled-softmax weights as retrieval.
    mixed = FixedBank([[1.0, 0.0], [0.0, 1.0]])
    _, _, mixed_quality = m._retrieved(query.features, mixed.allowed_view)
    scaled_logits = torch.tensor([2.0, 0.0], dtype=DT)
    expected_entropy = -(scaled_logits.softmax(0) * scaled_logits.log_softmax(0)).sum() / np.log(2.0)
    torch.testing.assert_close(mixed_quality[:, 1], expected_entropy.expand(3))
    for single_key in ([[1.0, 0.0]], [[0.0, 0.0]]):
        single = FixedBank(single_key)
        _, supported, quality = m._retrieved(query.features, single.allowed_view)
        fields = m.fields(OnlyH(), single)
        assert quality.shape == (3, 2) and bool(supported.all())
        assert torch.equal(quality[:, 1], torch.zeros(3, dtype=DT))
        assert bool(torch.isfinite(quality).all()) and bool((quality[:, 0].abs() <= 1.0).all())
        assert bool((quality[:, 1] >= 0.0).all()) and bool((quality[:, 1] <= 1.0).all())
        assert bool(torch.isfinite(fields.m).all()) and bool(torch.isfinite(fields.L).all())
        assert bool((fields.gate > 0.0).all()) and bool((fields.gate < 1.0).all())
        assert bool((fields.L.abs() <= m.loading_cap).all())

    config = json.loads(json.dumps(m.config()))
    assert config["reference_quality_features"] == ["max_cosine", "normalized_entropy"]
    restored = FusionModel(**config)
    restored.load_state_dict(m.state_dict())
    assert restored.reference_quality_features == ("max_cosine", "normalized_entropy")
    assert restored.reference_gate.in_features == restored.hidden + 2
    assert m.joint_training_enabled is False and restored.joint_training_enabled is False
    restored_fields = restored.fields(OnlyH(), compatible)
    assert_same_fields(a, restored_fields)
    assert torch.equal(a.gate, restored_fields.gate)
    for invalid in (("normalized_entropy", "max_cosine"), ["max_cosine"], "max_cosine"):
        try:
            model(reference_quality_features=invalid)
        except ValueError as error:
            assert "reference_quality_features" in str(error)
        else:
            raise AssertionError("alternative quality-gate architecture was accepted")

    # Entire reference effects disappear exactly at gate zero, including L.
    fallback = m.fields(OnlyH())
    assert_same_fields(fallback, m.fields(OnlyH(), FixedBank([])))
    assert_same_fields(fallback, m.fields(OnlyH(), compatible, reference_enabled=False))
    with torch.no_grad():
        m.reference_gate.bias.fill_(-1e6)
    assert_same_fields(fallback, m.fields(OnlyH(), compatible))
