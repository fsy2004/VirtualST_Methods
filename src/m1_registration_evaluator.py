"""Prospective independent 1D registration evaluator, SCALE=1.

No candidate imports, fit routines, execution at import, or saved outputs.
``generate_packet`` is a future scientific-card entry point: defining it does
not release generation. Current verification uses only ``fixed_fixture``.
"""
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np

MAIN_REGIMES = (
    "aligned_glm", "shared_shift_piecewise", "local_warp_smooth", "nonlinear_depth"
)
FRESH_REGIME = "fresh_smooth"
TEACHER_LAWS = ("glm", "piecewise", "smooth", "nonlinear", "fresh")
FEATURE_NAMES = ("image_landmark_distance", "image_sine", "image_cosine", "image_global_g", "native_support_x")
LAW_BY_REGIME = dict(zip(MAIN_REGIMES + (FRESH_REGIME,), TEACHER_LAWS))


@dataclass(frozen=True)
class EvaluatorConfig:
    n_fit: int = 12
    n_tune: int = 6
    n_test: int = 24
    n_sites: int = 32
    image_envelope: tuple[float, float] = (-1.5, 1.5)

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in (self.n_fit, self.n_test)):
            raise ValueError("Fit and test roles need positive integer sizes")
        if type(self.n_tune) is not int or self.n_tune < 0:
            raise ValueError("Tune size must be a nonnegative integer")
        if type(self.n_sites) is not int or self.n_sites < 16 or self.n_sites % 2:
            raise ValueError("Native support needs an even number of at least 16 sites")
        if self.image_envelope != (-1.5, 1.5):
            raise ValueError("The prospective image envelope is fixed")


def seed_bank() -> dict[str, int]:
    """Literal prospective seeds; these have not generated scientific outcomes."""
    return {
        "aligned_glm": 610101,
        "shared_shift_piecewise": 610103,
        "local_warp_smooth": 610107,
        "nonlinear_depth": 610109,
        "fresh_smooth": 610121,
    }


def geometry(config: EvaluatorConfig) -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(-1.0, 1.0, config.n_sites)
    shifts = np.arange(-2, 3, dtype=float) * (2.0 / (config.n_sites - 1))
    return x, shifts


def query_operators(x: np.ndarray) -> np.ndarray:
    """Right-minus-left mean and least-squares slope, with an intercept."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size < 2 or not np.all(np.isfinite(x)):
        raise ValueError("A finite one-dimensional support is required")
    left, right = x < 0, x > 0
    if not np.any(left) or not np.any(right):
        raise ValueError("Both spatial halves must be present")
    contrast = right.astype(float) / right.sum() - left.astype(float) / left.sum()
    centered = x - x.mean()
    if np.dot(centered, centered) == 0:
        raise ValueError("Gradient support cannot be constant")
    return np.stack([contrast, centered / np.dot(centered, centered)])


def _sigmoid(x: Any) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def image_features(u: np.ndarray, x: np.ndarray, landmark: float, phase: float) -> np.ndarray:
    """Fixed normalized H&E channels and lawful native-support coordinates."""
    u, x = np.broadcast_arrays(np.asarray(u, float), np.asarray(x, float))
    global_g = float(np.tanh(0.8 * np.cos(phase) + 0.5 * landmark))
    return np.stack([
        u - landmark, np.sin(2 * np.pi * u + phase),
        np.cos(2 * np.pi * u + phase), np.full_like(u, global_g), x
    ], axis=-1)


def image_prior(regime: str, global_g: float) -> np.ndarray:
    if regime not in LAW_BY_REGIME:
        raise ValueError("Unknown prospective regime")
    if regime == "aligned_glm":
        return np.array([0.0, 0.0, 1.0, 0.0, 0.0])
    logits = -((np.arange(-2, 3, dtype=float) - 0.8 * global_g) ** 2) / 0.9
    weights = np.exp(logits - logits.max())
    return weights / weights.sum()


def field_fraction(law: str, u: np.ndarray, landmark: float, phase: float, global_g: float) -> np.ndarray:
    """Independent ordinary teacher formulas; never a fitted candidate output."""
    u = np.asarray(u, dtype=float)
    d = u - landmark
    texture = np.sin(2 * np.pi * u + phase)
    if law == "glm":
        return _sigmoid(-2.8 + 1.2 * d + 0.65 * texture + 0.35 * global_g)
    if law == "piecewise":
        return 0.03 + 0.22 * (d >= 0) + 0.07 * ((d >= 0.28) & (d <= 0.55)) + 0.015 * (1 + global_g)
    if law == "smooth":
        return 0.02 + 0.30 * _sigmoid(-0.8 + 1.3 * np.sin(3 * np.pi * d) + 0.5 * texture + 0.4 * global_g)
    if law == "nonlinear":
        return _sigmoid(-3 + 1.6 * np.sin(3 * np.pi * d) + texture ** 2 + 0.55 * global_g * texture - 0.45 * d ** 2)
    if law == "fresh":
        return _sigmoid(-2.7 + 0.8 * d + 0.6 * np.cos(np.pi * d) + 0.35 * global_g + 0.2 * texture)
    raise ValueError("Unknown independent teacher law")


def _local_offsets(x: np.ndarray, spacing: float, a: float, b: float, jitter: Any) -> np.ndarray:
    return 0.09 * a * np.sin(np.pi * x) + 0.045 * b * np.cos(2 * np.pi * x) + 0.5 * spacing * jitter


def prior_mean_field(regime: str, x: np.ndarray, shifts: np.ndarray, prior: np.ndarray,
                     landmark: float, phase: float, global_g: float) -> np.ndarray:
    """Exact finite-nuisance E[pi|image/support], for evaluation only.

    In the local-warp hostile law the actual nuisance distribution differs
    from the declared shared-shift prior. Its oracle integrates the actual
    known finite law, rather than pretending that shared rho is correct.
    """
    if regime not in LAW_BY_REGIME:
        raise ValueError("Unknown prospective regime")
    x, shifts, prior = np.asarray(x, float), np.asarray(shifts, float), np.asarray(prior, float)
    law = LAW_BY_REGIME[regime]
    if regime == "local_warp_smooth":
        spacing = float(shifts[3] - shifts[2])
        values = [field_fraction(law, x + _local_offsets(x, spacing, a, b, j), landmark, phase, global_g)
                  for a, b, j in product((-1.0, 1.0), repeat=3)]
        return np.mean(values, axis=0)
    fields = np.stack([field_fraction(law, x + s, landmark, phase, global_g) for s in shifts])
    return prior @ fields


def depth_totals(regime: str, features: np.ndarray) -> np.ndarray:
    """Eligible denominator; nonlinear hostile depth depends on H&E only."""
    features = np.asarray(features, float)
    if features.ndim != 3 or features.shape[0] != 5 or features.shape[2] != 5:
        raise ValueError("Expected one patient's [5,N,5] feature bank")
    if regime == "nonlinear_depth":
        center = features[2]
        return 12 + np.rint(100 * _sigmoid(2 * center[:, 1] + 1.2 * center[:, 3] - 0.7 * center[:, 0])).astype(np.int64)
    if regime not in LAW_BY_REGIME:
        raise ValueError("Unknown prospective regime")
    return np.full(features.shape[1], 64, dtype=np.int64)


def generate_packet(regime: str, seed: int | None = None, config: EvaluatorConfig | None = None,
                    *, fresh_main_signal: bool = False) -> dict[str, Any]:
    """Future scientific-card constructor, not invoked by correctness tests.

    The root scientific card must release its invocation. The fresh family
    additionally requires the root's prespecified positive-main condition.
    """
    if regime not in LAW_BY_REGIME:
        raise ValueError("Unknown prospective regime")
    if regime == FRESH_REGIME and not fresh_main_signal:
        raise ValueError("Fresh law is conditional on the frozen positive-main rule")
    config = config or (EvaluatorConfig(n_tune=0) if regime == FRESH_REGIME else EvaluatorConfig())
    if regime == FRESH_REGIME and config.n_tune != 0:
        raise ValueError("Fresh-law check has zero tune patients and frozen selected configurations")
    if regime != FRESH_REGIME and config.n_tune == 0:
        raise ValueError("Main-regime development requires its separate tune role")
    seed = seed_bank()[regime] if seed is None else seed
    if type(seed) is not int or seed < 0:
        raise ValueError("Seed must be a nonnegative integer")
    x, shifts = geometry(config)
    role_sizes = (("fit", config.n_fit), ("tune", config.n_tune), ("test", config.n_test))
    rows = []
    regime_index = (MAIN_REGIMES + (FRESH_REGIME,)).index(regime)
    for role_index, (role, size) in enumerate(role_sizes):
        rng = np.random.default_rng(np.random.SeedSequence([seed, regime_index, role_index]))
        for patient_index in range(size):
            landmark, phase = rng.uniform(-0.25, 0.25), rng.uniform(-np.pi, np.pi)
            features = image_features(x[None, :] + shifts[:, None], x[None, :], landmark, phase)
            global_g = float(features[2, 0, 3])
            prior = image_prior(regime, global_g)
            if regime == "local_warp_smooth":
                a, b = rng.choice((-1.0, 1.0), size=2)
                jitter = rng.choice((-1.0, 1.0), size=config.n_sites)
                delta = _local_offsets(x, shifts[3], a, b, jitter)
            else:
                delta = np.full(config.n_sites, shifts[rng.choice(5, p=prior)])
            truth_mean = field_fraction(LAW_BY_REGIME[regime], x + delta, landmark, phase, global_g)
            totals = depth_totals(regime, features)
            counts = rng.binomial(totals, truth_mean)
            oracle = prior_mean_field(regime, x, shifts, prior, landmark, phase, global_g)
            rows.append((features, prior, counts, totals, truth_mean, oracle, delta, role,
                         f"{regime}:{role}:{patient_index:03d}"))
    packet = {name: np.stack([row[j] for row in rows]) for j, name in enumerate(
        ("features", "prior", "counts", "totals", "truth_mean", "oracle_priorfield", "latent_delta"))}
    p = len(rows)
    packet.update({
        "roles": np.array([row[7] for row in rows]),
        "patient_ids": np.array([row[8] for row in rows]),
        "support_x": np.broadcast_to(x, (p, x.size)).copy(),
        "shifts": shifts.copy(), "image_envelope": np.array(config.image_envelope), "scale": 1.0,
        "operators": np.broadcast_to(query_operators(x), (p, 2, x.size)).copy(),
        "metadata": {"status": "artificial_development", "regime": regime, "seed": seed,
                     "feature_names": FEATURE_NAMES, "truth_mean": "realized_latent_binomial_pi",
                     "oracle_priorfield": "known_conditional_mean_given_legal_image_packet",
                     "count_model": "conditionally_independent_binomial_given_native_pi_and_N",
                     "role_counts": dict(role_sizes), "fresh_is_confirmation": False},
    })
    validate_packet(packet)
    return packet


def validate_packet(packet: dict[str, Any]) -> None:
    required = {"features", "prior", "counts", "totals", "operators", "truth_mean", "roles",
                "patient_ids", "support_x", "shifts", "image_envelope", "scale"}
    if not required.issubset(packet):
        raise ValueError("Missing packet fields: " + ",".join(sorted(required - packet.keys())))
    f = np.asarray(packet["features"])
    if f.ndim != 4 or f.shape[1] != 5 or f.shape[3] != 5:
        raise ValueError("features must have shape [P,5,N,5]")
    p, _, n, _ = f.shape
    if p < 1 or n < 16 or n % 2:
        raise ValueError("Packet needs patients and fixed even native support of at least 16 sites")
    expected = {"prior": (p, 5), "counts": (p, n), "totals": (p, n), "operators": (p, 2, n),
                "truth_mean": (p, n), "support_x": (p, n), "roles": (p,), "patient_ids": (p,),
                "shifts": (5,), "image_envelope": (2,)}
    expected.update({key: (p, n) for key in ("oracle_priorfield", "latent_delta") if key in packet})
    for key, shape in expected.items():
        if np.shape(packet[key]) != shape:
            raise ValueError(f"{key} must have shape {shape}")
    for key in ("features", "prior", "counts", "totals", "operators", "truth_mean", "support_x", "shifts", "image_envelope"):
        if not np.all(np.isfinite(packet[key])):
            raise ValueError(f"Nonfinite {key}")
    c, total, rho = (np.asarray(packet[key]) for key in ("counts", "totals", "prior"))
    if np.any(total <= 0) or np.any(c < 0) or np.any(c > total) or np.any(c != np.floor(c)) or np.any(total != np.floor(total)):
        raise ValueError("Counts require integer 0<=C<=N and positive integer N")
    if np.any(rho < 0) or not np.allclose(rho.sum(axis=1), 1, rtol=0, atol=1e-12):
        raise ValueError("Prior rows must be probabilities")
    for key in ("truth_mean", "oracle_priorfield"):
        if key in packet and (not np.all(np.isfinite(packet[key])) or np.any(np.asarray(packet[key]) < 0) or np.any(np.asarray(packet[key]) > 1)):
            raise ValueError(f"{key} must be a probability field")
    if not np.all(np.isin(packet["roles"], ("fit", "tune", "test"))):
        raise ValueError("Unknown patient role")
    if len(set(np.asarray(packet["patient_ids"]).tolist())) != p:
        raise ValueError("Patient IDs must be unique across roles")
    if packet["scale"] != 1.0:
        raise ValueError("The measured fraction scale is fixed at one")
    support, shifts, envelope = (np.asarray(packet[key]) for key in ("support_x", "shifts", "image_envelope"))
    if not np.allclose(support, np.linspace(-1.0, 1.0, n)[None, :], rtol=0, atol=1e-12):
        raise ValueError("Native support positions are fixed on [-1,1]")
    if not np.array_equal(envelope, (-1.5, 1.5)) or not np.allclose(shifts, np.arange(-2, 3) * (2.0 / (n - 1))):
        raise ValueError("Fixed image envelope and five-shift bank are required")
    stencil = support[:, None, :] + shifts[None, :, None]
    if np.any(stencil < envelope[0]) or np.any(stencil > envelope[1]):
        raise ValueError("Every declared stencil must lie inside the image envelope")
    if not np.allclose(np.asarray(packet["operators"]).sum(axis=2), 0, rtol=0, atol=1e-12):
        raise ValueError("Both fixed reports must annihilate a constant field")
    if not np.allclose(packet["operators"], query_operators(support[0])[None, :, :], rtol=0, atol=1e-12):
        raise ValueError("The two report operators are prospectively fixed")
    if "latent_delta" in packet:
        native_image = support + np.asarray(packet["latent_delta"])
        if not np.all(np.isfinite(native_image)) or np.any(native_image < envelope[0]) or np.any(native_image > envelope[1]):
            raise ValueError("Realized native pairing must stay within the image envelope")


def deployment_view(packet: dict[str, Any], role: str | None = None) -> dict[str, Any]:
    """Whitelist legal query-independent inference inputs; return copies."""
    if role is not None and role not in ("fit", "tune", "test"):
        raise ValueError("Unknown patient role")
    mask = np.ones(len(packet["roles"]), dtype=bool) if role is None else np.asarray(packet["roles"]) == role
    view = {key: np.asarray(packet[key])[mask].copy() for key in ("features", "prior", "patient_ids", "support_x")}
    view.update({key: np.asarray(packet[key]).copy() for key in ("shifts", "image_envelope")})
    view["scale"] = packet["scale"]
    return view


def supervision_view(packet: dict[str, Any], role: str) -> dict[str, Any]:
    """Fit or tune supervision only; oracle/latent fields remain unavailable."""
    if role not in ("fit", "tune"):
        raise ValueError("Test outcomes belong only to the evaluator")
    view = deployment_view(packet, role)
    mask = np.asarray(packet["roles"]) == role
    view.update({key: np.asarray(packet[key])[mask].copy() for key in ("counts", "totals", "operators")})
    return view


def score_predictions(packet: dict[str, Any], native_fields: dict[str, np.ndarray | None],
                      *, candidate: str, direct_reports: dict[str, np.ndarray | None] | None = None,
                      role: str = "test") -> dict[str, Any]:
    """Future card scoring API; no fit and no invocation by current tests.

    Each arm supplies [P_role,N] fields or [P_role,2] direct reports. None
    preserves an unavailable arm as NaN, rather than silently dropping it.
    Signed differences are candidate minus EACH comparator; negative wins.
    Per-query squared errors/pairs are primary; query-averaged MSE/pairs are
    retained as a secondary summary rather than substituting for either query.
    The root retains failed-fit reasons and resource records alongside this
    numerical payload. No threshold, selection, or significance rule is here.
    """
    validate_packet(packet)
    if role not in ("fit", "tune", "test"):
        raise ValueError("Unknown evaluation role")
    mask = np.asarray(packet["roles"]) == role
    ids = np.asarray(packet["patient_ids"])[mask].copy()
    p, n = int(mask.sum()), np.shape(packet["counts"])[1]
    operators = np.asarray(packet["operators"])[mask]
    observed = np.asarray(packet["counts"])[mask] / np.asarray(packet["totals"])[mask]
    latent = np.asarray(packet["truth_mean"])[mask]
    targets = {"observed": np.einsum("pqn,pn->pq", operators, observed),
               "latent": np.einsum("pqn,pn->pq", operators, latent)}
    predictions, retained_fields = {}, {}
    for name, value in native_fields.items():
        if value is None:
            retained_fields[name] = np.full((p, n), np.nan)
            predictions[name] = np.full((p, 2), np.nan)
        else:
            value = np.asarray(value, float)
            if value.shape != (p, n) or not np.all(np.isfinite(value)):
                raise ValueError(f"{name} needs finite [P_role,N] predictions")
            retained_fields[name] = value.copy()
            predictions[name] = np.einsum("pqn,pn->pq", operators, value)
    for name, value in (direct_reports or {}).items():
        if name in predictions:
            raise ValueError("Arm names must be unique")
        if value is None:
            predictions[name] = np.full((p, 2), np.nan)
        else:
            value = np.asarray(value, float)
            if value.shape != (p, 2) or not np.all(np.isfinite(value)):
                raise ValueError(f"{name} needs finite [P_role,2] direct reports")
            predictions[name] = value.copy()
    if candidate not in native_fields:
        raise ValueError("The candidate must provide one common native field")
    squared_errors = {endpoint: {name: (prediction - target) ** 2
                                for name, prediction in predictions.items()}
                      for endpoint, target in targets.items()}
    losses = {endpoint: {name: np.mean(value, axis=1) for name, value in errors.items()}
              for endpoint, errors in squared_errors.items()}
    pairs = {endpoint: {name: arm_losses[candidate] - value
                       for name, value in arm_losses.items() if name != candidate}
             for endpoint, arm_losses in losses.items()}
    query_pairs = {endpoint: {name: errors[candidate] - value
                             for name, value in errors.items() if name != candidate}
                   for endpoint, errors in squared_errors.items()}
    return {"patient_ids": ids, "targets": targets, "predicted_reports": predictions,
            "native_fields": retained_fields, "patient_squared_errors": squared_errors,
            "signed_query_pairs": query_pairs, "patient_mse": losses, "signed_pairs": pairs,
            "primary": "observed_per_query", "secondary": "latent_and_query_average",
            "sign": "candidate_minus_control"}


def fixed_fixture() -> dict[str, Any]:
    """Literal 3-patient constructor fixture, without RNG, teacher draw or fit."""
    config = EvaluatorConfig(1, 1, 1, 16)
    x, shifts = geometry(config)
    features = image_features(x[None, :] + shifts[:, None], x[None, :], 0.0, 0.0)
    counts = np.tile(np.array([0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8]), (3, 1))
    packet = {
        "features": np.tile(features[None], (3, 1, 1, 1)),
        "prior": np.tile(np.array([0.1, 0.2, 0.4, 0.2, 0.1]), (3, 1)),
        "counts": counts, "totals": np.full((3, 16), 16, dtype=np.int64),
        "truth_mean": np.full((3, 16), 0.25), "oracle_priorfield": np.full((3, 16), 0.25),
        "latent_delta": np.zeros((3, 16)), "operators": np.tile(query_operators(x)[None], (3, 1, 1)),
        "roles": np.array(["fit", "tune", "test"]), "patient_ids": np.array(["fixture-fit", "fixture-tune", "fixture-test"]),
        "support_x": np.tile(x, (3, 1)), "shifts": shifts, "image_envelope": np.array(config.image_envelope),
        "scale": 1.0, "metadata": {"status": "literal_correctness_fixture", "not_a_scientific_draw": True},
    }
    validate_packet(packet)
    return packet
