"""Independent native regression and free-code extra-read explanations.

The exact frozen JCO model is an uncompiled image/head module. This module owns
the different operation, auxiliary prediction state, training and public schema.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from virtualst.native_joint_operator_v001.model import (
    NativeJointOperatorModel, canonical_flags_check,
    prediction_state_spec as base_prediction_state_spec,
)
from virtualst.native_joint_operator_v001.moments import compile_contrast_moments, reference_vjp
from virtualst.native_joint_operator_v001.operator import solve_joint, joint_adjoint
from virtualst.native_joint_operator_v001.training import _population, _add_costs, _costed_call
from virtualst.native_joint_operator_v001.basis import BasisState, basis_values
from virtualst.native_relation_v002.preprocessing import fit_preprocessing, align_case
from virtualst.native_relation_v002.training import _schedule, _assert_fitting_boundary
from virtualst.native_query_v001.training import _optimizer_transaction, _regularizer, _synchronize
from virtualst.native_envelope_v001.contracts import MIXTURE_RECIPE, coefficient_array, mix_native
from .contracts import (
    DICTIONARY_SCHEMA, PREDICTOR_SCHEMA, ControlFitConfig, checked_kind,
    NativeHOnlyBatch, NativeTrainingCase, NativeImageEncoder, JointOperatorConfig,
    canonical, checked_ids, checked_sha, identity, owned_array, array_identity,
    clean_metadata, deadline_check, source_pins,
)

_DICT_PROVENANCE = {"fitting_population", "training_patient_ids", "training_case_ids",
                    "preprocessing_identity", "compiler", "moments_identity", "solve_identity"}
_PRED_PROVENANCE = {"mode", "B_patient_ids", "C_patient_ids", "F_patient_ids", "B_case_ids",
                    "C_case_ids", "F_case_ids", "panel_gene_ids", "panel_B_patient_ids", "calibration_receipt_id"}


def _plain_ids(value, name, *, empty=False):
    if type(value) is not list: raise ValueError("Ordered plain " + name + " list required")
    return checked_ids(value, name) if value else (() if empty else checked_ids(value, name))


def _checked_pins(pins):
    if type(pins) is not dict or not pins: raise ValueError("Actual nonempty source closure required")
    for path, row in pins.items():
        if (type(path) is not str or not path.startswith("src/virtualst/") or ".." in path.split("/")
                or type(row) is not dict or set(row) != {"bytes", "sha256"}
                or type(row["bytes"]) is not int or not 0 <= row["bytes"] <= 16 * 1024**2):
            raise ValueError("Bounded plain source records required")
        checked_sha(row["sha256"])


def _dictionary_architecture(value):
    value = clean_metadata(value)
    keys = {"schema", "kind", "base_architecture", "base_prediction_identity", "gene_ids", "operator_ids",
            "training_patient_ids", "provenance", "auxiliary", "source_pins"}
    if set(value) != keys or value["schema"] != DICTIONARY_SCHEMA:
        raise ValueError("Exact own control-dictionary architecture required")
    kind = checked_kind(value["kind"])
    base = value["base_architecture"]
    base_prediction_state_spec(base)
    config = JointOperatorConfig(**base["config"]); checked_kind(kind, config)
    genes = _plain_ids(value["gene_ids"], "control genes")
    patients = _plain_ids(value["training_patient_ids"], "actual fitting patients")
    if (value["operator_ids"] != [kind] or list(genes) != base["gene_ids"]
            or list(patients) != base["preprocessing_metadata"].get("training_patient_ids")):
        raise ValueError("Own control axis, original fitting ancestry and exact gene order required")
    checked_sha(value["base_prediction_identity"])
    prov = value["provenance"]
    if type(prov) is not dict or set(prov) != _DICT_PROVENANCE:
        raise ValueError("Exact control fitting provenance required")
    cases = _plain_ids(prov["training_case_ids"], "actual fitting cases")
    expected_cases = [row["case_id"] for row in sorted(base["preprocessing_metadata"]["training_cases"],
        key=lambda row: (row["patient_id"], row["case_id"]))]
    if (prov["training_patient_ids"] != list(patients) or list(cases) != expected_cases
            or prov["preprocessing_identity"] != base["preprocessing_identity"]
            or prov["fitting_population"] != ("B" if kind == "joint_regression" else "F")
            or prov["compiler"] != ("canonical_native_response_v001" if kind == "joint_regression" else "final_free_gene_code_v001")):
        raise ValueError("Control provenance differs from actual B/F fitting state")
    for key in ("moments_identity", "solve_identity"):
        if kind == "joint_regression": checked_sha(prov[key])
        elif prov[key] is not None: raise ValueError("Fixed extra read has no moments or solve")
    if kind == "joint_regression" and len(patients) < 2:
        raise ValueError("Regression needs at least two fitting B patients")
    aux = value["auxiliary"]
    name = "beta" if kind == "joint_regression" else "fixed_codes"
    shape = [len(genes), config.dimension if kind == "joint_regression" else config.code_width]
    if (type(aux) is not dict or set(aux) != {"name", "shape", "dtype", "sha256"}
            or aux["name"] != name or aux["shape"] != shape or aux["dtype"] != "float64"):
        raise ValueError("Exact kind-specific native beta/free-code array required")
    checked_sha(aux["sha256"]); _checked_pins(value["source_pins"])
    return value


def dictionary_state_spec(dictionary_architecture):
    value = _dictionary_architecture(dictionary_architecture)
    aux = value["auxiliary"]
    return {aux["name"]: dict(shape=aux["shape"], dtype=aux["dtype"])}


def dictionary_identity_from_state(dictionary_architecture, auxiliary):
    value = _dictionary_architecture(dictionary_architecture)
    aux = owned_array(auxiliary, shape=value["auxiliary"]["shape"])
    expected = {key: value["auxiliary"][key] for key in ("shape", "dtype", "sha256")}
    if array_identity(aux) != expected: raise ValueError("Control auxiliary array differs from its architecture")
    return identity(dict(architecture=value, auxiliary=array_identity(aux)))


def _base_check(base, *, canonical_flags=True):
    if type(base) is not NativeJointOperatorModel:
        raise TypeError("Exact frozen NativeJointOperatorModel image/head implementation required")
    checked_kind("joint_regression", base.config)
    if base._compiled_state is not None:
        raise ValueError("Control base must remain UNCOMPILED; no JCO state is installed")
    if canonical_flags: canonical_flags_check(base)
    return base


def _auxiliary_array(value, shape):
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu" or value.dtype != torch.float64 or value.requires_grad:
            raise ValueError("Frozen detached CPU64 auxiliary tensor required")
        value = value.numpy()
    if np.asarray(value).dtype != np.dtype(np.float64): raise ValueError("Explicit float64 control auxiliary required")
    return owned_array(value, shape=shape)


class ControlDictionary:
    def __init__(self, base_model, *, kind, beta=None, fixed_codes=None, provenance):
        base = _base_check(base_model); kind = checked_kind(kind, base.config)
        if (kind == "joint_regression" and (beta is None or fixed_codes is not None)
                or kind == "fixed_extra_read" and (fixed_codes is None or beta is not None)):
            raise ValueError("Exactly one kind-specific auxiliary payload required")
        dimension = base.config.dimension if kind == "joint_regression" else base.config.code_width
        self._payload = _auxiliary_array(beta if kind == "joint_regression" else fixed_codes,
            (len(base.gene_ids), dimension))
        self._base, self._kind = base, kind
        architecture = _dictionary_architecture(dict(schema=DICTIONARY_SCHEMA, kind=kind,
            base_architecture=base.architecture(), base_prediction_identity=base.prediction_identity(),
            gene_ids=list(base.gene_ids), operator_ids=[kind],
            training_patient_ids=base.preprocessing.metadata["training_patient_ids"],
            provenance=clean_metadata(provenance),
            auxiliary=dict(name="beta" if kind == "joint_regression" else "fixed_codes", **array_identity(self._payload)),
            source_pins=source_pins()))
        self._architecture_json = canonical(architecture).decode("utf-8")
        self._identity = dictionary_identity_from_state(architecture, self._payload)
        self._versions = base._versions(); self._costs = {}

    @property
    def base_model(self): return self._base
    @property
    def kind(self): return self._kind
    @property
    def gene_ids(self): return tuple(json.loads(self._architecture_json)["gene_ids"])
    @property
    def operator_ids(self): return (self._kind,)
    @property
    def training_patient_ids(self): return tuple(json.loads(self._architecture_json)["training_patient_ids"])
    @property
    def provenance(self): return json.loads(self._architecture_json)["provenance"]
    @property
    def beta(self): return self._payload.copy() if self.kind == "joint_regression" else None
    @property
    def fixed_codes(self): return self._payload.copy() if self.kind == "fixed_extra_read" else None
    @property
    def payload(self): return self._payload.copy()
    @property
    def costs(self): return json.loads(json.dumps(self._costs))
    @property
    def identity(self):
        self._check(); return self._identity

    def _check(self):
        base = _base_check(self._base); architecture = json.loads(self._architecture_json)
        if (self._versions != base._versions() or self.kind != architecture["kind"]
                or base.prediction_identity() != architecture["base_prediction_identity"]
                or source_pins() != architecture["source_pins"]
                or dictionary_identity_from_state(architecture, self._payload) != self._identity):
            raise ValueError("Stale/mutated control base, flags, auxiliary or source")
        return architecture

    def architecture(self): return self._check()

    def copy(self):
        self._check()
        copied = type(self)(self._base, kind=self.kind, beta=self.beta, fixed_codes=self.fixed_codes,
            provenance=self.provenance)
        copied._costs = self.costs
        return copied

    def predict_parts(self, H_batch, *, prefix_cache=None, deadline=math.inf):
        direct, branches, z, costs = decompose_control_batch(self, H_batch,
            self._payload[None, :, :], prefix_cache=prefix_cache, deadline=deadline)
        return direct, branches[0], z, costs


def initialize_fixed_codes(base):
    """One independent live parameter; never attached to the exact base module."""
    _base_check(base, canonical_flags=False)
    stream = dict(namespace="virtualst.native_joint_controls.free_gene_code.v001",
        seed=base.config.seed, stream="fixed_codes")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int.from_bytes(sha256(canonical(stream)).digest()[:8], "little") % (2**63))
    value = torch.empty((len(base.gene_ids), base.config.code_width), dtype=torch.float64)
    nn.init.uniform_(value, -1 / math.sqrt(base.config.code_width),
        1 / math.sqrt(base.config.code_width), generator=generator)
    if not bool(torch.isfinite(value).all()) or not bool(value.square().sum() > 0):
        raise RuntimeError("Finite nonzero private fan-in free code initialization required")
    # The value is an independent optimizer leaf. It is deliberately not an
    # attribute of base, so its parameters and prediction identity stay exact.
    return nn.Parameter(value.to(base.encoder.compute_device))


def regression_mean(encoded, direct, beta):
    """Native-count response increment; ReLU's derivative at zero is zero."""
    if (not isinstance(beta, torch.Tensor) or beta.dtype != torch.float64
            or tuple(beta.shape) != (direct.shape[1], encoded.z.shape[1]) or beta.device != direct.device
            or not bool(torch.isfinite(beta).all())):
        raise ValueError("Finite current-device native beta[G,D] required")
    mean = F.relu(direct + encoded.z @ beta.transpose(0, 1))
    if not bool(torch.isfinite(mean).all()): raise FloatingPointError("Nonfinite native regression mean")
    return mean


def _decompose(dictionary, H_batch, payloads, *, prefix_cache=None, deadline=math.inf, active=True):
    started = time.monotonic(); deadline_check(deadline)
    if type(dictionary) is not ControlDictionary: raise TypeError("Exact NEW ControlDictionary required")
    architecture = dictionary._check(); base = dictionary.base_model
    if not isinstance(H_batch, NativeHOnlyBatch): raise TypeError("Only NativeHOnlyBatch control inputs")
    d = dictionary._payload.shape[1]
    payloads = owned_array(payloads, ndim=3)
    if (payloads.shape[1:] != (len(dictionary.gene_ids), d) or len(payloads) < 1
            or dictionary.kind == "fixed_extra_read" and len(payloads) != 1):
        raise ValueError("Complete-G [S,G,D] regression or [1,G,R] free-code payloads required")
    before, encoder_before = dict(base.costs), dict(base.encoder.costs)
    versions = base._versions(); modes = [(module, module.training) for module in base.modules()]
    costs = dict(conditional_reads=0, null_reads=0, regression_matrix_products=0,
        regression_multiply_coordinates=0, cpu_bridge_bytes=0, auxiliary_bridge_bytes=0,
        dense_key_projection_rows=0, dense_value_projection_rows=0, skipped_conditional_branches=0)
    base.eval()
    try:
        with torch.no_grad():
            encoded = base.encode(H_batch, prefix_cache=prefix_cache)
            direct_t = base.direct_mean(encoded); direct = direct_t.detach().cpu().numpy().copy()
            z = encoded.z.detach().cpu().numpy().copy()
            s, n, g = len(payloads), len(direct), len(dictionary.gene_ids)
            branches = np.broadcast_to(direct, (s, 1, n, g)).copy()
            costs["cpu_bridge_bytes"] += direct.nbytes + z.nbytes
            for scenario, payload in enumerate(payloads):
                deadline_check(deadline)
                if not active or not np.any(payload):
                    costs["skipped_conditional_branches"] += 1; continue
                tensor = torch.from_numpy(payload.copy()).to(base.encoder.compute_device)
                costs["auxiliary_bridge_bytes"] += tensor.numel() * tensor.element_size()
                if dictionary.kind == "joint_regression":
                    branch = regression_mean(encoded, direct_t, tensor)
                    costs["regression_matrix_products"] += 1
                    costs["regression_multiply_coordinates"] += n * g * d
                else:
                    branch = base.means_from_codes(encoded, tensor.unsqueeze(0))[0]
                    costs["conditional_reads"] += 1; costs["null_reads"] += 1
                    costs["dense_key_projection_rows"] += 2 * n * encoded.tokens.shape[1]
                    costs["dense_value_projection_rows"] += 2 * n * encoded.tokens.shape[1]
                branches[scenario, 0] = branch.detach().cpu().numpy()
                costs["cpu_bridge_bytes"] += branches[scenario, 0].nbytes
            costs["dense_key_projection_rows"] += n * (2 * 197 + 3 * 196)
            costs["dense_value_projection_rows"] += n * (2 * 197 + 3 * 196)
            costs.update(owned_branch_array_bytes=branches.nbytes, owned_z_array_bytes=z.nbytes,
                local_projection_rows=n * 196, seconds=time.monotonic() - started)
            for label, old, new in (("base", before, base.costs), ("encoder", encoder_before, base.encoder.costs)):
                for key, value in new.items():
                    if type(value) in (int, float): costs[label + "_" + key] = value - old.get(key, 0)
            deadline_check(deadline)
            if versions != base._versions() or dictionary._check() != architecture:
                raise ValueError("Control dictionary changed during H-only decomposition")
            for key, value in costs.items():
                if type(value) in (int, float): dictionary._costs[key] = dictionary._costs.get(key, 0) + value
            return direct, branches, z, costs
    finally:
        for module, mode in modes: module.training = mode
        base.encoder.eval()


def decompose_control_batch(dictionary, H_batch, payloads, *, prefix_cache=None, deadline=math.inf):
    return _decompose(dictionary, H_batch, payloads, prefix_cache=prefix_cache, deadline=deadline)


def compile_control_dictionary(base_model, cases, preprocessing=None, caches=None, *, kind,
                               fixed_codes=None, provenance=None, deadline=math.inf):
    """Finalize OWN state; no mutation or installation of any JCO dictionary."""
    started = time.monotonic(); deadline_check(deadline)
    base = _base_check(base_model); kind = checked_kind(kind, base.config)
    preprocessing = base.preprocessing if preprocessing is None else preprocessing
    cases = tuple(sorted(cases, key=lambda case: (case.patient_id, case.case_id)))
    if caches is None:
        caches = {}
        for case in cases:
            deadline_check(deadline); caches[case.case_id] = base.encoder.prefix_cache(case.image)
    _assert_fitting_boundary(base, cases, preprocessing, caches)
    versions = base._versions(); patients = tuple(sorted({case.patient_id for case in cases}))
    costs = {}; moments_id = solve_id = None
    if kind == "joint_regression":
        if fixed_codes is not None: raise ValueError("Regression cannot receive fixed codes")
        if len(patients) < 2: raise ValueError("Regression needs >=2 B patients")
        moments = _costed_call(compile_contrast_moments, costs, "moments_",
            base, cases, preprocessing, caches, deadline=deadline)
        solved = _costed_call(solve_joint, costs, "solve_", moments, patients, config=base.config, deadline=deadline)
        _add_costs(costs, moments.costs, "moments_"); _add_costs(costs, solved.report, "solve_")
        payload = solved.beta.detach().cpu().numpy().copy()
        moments_id, solve_id = moments.identity, solved.identity
    else:
        if not isinstance(fixed_codes, torch.Tensor) and not isinstance(fixed_codes, np.ndarray):
            raise TypeError("Final learned free code required")
        payload = (fixed_codes.detach().cpu().numpy().copy() if isinstance(fixed_codes, torch.Tensor)
                   else fixed_codes.copy())
        costs["frozen_free_code_bytes"] = payload.nbytes
    expected = dict(fitting_population="B" if kind == "joint_regression" else "F",
        training_patient_ids=list(patients), training_case_ids=[case.case_id for case in cases],
        preprocessing_identity=preprocessing.identity,
        compiler="canonical_native_response_v001" if kind == "joint_regression" else "final_free_gene_code_v001",
        moments_identity=moments_id, solve_identity=solve_id)
    if provenance is not None and clean_metadata(provenance) != expected:
        raise ValueError("Caller provenance differs from actual canonical control compilation")
    _synchronize(base.parameters()); deadline_check(deadline)
    if versions != base._versions(): raise ValueError("Changing base/flags during control finalization")
    result = ControlDictionary(base, kind=kind, beta=payload if kind == "joint_regression" else None,
        fixed_codes=payload if kind == "fixed_extra_read" else None, provenance=expected)
    costs["compilation_seconds"] = time.monotonic() - started
    result._costs = costs
    deadline_check(deadline)
    return result


def accumulate_control_gradients(base, cases, preprocessing, caches, *, kind, fixed_codes=None,
                                 direct_weight=0., warmup=False, deadline=math.inf, costs=None):
    """Complete query + implicit reference accumulation; never steps parameters."""
    _base_check(base, canonical_flags=False); kind = checked_kind(kind, base.config)
    if (type(warmup) is not bool or type(direct_weight) not in (int, float)
            or not math.isfinite(direct_weight) or direct_weight < 0):
        raise ValueError("Explicit phase and finite nonnegative scheduled direct weight required")
    if kind == "fixed_extra_read":
        if (not isinstance(fixed_codes, nn.Parameter) or not fixed_codes.is_leaf
                or fixed_codes.dtype != torch.float64 or fixed_codes.device != base.encoder.compute_device
                or tuple(fixed_codes.shape) != (len(base.gene_ids), base.config.code_width)
                or id(fixed_codes) in {id(parameter) for parameter in base.parameters()}):
            raise ValueError("Independent live outer free-code parameter required")
        if not bool(torch.isfinite(fixed_codes).all()): raise ValueError("Finite live free-code parameter required")
        if not warmup and not fixed_codes.requires_grad: raise ValueError("Fixed code graph must remain live")
    elif fixed_codes is not None: raise ValueError("Regression has no free-code parameter")
    costs = {} if costs is None else costs; deadline_check(deadline)
    cases = tuple(sorted(cases, key=lambda case: (case.patient_id, case.case_id)))
    _assert_fitting_boundary(base, cases, preprocessing, caches)
    versions = base._versions()
    aux_versions = None if fixed_codes is None else (id(fixed_codes), fixed_codes._version, fixed_codes.requires_grad)
    aligned, denominators = _population(cases, preprocessing)
    patients = tuple(sorted(denominators)); P = len(patients)
    if kind == "joint_regression" and P < 2: raise ValueError("Regression episodes require >=2 B patients")
    objective = 0.; moments = None; states = {}; leaves = {}
    if kind == "joint_regression" and not warmup:
        moments = _costed_call(compile_contrast_moments, costs, "moments_",
            base, cases, preprocessing, caches, deadline=deadline)
        _add_costs(costs, moments.costs, "moments_")
        for patient in patients:
            selected = tuple(p for p in patients if p != patient)
            states[patient] = _costed_call(solve_joint, costs, "solve_", moments, selected,
                config=base.config, deadline=deadline)
            leaves[patient] = states[patient].beta.detach().clone().requires_grad_(True)
            _add_costs(costs, states[patient].report, "solve_")
            costs["episode_joint_solves"] = costs.get("episode_joint_solves", 0) + 1
    for case in cases:
        deadline_check(deadline)
        if base._versions() != versions: raise ValueError("Changing weights/flags during control accumulation")
        encoded = base.encode(case.image, prefix_cache=caches[case.case_id])
        direct = base.direct_mean(encoded)
        if warmup: mean = direct
        elif kind == "joint_regression":
            mean = regression_mean(encoded, direct, leaves[case.patient_id].to(base.encoder.compute_device))
        else:
            # Fresh per-case view retains the same outer leaf and its live graph.
            mean = base.means_from_codes(encoded, fixed_codes.unsqueeze(0))[0]
            costs["live_free_code_case_reads"] = costs.get("live_free_code_case_reads", 0) + 1
        y, mask = aligned[case.case_id]; y = y.to(mean.device); mask = mask.to(mean.device)
        denominator = P * denominators[case.patient_id] * base.global_scale_squared
        value = ((mean[mask] - y[mask]).square().sum()
            + (0. if warmup else direct_weight) * (direct[mask] - y[mask]).square().sum()) / denominator
        if not bool(torch.isfinite(value)): raise FloatingPointError("Nonfinite native control objective")
        objective += float(value.detach()); value.backward()
        costs["query_case_backwards"] = costs.get("query_case_backwards", 0) + 1
        del encoded, direct, mean, y, mask, value
    if moments is not None:
        Gadj, cadj = torch.zeros_like(moments.operator_gram), torch.zeros_like(moments.cross)
        for patient in patients:
            incoming = leaves[patient].grad
            if incoming is None or not bool(torch.isfinite(incoming).all()):
                raise RuntimeError("Missing/nonfinite native beta query adjoint")
            left, right = _costed_call(joint_adjoint, costs, "adjoint_", states[patient], incoming.detach().cpu(), deadline=deadline)
            Gadj += left; cadj += right
            _add_costs(costs, states[patient].adjoint_costs, "adjoint_")
            costs["episode_joint_adjoints"] = costs.get("episode_joint_adjoints", 0) + 1
        replay = _costed_call(reference_vjp, costs, "reference_", base, cases, preprocessing,
            moments, Gadj, cadj, caches, deadline=deadline)
        _add_costs(costs, replay["costs"], "reference_")
        costs["complete_reference_vjps"] = costs.get("complete_reference_vjps", 0) + 1
    _synchronize(base.parameters()); deadline_check(deadline)
    if (base._versions() != versions or fixed_codes is not None
            and aux_versions != (id(fixed_codes), fixed_codes._version, fixed_codes.requires_grad)):
        raise ValueError("Control state changed before full accumulation completed")
    return dict(objective=objective, denominators=denominators, reference_pass=moments is not None,
        extra_free_code_active_parameters=0 if fixed_codes is None else fixed_codes.numel(),
        fixed_code_gradient_norm=None if fixed_codes is None or fixed_codes.grad is None else float(fixed_codes.grad.norm()))


@dataclass(frozen=True)
class ControlTrainingCheckpoint:
    base_model: NativeJointOperatorModel
    fixed_codes: object
    optimizer: object
    committed_steps: int


@dataclass(frozen=True)
class ControlFitResult:
    model: object | None
    report: dict
    checkpoint: object | None = None


def fit_control_dictionary(cases, *, kind, backbone_factory, base_reference, joint_config,
                           panel_size, config, device="cpu"):
    kind = checked_kind(kind, joint_config)
    if not isinstance(config, ControlFitConfig): raise TypeError("Explicit finite ControlFitConfig required")
    cases = tuple(cases)
    if not cases or any(not isinstance(case, NativeTrainingCase) for case in cases):
        raise TypeError("Nonempty fitting-only NativeTrainingCase objects required")
    checked_ids(tuple(case.case_id for case in cases), "unique control fitting cases")
    cases = tuple(sorted(cases, key=lambda case: (case.patient_id, case.case_id)))
    patients = tuple(sorted({case.patient_id for case in cases}))
    if kind == "joint_regression" and len(patients) < 2: raise ValueError("Regression requires >=2 B patients")
    if not callable(backbone_factory): raise TypeError("Caller-supplied backbone factory required")
    for case in cases:
        case.validate(); values = case.counts[case.observed]
        if bool((values != values.floor()).any()): raise ValueError("Observed native captured counts must be integer")
    started = time.monotonic(); deadline = started + config.seconds
    train_deadline = started + config.seconds * (1 - config.finalization_fraction)
    costs = dict(attempted_steps=0, optimizer_attempts=0, optimizer_executed=0, optimizer_returned=0,
        committed_steps=0, rejected_steps=0, incomplete_accumulations=0, regularizer_backwards=0,
        final_control_compilations=0)
    report = dict(schema="virtualst.native_joint_controls.fit_dictionary.v001", kind=kind,
        status="NO_COMPLETE_PREDICTOR", complete_predictor=False, config=asdict(config),
        joint_config=asdict(joint_config), fitting_patient_ids=list(patients), costs=costs,
        phases={name: dict(attempted=0, committed=0) for name in ("warmup", "joint", "terminal")}, steps=[],
        scientific_fits=0, extra_free_code_active_parameters=0,
        information="B-only response-control fit" if kind == "joint_regression" else "Independent full-F labels/scale/initialization; caller B-defined panel",
        independence="Shared parameters and preprocessing train on actual fitting patients; regression query excluded only from reference moments; not OOF",
        optimization="One complete gradient, explicit regularizer, clip, atomic AdamW transaction; no optimum claim")
    base = optimizer = fixed = dictionary = None
    def finish(status, stage, complete=False):
        report.update(status=status, stopped_stage=stage, complete_predictor=complete,
            elapsed_seconds=time.monotonic() - started)
        if base is not None:
            report["model_costs"], report["encoder_costs"] = dict(base.costs), dict(base.encoder.costs)
        checkpoint = None if base is None or optimizer is None else ControlTrainingCheckpoint(base, fixed, optimizer, costs["committed_steps"])
        return ControlFitResult(dictionary if complete else None, report, checkpoint)
    preprocessing = fit_preprocessing(cases, panel_size=panel_size)
    if time.monotonic() >= train_deadline: return finish("NO_COMPLETE_PREDICTOR", "preprocessing_deadline")
    target = torch.device(device)
    if target.type not in ("cpu", "cuda"): raise ValueError("Explicit CPU/CUDA fitting device required")
    if target.type == "cuda" and target.index is None: target = torch.device("cuda", torch.cuda.current_device())
    devices = [target.index] if target.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.default_generator.manual_seed(joint_config.seed)
        if devices: torch.cuda.default_generators[target.index].manual_seed(joint_config.seed)
        encoder = NativeImageEncoder(backbone_factory(json.loads(canonical(base_reference))),
            base_reference=base_reference, device=target)
        base = NativeJointOperatorModel(encoder, preprocessing, config=joint_config)
    fixed = initialize_fixed_codes(base) if kind == "fixed_extra_read" else None
    image, new = tuple(base.image_parameters()), tuple(base.new_parameters())
    outer = () if fixed is None else (fixed,)
    parameters = image + new + outer
    if not image or not new or len({id(p) for p in parameters}) != len(parameters):
        raise ValueError("Disjoint base-image/head/outer free-code parameters required")
    report["extra_free_code_active_parameters"] = 0 if fixed is None else fixed.numel()
    report["fixed_code_recipe"] = None if fixed is None else "independent_private_fanin_free_gene_code_v001"
    report["equal_active_capacity_claim"] = False
    anchors = [p.detach().to(torch.float64).clone() for p in image]
    optimizer = torch.optim.AdamW([dict(params=image, lr=config.image_lr), dict(params=new + outer, lr=config.new_lr)],
        betas=(.9, .999), eps=1e-8, weight_decay=0.)
    caches = {}; status = "MAX_STEPS"
    try:
        for case in cases:
            deadline_check(train_deadline); caches[case.case_id] = encoder.prefix_cache(case.image)
        report["prefix_cache_bytes"] = sum(cache.nbytes for cache in caches.values())
        report["preprocessing_identity"] = preprocessing.identity
        for phase, index, direct_weight in _schedule(config):
            if time.monotonic() >= train_deadline: status = "TRAIN_TIME_LIMIT"; break
            costs["attempted_steps"] += 1; report["phases"][phase]["attempted"] += 1
            base.train(True); base.set_image_adaptation(phase != "warmup"); base.set_relation_learning(phase != "warmup")
            if fixed is not None: fixed.requires_grad_(phase != "warmup")
            optimizer.zero_grad(set_to_none=True)
            row = dict(phase=phase, phase_index=index, direct_weight=direct_weight); report["steps"].append(row)
            try:
                info = accumulate_control_gradients(base, cases, preprocessing, caches, kind=kind,
                    fixed_codes=fixed, direct_weight=direct_weight, warmup=phase == "warmup", deadline=train_deadline, costs=costs)
                row["objective"] = info["objective"]; report["patient_denominators"] = info["denominators"]
                row["fixed_code_gradient_norm"] = info["fixed_code_gradient_norm"]
                if config.weight_decay:
                    penalty = config.weight_decay * _regularizer(image, new + outer, anchors)
                    penalty.backward(); costs["regularizer_backwards"] += 1; row["regularization"] = float(penalty.detach())
                row["gradient_norm_before_clip"] = float(torch.nn.utils.clip_grad_norm_(parameters,
                    config.gradient_clip, error_if_nonfinite=True))
            except TimeoutError:
                costs["incomplete_accumulations"] += 1; costs["rejected_steps"] += 1
                row["status"] = "INCOMPLETE_GRADIENT_TIME_LIMIT"; status = row["status"]
                optimizer.zero_grad(set_to_none=True); break
            except (FloatingPointError, RuntimeError, ValueError) as error:
                costs["rejected_steps"] += 1; status = "NUMERIC_OR_CONTRACT_GRADIENT_REJECTED"
                row.update(status=status, error_type=type(error).__name__, message=str(error)[:512])
                optimizer.zero_grad(set_to_none=True); break
            costs["optimizer_attempts"] += 1
            transaction = _optimizer_transaction(parameters, optimizer, train_deadline); row.update(transaction)
            costs["optimizer_executed"] += int(transaction["executed"]); costs["optimizer_returned"] += int(transaction["returned"])
            optimizer.zero_grad(set_to_none=True)
            if transaction["status"] != "COMMITTED":
                costs["rejected_steps"] += 1; status = transaction["status"]; break
            costs["committed_steps"] += 1; report["phases"][phase]["committed"] += 1
    except TimeoutError: return finish("NO_COMPLETE_PREDICTOR", "prefix_preparation_deadline")
    base.set_image_adaptation(True); base.set_relation_learning(True); base.eval()
    if fixed is not None: fixed.requires_grad_(True)
    try:
        costs["final_control_compilations"] += 1
        dictionary = _costed_call(compile_control_dictionary, costs, "final_", base, cases, preprocessing, caches,
            kind=kind, fixed_codes=fixed, deadline=deadline)
        _add_costs(costs, dictionary.costs, "final_")
        report["dictionary_identity"] = dictionary.identity
    except TimeoutError: return finish("NO_COMPLETE_PREDICTOR", "final_control_compilation_deadline")
    except (FloatingPointError, RuntimeError, ValueError) as error:
        report["failure"] = dict(type=type(error).__name__, message=str(error)[:512])
        return finish("NO_COMPLETE_PREDICTOR", "final_control_compilation_failure")
    return finish(status, "control_final_state_committed", True)


def _predictor_provenance(value, dictionary_architecture):
    value = clean_metadata(value)
    if set(value) != _PRED_PROVENANCE: raise ValueError("Exact P10 control-predictor provenance required")
    for key in ("B_patient_ids", "C_patient_ids", "F_patient_ids", "B_case_ids", "C_case_ids", "F_case_ids", "panel_gene_ids", "panel_B_patient_ids"):
        _plain_ids(value[key], key, empty=key.startswith("C_"))
    kind = dictionary_architecture["kind"]; actual = dictionary_architecture["provenance"]
    if (not set(value["B_patient_ids"]) <= set(value["F_patient_ids"])
            or not set(value["B_case_ids"]) <= set(value["F_case_ids"])
            or set(value["B_patient_ids"]) & set(value["C_patient_ids"])
            or set(value["B_case_ids"]) & set(value["C_case_ids"])
            or value["panel_B_patient_ids"] != value["B_patient_ids"]
            or set(value["panel_gene_ids"]) != set(dictionary_architecture["gene_ids"])
            or type(value["calibration_receipt_id"]) is not str or not value["calibration_receipt_id"]
            or len(value["calibration_receipt_id"]) > 512):
        raise ValueError("Actual B/C/F and common-panel ancestry must be explicit")
    if kind == "joint_regression":
        if (value["mode"] not in ("REFERENCE_ENVELOPE", "DIRECT_NO_CALIBRATION_MODE")
                or value["B_patient_ids"] != actual["training_patient_ids"]
                or set(value["B_case_ids"]) != set(actual["training_case_ids"])
                or set(value["F_patient_ids"]) != set(value["B_patient_ids"]) | set(value["C_patient_ids"])
                or set(value["F_case_ids"]) != set(value["B_case_ids"]) | set(value["C_case_ids"])
                or value["mode"] == "REFERENCE_ENVELOPE" and not value["C_patient_ids"]):
            raise ValueError("Regression envelope must retain original B fit and excluded C")
    elif (value["mode"] != "FULL_F_FIXED_EXTRA_READ" or value["C_patient_ids"] or value["C_case_ids"]
            or value["F_patient_ids"] != actual["training_patient_ids"]
            or set(value["F_case_ids"]) != set(actual["training_case_ids"])):
        raise ValueError("Fixed extra read is independent full-F without C calibration")
    if kind == "fixed_extra_read":
        records = dictionary_architecture["base_architecture"]["preprocessing_metadata"]["training_cases"]
        expected_B = {row["case_id"] for row in records if row["patient_id"] in value["B_patient_ids"]}
        if set(value["B_case_ids"]) != expected_B:
            raise ValueError("Fixed control panel-B cases must match their actual F patient ancestry")
    return value


def _predictor_architecture(value):
    value = clean_metadata(value)
    keys = {"schema", "kind", "dictionary_architecture", "dictionary_identity", "gene_ids", "operator_ids",
            "basis", "coefficients", "provenance", "source_pins"}
    if set(value) != keys or value["schema"] != PREDICTOR_SCHEMA:
        raise ValueError("Exact own control-predictor architecture required")
    dictionary = _dictionary_architecture(value["dictionary_architecture"])
    if (value["kind"] != dictionary["kind"] or value["gene_ids"] != dictionary["gene_ids"]
            or value["operator_ids"] != [value["kind"]]): raise ValueError("Control predictor/dictionary axes disagree")
    checked_sha(value["dictionary_identity"])
    b = value["basis"]; dimension = 3 * dictionary["base_architecture"]["config"]["probe_width"]
    if (type(b) is not dict or set(b) != {"K", "dimension", "metadata", "identity"}
            or type(b["K"]) is not int or not 1 <= b["K"] <= 65536 or b["dimension"] != dimension
            or type(b["metadata"]) is not dict or b["metadata"].get("dictionary_identity") != value["dictionary_identity"]
            or b["metadata"].get("model_identity") != dictionary["base_prediction_identity"]
            or b["metadata"].get("actual_anchors") != b["K"] or b["metadata"].get("probe_width") != dimension):
        raise ValueError("Full-z basis must bind this own control dictionary/model")
    checked_sha(b["identity"])
    coef = value["coefficients"]
    if (type(coef) is not dict or set(coef) != {"shape", "dtype", "sha256"}
            or coef["shape"] != [b["K"], 1, len(value["gene_ids"])] or coef["dtype"] != "float64"):
        raise ValueError("Own one-control coefficients[K,1,G] required")
    checked_sha(coef["sha256"])
    _predictor_provenance(value["provenance"], dictionary)
    if value["kind"] == "fixed_extra_read" and (b["K"] != 1 or b["metadata"].get("requested_anchors") != 1):
        raise ValueError("Fixed full-F output uses exact constant K1 basis")
    _checked_pins(value["source_pins"])
    if value["source_pins"] != dictionary["source_pins"]: raise ValueError("Predictor/dictionary source closure mismatch")
    return value


def predictor_state_spec(predictor_architecture):
    value = _predictor_architecture(predictor_architecture); b = value["basis"]
    return {"coefficients": dict(shape=value["coefficients"]["shape"], dtype="float64"),
        "basis.mean": dict(shape=[b["dimension"]], dtype="float64"),
        "basis.scale": dict(shape=[b["dimension"]], dtype="float64"),
        "basis.anchors": dict(shape=[b["K"], b["dimension"]], dtype="float64")}


def predictor_identity_from_state(predictor_architecture, basis, coefficients):
    value = _predictor_architecture(predictor_architecture)
    if type(basis) is not BasisState: raise TypeError("Exact immutable numeric BasisState required")
    coefficients = coefficient_array(coefficients, basis.K, 1, len(value["gene_ids"]))
    if (basis.identity != value["basis"]["identity"] or basis.metadata != value["basis"]["metadata"]
            or basis.dimension != value["basis"]["dimension"] or basis.K != value["basis"]["K"]
            or array_identity(coefficients) != value["coefficients"]):
        raise ValueError("Own control basis/coefficients differ from saved architecture")
    if value["kind"] == "fixed_extra_read":
        if (basis.metadata["requested_anchors"] != 1 or np.any(basis.mean)
                or np.any(basis.scale != 1) or np.any(basis.anchors)):
            raise ValueError("Fixed full-F output requires canonical constant K1 zero/one basis state")
        if not np.all(coefficients == 1):
            raise ValueError("Fixed full-F complete branch requires all-one coefficients; no calibration certificate")
    if value["provenance"]["mode"] == "DIRECT_NO_CALIBRATION_MODE" and np.any(coefficients):
        raise ValueError("No-usable-C mode requires exact zero coefficients")
    return identity(dict(architecture=value, basis_identity=basis.identity, coefficients=array_identity(coefficients)))


class NativeExplanationPredictor:
    def __init__(self, dictionary, basis, coefficients, *, provenance):
        if type(dictionary) is not ControlDictionary: raise TypeError("Exact own ControlDictionary required")
        if type(basis) is not BasisState: raise TypeError("Exact immutable numeric BasisState required")
        self._dictionary, self._basis = dictionary.copy(), basis.copy()
        self._coefficients = coefficient_array(coefficients, basis.K, 1, len(dictionary.gene_ids))
        base = dictionary.base_model
        expected = [{key: row[key] for key in ("case_id", "patient_id", "support_ids", "image_sha256")}
            for row in sorted(base.preprocessing.metadata["training_cases"], key=lambda row: (row["patient_id"], row["case_id"]))]
        if basis.metadata["B_images"] != expected:
            raise ValueError("Numeric basis must retain actual original B/F fitting-image ancestry")
        architecture = _predictor_architecture(dict(schema=PREDICTOR_SCHEMA, kind=dictionary.kind,
            dictionary_architecture=dictionary.architecture(), dictionary_identity=dictionary.identity,
            gene_ids=list(dictionary.gene_ids), operator_ids=list(dictionary.operator_ids),
            basis=dict(K=basis.K, dimension=basis.dimension, metadata=basis.metadata, identity=basis.identity),
            coefficients=array_identity(self._coefficients), provenance=clean_metadata(provenance), source_pins=source_pins()))
        self._architecture_json = canonical(architecture).decode("utf-8")
        self._identity = predictor_identity_from_state(architecture, self._basis, self._coefficients)
        self._costs = {}

    @property
    def dictionary(self): return self._dictionary.copy()
    @property
    def basis(self): return self._basis.copy()
    @property
    def coefficients(self): return self._coefficients.copy()
    @property
    def gene_ids(self): return self._dictionary.gene_ids
    @property
    def operator_ids(self): return self._dictionary.operator_ids
    @property
    def provenance(self): return json.loads(self._architecture_json)["provenance"]
    @property
    def costs(self): return json.loads(json.dumps(self._costs))

    def _check(self):
        self._dictionary._check(); architecture = json.loads(self._architecture_json)
        if (self._dictionary.identity != architecture["dictionary_identity"] or source_pins() != architecture["source_pins"]
                or predictor_identity_from_state(architecture, self._basis, self._coefficients) != self._identity):
            raise ValueError("Stale/mutated own control predictor")
        return architecture

    def architecture(self): return self._check()

    def prediction_identity(self):
        self._check(); return self._identity

    def predict_mean(self, H_batch, *, gene_ids=None):
        self._check(); dictionary = self._dictionary
        requested = dictionary.gene_ids if gene_ids is None else checked_ids(gene_ids, "requested native genes")
        lookup = {gene: index for index, gene in enumerate(dictionary.gene_ids)}
        if any(gene not in lookup for gene in requested): raise ValueError("Unknown native gene query")
        direct, branches, z, costs = _decompose(dictionary, H_batch, dictionary._payload[None, :, :],
            active=bool(np.any(self._coefficients)))
        pi = basis_values(self._basis, z)
        result = mix_native(direct, branches[0], pi, self._coefficients)
        self._check()
        costs.update(prediction_calls=1, basis_probe_calls=0,
            basis_distance_coordinates=0 if self._basis.K == 1 else len(z) * self._basis.K * self._basis.dimension,
            basis_softmax_entries=0 if self._basis.K == 1 else len(z) * self._basis.K,
            mixture_coefficient_entries=self._coefficients.size)
        for key, value in costs.items():
            if type(value) in (int, float): self._costs[key] = self._costs.get(key, 0) + value
        self._costs["last_prediction"] = costs
        return torch.from_numpy(result[:, [lookup[gene] for gene in requested]].copy()).to(dtype=torch.float64)
