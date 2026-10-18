"""Nonzero-start PMRI/control fitting with frozen current-state moment VJPs."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import time

import torch

from .contracts import CompiledRelationState, NativeImageEncoder, NativeTrainingCase, canonical
from .model import NativeRelationModel, RelationConfig
from .preprocessing import fit_preprocessing, align_case
from .relations import accumulate_moments, moment_vjp
from virtualst.native_query_v001.training import _optimizer_transaction, _regularizer, _synchronize


@dataclass(frozen=True)
class FitConfig:
    seconds: float
    warmup_steps: int = 1
    joint_steps: int = 6
    terminal_steps: int = 3
    image_lr: float = 1e-4
    new_lr: float = 1e-3
    gradient_clip: float = 1.
    weight_decay: float = 1e-4
    finalization_fraction: float = .25

    def __post_init__(self):
        for name in ("warmup_steps", "joint_steps", "terminal_steps"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError("Explicit positive finite phase step counts required")
        for name in ("seconds", "image_lr", "new_lr", "gradient_clip"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("Positive finite " + name + " required")
        if (type(self.weight_decay) not in (int, float) or not math.isfinite(self.weight_decay)
                or self.weight_decay < 0 or type(self.finalization_fraction) not in (int, float)
                or not 0 < self.finalization_fraction < 1):
            raise ValueError("Nonnegative L2 and prospective finalization reserve in(0,1) required")


@dataclass(frozen=True)
class TrainingCheckpoint:
    """Fitting-only in-memory objects; serialization/trainer resume not claimed."""
    model: NativeRelationModel
    optimizer: object
    committed_steps: int


@dataclass(frozen=True)
class FitResult:
    model: NativeRelationModel | None
    report: dict
    checkpoint: TrainingCheckpoint | None = None


def _versions(model):
    return tuple((name, id(value), value._version) for name, value in
                 list(model.named_parameters()) + list(model.named_buffers()))


def _deadline(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("Declared computation deadline")


def _denominators(cases, preprocessing):
    aligned, denominators = {}, {}
    for case in cases:
        y, mask = align_case(case, preprocessing)
        aligned[case.case_id] = y, mask
        patient = denominators.setdefault(case.patient_id, dict(observed=0, supports=0))
        patient["observed"] += int(mask.sum())
        patient["supports"] += case.image.n_supports
    if any(p["observed"] <= 0 for p in denominators.values()):
        raise ValueError("Each fitting patient requires observed selected-panel entries")
    return aligned, denominators


def _assert_fitting_boundary(model, cases, preprocessing, caches):
    """Reject a different fitting/reference population or silently replaced input."""
    if model.preprocessing.identity != preprocessing.identity:
        raise ValueError("Model and relation compiler preprocessing ancestry differ")
    metadata = preprocessing.metadata
    records = {item["case_id"]: item for item in metadata["training_cases"]}
    if len(cases) != len(records) or {case.case_id for case in cases} != set(records):
        raise ValueError("Reference compiler requires the exact declared fitting cases")
    for case in cases:
        item = records[case.case_id]
        if (case.patient_id != item["patient_id"] or list(case.gene_ids) != item["gene_ids"]
                or list(case.image.support_ids) != item["support_ids"]):
            raise ValueError("Reference case/patient/gene/support ancestry changed")
        for name, value in (("counts", case.counts), ("observed", case.observed)):
            digest = sha256(value.detach().contiguous().numpy().tobytes()).hexdigest()
            if digest != item[name+"_sha256"]:
                raise ValueError("Reference fitting count/mask ancestry changed")
        cache = caches.get(case.case_id)
        if cache is None:
            raise ValueError("Complete bound fitting prefix caches required")
        model.encoder._validate_cache(case.image, cache)
        if cache.metadata["input_sha256"] != item["image_sha256"]:
            raise ValueError("Reference image/geometry ancestry changed")


def _raw_sse(mean, counts, observed):
    value = (mean[observed.to(mean.device)]-counts[observed].to(mean.device)).square().sum()
    if not bool(torch.isfinite(value)):
        raise FloatingPointError("Nonfinite native raw SSE")
    return value


def accumulate_gradients(model, cases, preprocessing, caches, *, beta=0.,
                         warmup=False, deadline=math.inf, costs=None):
    """Accumulate the full query+reference gradient before any parameter change.

    The caller clears gradients. This function never steps an optimizer. Small
    Phi graphs are recreated for every query case; shared moment leaves collect
    their total adjoints, then current-state image probes receive exact VJPs.
    """
    costs = {} if costs is None else costs

    def charge(name):
        costs[name] = costs.get(name, 0)+1

    cases = tuple(cases)
    _assert_fitting_boundary(model, cases, preprocessing, caches)
    aligned, denominators = _denominators(cases, preprocessing)
    patients = len(denominators)
    versions = _versions(model)
    relation_active = not warmup and model.config.mode != "direct"
    moments = None
    leaves = None
    if relation_active:
        if patients < 2:
            raise ValueError("PMRI needs two fitting patients; use explicit direct mode for P=1")
        moments = accumulate_moments(model, cases, preprocessing, caches, deadline=deadline)
        leaves = tuple(value.to(model.encoder.compute_device).detach().requires_grad_()
                       for value in (moments.a, moments.v, moments.C))
    objective_value = 0.
    for case in cases:
        _deadline(deadline)
        encoded = model.encode(case.image, prefix_cache=caches[case.case_id])
        charge("query_case_forwards")
        if relation_active:
            codes = model.codes_from_moments(*leaves, moments.available.to(model.encoder.compute_device))
            charge("Phi_case_forwards")
            refs = [index for index, patient in enumerate(moments.patient_ids) if patient != case.patient_id]
            # Exclusion concerns the WHOLE patient, including every case/alias.
            indices = torch.tensor(refs, dtype=torch.int64, device=codes.device)
            mean, direct = model.means_from_codes(encoded, codes.index_select(0, indices))
        else:
            mean = direct = model.direct_mean(encoded)
        y, mask = aligned[case.case_id]
        sse = _raw_sse(mean, y, mask)
        if beta and not warmup:
            sse = sse + beta*_raw_sse(direct, y, mask)
        objective = sse/(patients*denominators[case.patient_id]["observed"])/preprocessing.global_scale_squared
        _deadline(deadline)
        objective.backward()
        charge("query_case_backwards")
        objective_value += float(objective.detach())
        del encoded, mean, direct, sse, objective
        if relation_active:
            del codes
    if relation_active:
        if _versions(model) != versions:
            raise ValueError("Parameters changed between query and reference passes")
        adjoints = tuple(torch.zeros_like(value) if value.grad is None else value.grad.detach()
                         for value in leaves)
        for case in cases:
            _deadline(deadline)
            zeta = model.probe(case.image, prefix_cache=caches[case.case_id])
            charge("reference_vjp_case_forwards")
            y, mask = aligned[case.case_id]
            gradient = moment_vjp(moments, case.patient_id, zeta.detach().cpu(), y, mask, *adjoints)
            _deadline(deadline)
            zeta.backward(gradient.to(device=zeta.device, dtype=zeta.dtype))
            charge("reference_vjp_case_backwards")
        if _versions(model) != versions:
            raise ValueError("Parameters changed during the reference VJP")
    _deadline(deadline)
    return dict(objective=objective_value, denominators=denominators,
                reference_pass=relation_active, moments_metadata=None if moments is None else moments.metadata)


def compile_codes(model, cases, preprocessing, caches, *, deadline):
    """Compile ONLY current final-state codes; no fitting arrays in the artifact."""
    _deadline(deadline)
    cases = tuple(cases)
    _assert_fitting_boundary(model, cases, preprocessing, caches)
    versions = _versions(model)
    if model.config.mode == "direct":
        patient_ids = ()
        codes = torch.empty((0, len(model.gene_ids), model.config.code_width), dtype=torch.float64)
        available = torch.empty((0, len(model.gene_ids)), dtype=torch.bool)
    else:
        moments = accumulate_moments(model, cases, preprocessing, caches, deadline=deadline)
        patient_ids = moments.patient_ids
        available = moments.available
        with torch.no_grad():
            codes = model.codes_from_moments(*(value.to(model.encoder.compute_device)
                for value in (moments.a, moments.v, moments.C, available))).detach().cpu()
    _synchronize(model.parameters())
    if _versions(model) != versions:
        raise ValueError("Final relation compiler saw changing weights")
    _deadline(deadline)
    compiled = CompiledRelationState(patient_ids, model.gene_ids, codes, available,
        model.prediction_identity(), dict(schema="virtualst.native_relation.compiled.v001",
            kind=model.config.mode, preprocessing_identity=preprocessing.identity,
            fitting_case_ids=[case.case_id for case in cases], compiler="current_state_two_pass_moments"))
    _deadline(deadline)
    previous = (model._compiled_state, model._compiled_versions, model._compiled_code_versions)
    try:
        model.install_codes(compiled)
        _deadline(deadline)
    except Exception:
        # No installed code state from an expired/failed proposal becomes selected.
        model._compiled_state, model._compiled_versions, model._compiled_code_versions = previous
        raise
    return compiled


def _schedule(config):
    for index in range(config.warmup_steps):
        yield "warmup", index, 0.
    for index in range(config.joint_steps):
        yield "joint", index, 1-(index+1)/(config.joint_steps+1)
    for index in range(config.terminal_steps):
        yield "terminal", index, 0.


def fit_model(cases, *, backbone_factory, base_reference, relation_config,
              panel_size, config, device="cpu"):
    if not isinstance(config, FitConfig) or not isinstance(relation_config, RelationConfig):
        raise TypeError("Explicit finite fitting and relation configs required")
    cases = tuple(cases)
    if not cases or any(not isinstance(case, NativeTrainingCase) for case in cases):
        raise TypeError("Nonempty fitting cases required")
    cases = tuple(sorted(cases, key=lambda case: (case.patient_id, case.case_id)))
    patients = {case.patient_id for case in cases}
    if len(patients) < 2 and relation_config.mode != "direct":
        raise ValueError("PMRI needs at least two patients; select explicit direct mode for one patient")
    if not callable(backbone_factory):
        raise TypeError("Explicit caller-supplied base factory required")
    started = time.monotonic()
    deadline = started+config.seconds
    training_deadline = started+config.seconds*(1-config.finalization_fraction)
    costs = dict(attempted_steps=0, optimizer_attempts=0, optimizer_executed=0,
        optimizer_returned=0, committed_steps=0, rejected_steps=0, incomplete_accumulations=0,
        regularizer_backwards=0, final_code_compilations=0)
    report = dict(schema="virtualst.native_relation.fit.v002", status="NO_COMPLETE_PREDICTOR",
        config=asdict(config), relation_config=asdict(relation_config), costs=costs,
        phases={name: dict(attempted=0, committed=0) for name in ("warmup", "joint", "terminal")},
        steps=[], complete_predictor=False, source_scope="constructed/internal; no study release",
        optimizer="AdamW(.9,.999,eps1e-8),decay0; one explicit late-anchor/new-head L2",
        finalization_reserve_seconds=config.seconds*config.finalization_fraction,
        independence="patient-excluded forward demonstrations, not OOF evaluation",
        precision="image32/new heads and moments64; finite steps not an optimum",
        learning_recipe="fanin_probe_controls_v002",
        initialization="private named fan-in nonzero relation readout; common tensors unchanged across modes",
        control_path="probe-matched direct/output-only" if relation_config.mode != "query" else "conditional image-read PMRI",
        control_paths=dict(mode=relation_config.mode,
            direct_probe=relation_config.mode in ("direct", "readout"),
            direct_adapter=relation_config.mode in ("direct", "readout"),
            conditional_image_read=relation_config.mode == "query",
            output_only_adapter=relation_config.mode == "readout",
            reference_compiler=relation_config.mode != "direct"),
        capacity="Common instantiated inventory; active paths and independently learned features differ. No equal active-capacity claim.")
    model = optimizer = None

    def finish(status, stage, complete=False):
        report.update(status=status, stopped_stage=stage, complete_predictor=complete,
                      elapsed_seconds=time.monotonic()-started)
        if model is not None:
            report["model_costs"] = dict(model.costs)
            report["encoder_costs"] = dict(model.encoder.costs)
        checkpoint = None if model is None or optimizer is None else TrainingCheckpoint(model, optimizer, costs["committed_steps"])
        return FitResult(model if complete else None, report, checkpoint)

    preprocessing = fit_preprocessing(cases, panel_size=panel_size)
    if time.monotonic() >= training_deadline:
        return finish("NO_COMPLETE_PREDICTOR", "preprocessing_deadline")
    target = torch.device(device)
    if target.type not in ("cpu", "cuda"):
        raise ValueError("Explicit CPU/CUDA execution required")
    if target.type == "cuda" and target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())
    devices = [target.index] if target.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.default_generator.manual_seed(relation_config.seed)
        if devices:
            torch.cuda.default_generators[target.index].manual_seed(relation_config.seed)
        encoder = NativeImageEncoder(backbone_factory(json.loads(canonical(base_reference))),
                                     base_reference=base_reference, device=target)
        model = NativeRelationModel(encoder, preprocessing, config=relation_config)
    image, new = tuple(model.image_parameters()), tuple(model.new_parameters())
    if not image or not new or len({id(p) for p in image+new}) != len(image+new):
        raise ValueError("Disjoint image/new fitting parameters required")
    anchors = [p.detach().to(torch.float64).clone() for p in image]
    optimizer = torch.optim.AdamW([dict(params=image, lr=config.image_lr), dict(params=new, lr=config.new_lr)],
                                 betas=(.9, .999), eps=1e-8, weight_decay=0.)
    caches = {}
    try:
        for case in cases:
            _deadline(training_deadline)
            caches[case.case_id] = encoder.prefix_cache(case.image)
        report["prefix_cache_bytes"] = sum(cache.nbytes for cache in caches.values())
        report["preprocessing_identity"] = preprocessing.identity
        status = "MAX_STEPS"
        for phase, phase_index, beta in _schedule(config):
            if time.monotonic() >= training_deadline:
                status = "TRAIN_TIME_LIMIT"
                break
            costs["attempted_steps"] += 1
            report["phases"][phase]["attempted"] += 1
            model.train(True)
            model.set_image_adaptation(phase != "warmup")
            model.set_relation_learning(phase != "warmup")
            optimizer.zero_grad(set_to_none=True)
            record = dict(phase=phase, phase_index=phase_index, direct_weight=beta)
            report["steps"].append(record)
            try:
                info = accumulate_gradients(model, cases, preprocessing, caches,
                    beta=beta, warmup=phase == "warmup", deadline=training_deadline, costs=costs)
                record["objective"] = info["objective"]
                report["patient_denominators"] = info["denominators"]
                if config.weight_decay:
                    penalty = config.weight_decay*_regularizer(image, new, anchors)
                    penalty.backward()
                    costs["regularizer_backwards"] += 1
                    record["regularization"] = float(penalty.detach())
                norm = torch.nn.utils.clip_grad_norm_(image+new, config.gradient_clip, error_if_nonfinite=True)
                record["gradient_norm_before_clip"] = float(norm)
            except TimeoutError:
                costs["incomplete_accumulations"] += 1
                costs["rejected_steps"] += 1
                record["status"] = "INCOMPLETE_GRADIENT_TIME_LIMIT"
                optimizer.zero_grad(set_to_none=True)
                status = "TRAIN_TIME_LIMIT"
                break
            except (FloatingPointError, RuntimeError) as error:
                costs["incomplete_accumulations"] += 1
                costs["rejected_steps"] += 1
                record.update(status="NUMERIC_GRADIENT_REJECTED", error_type=type(error).__name__)
                optimizer.zero_grad(set_to_none=True)
                status = "NUMERIC_GRADIENT_REJECTED"
                break
            costs["optimizer_attempts"] += 1
            transaction = _optimizer_transaction(image+new, optimizer, training_deadline)
            record.update(transaction)
            costs["optimizer_executed"] += int(transaction["executed"])
            costs["optimizer_returned"] += int(transaction["returned"])
            optimizer.zero_grad(set_to_none=True)
            if transaction["status"] != "COMMITTED":
                costs["rejected_steps"] += 1
                status = transaction["status"]
                break
            costs["committed_steps"] += 1
            report["phases"][phase]["committed"] += 1
    except TimeoutError:
        return finish("NO_COMPLETE_PREDICTOR", "prefix_preparation_deadline")
    # No code from an earlier model state survives as a completed prediction.
    model.set_image_adaptation(True)
    model.set_relation_learning(True)
    model.eval()
    try:
        costs["final_code_compilations"] += 1
        compiled = compile_codes(model, cases, preprocessing, caches, deadline=deadline)
        report["compiled_identity"] = compiled.identity
        report["compiled_code_bytes"] = compiled.codes.numel()*8+compiled.available.numel()
    except TimeoutError:
        return finish("NO_COMPLETE_PREDICTOR", "final_code_compilation_deadline")
    return finish(status, "joint_final_state_committed", complete=True)
