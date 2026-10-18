"""Finite patient-equal CMQR learning, with coherent accepted-state transactions.

Only caller-supplied fitting cases and a caller-resolved base are used. This is
an internal implementation; it does not release a scientific study or load data.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass
import math
import time

import torch

from .contracts import NativeTrainingCase, canonical
from .encoder import NativeImageEncoder
from .losses import loss_terms
from .model import NativeQueryModel, QueryConfig
from .preprocessing import align_case, fit_preprocessing


@dataclass(frozen=True)
class FitConfig:
    seconds: float
    warmup_steps: int = 1
    structured_steps: int = 6
    raw_steps: int = 3
    image_lr: float = 1e-4
    new_lr: float = 1e-3
    gradient_clip: float = 1.
    weight_decay: float = 1e-4
    group_max: float = .1

    def __post_init__(self):
        for name in ("warmup_steps", "structured_steps", "raw_steps"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError("All three finite phase step counts must be positive integers")
        for name in ("seconds", "image_lr", "new_lr", "gradient_clip"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("Positive finite " + name + " required")
        for name in ("weight_decay", "group_max"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError("Nonnegative finite " + name + " required")


@dataclass(frozen=True)
class FitResult:
    model: NativeQueryModel | None
    report: dict


def _synchronize(parameters):
    devices = {p.device for p in parameters if p.device.type == "cuda"}
    for device in devices:
        torch.cuda.synchronize(device)


def _finite_optimizer(optimizer):
    return all(not isinstance(v, torch.Tensor) or bool(torch.isfinite(v).all())
               for state in optimizer.state.values() for v in state.values())


def _optimizer_transaction(parameters, optimizer, deadline):
    """Rollback BOTH parameter and optimizer proposals on expiry/failure.

    Only selected trainable parameters are cloned. The frozen image prefix is
    never copied into a transaction or an optimizer. A returned step is distinct
    from an accepted one, including on CUDA where work must finish before check.
    """
    parameters = tuple(parameters)
    if time.monotonic() >= deadline:
        return dict(status="TIME_LIMIT_REJECTED", executed=False, returned=False)
    before = [p.detach().clone() for p in parameters]
    optimizer_before = deepcopy(optimizer.state_dict())
    executed = returned = False
    error_type = None
    try:
        if time.monotonic() >= deadline:
            status = "TIME_LIMIT_REJECTED"
        else:
            executed = True
            optimizer.step()
            returned = True
            _synchronize(parameters)
            if time.monotonic() >= deadline:
                status = "TIME_LIMIT_REJECTED"
            elif (not all(bool(torch.isfinite(p).all()) for p in parameters)
                  or not _finite_optimizer(optimizer)):
                status = "NONFINITE_REJECTED"
            else:
                status = "COMMITTED"
    except Exception as error:
        status, error_type = "ERROR_REJECTED", type(error).__name__
    if status != "COMMITTED":
        with torch.no_grad():
            for parameter, previous in zip(parameters, before):
                parameter.copy_(previous)
        optimizer.load_state_dict(optimizer_before)
    result = dict(status=status, executed=executed, returned=returned)
    if error_type is not None:
        result["error_type"] = error_type
    return result


def _phase_schedule(config):
    for index in range(config.warmup_steps):
        yield "warmup", index, 1., .25, 0.
    # Sample the interior of a continuous triangular group curriculum. The next
    # raw phase supplies its exact zero endpoint, even for a single middle step.
    for index in range(config.structured_steps):
        progress = (index + 1) / (config.structured_steps + 1)
        yield "structured", index, 1-progress, .25*(1-progress), config.group_max*(1-abs(2*progress-1))
    for index in range(config.raw_steps):
        yield "raw", index, 0., 0., 0.


def _regularizer(image, new, anchors):
    # Explicit mean-square late anchor and new-weight L2. AdamW's own decay is
    # zero: this is the single declared regularizer, not two overlapping ones.
    image_n = sum(p.numel() for p in image)
    new_n = sum(p.numel() for p in new)
    total = new[0].new_zeros(())
    for parameter, anchor in zip(image, anchors):
        total = total + (parameter.to(torch.float64)-anchor).square().sum() / max(1, image_n)
    for parameter in new:
        total = total + parameter.square().sum() / new_n
    return .5 * total


def fit_model(cases, *, backbone_factory, base_reference, query_config,
              panel_size, config, device="cpu"):
    """Return the latest complete H-only predictor and a fitting-only receipt.

    All cases of each patient share n_obs,p and n_support,p. Each case graph is
    freed after its backward; exactly one update follows the FULL patient sum.
    There is no target-based stopping, automatic download or saved trainer state.
    """
    if not isinstance(config, FitConfig) or not isinstance(query_config, QueryConfig):
        raise TypeError("Explicit FitConfig and QueryConfig required")
    if not callable(backbone_factory):
        raise TypeError("Explicit caller-resolved backbone_factory required")
    cases = tuple(cases)
    if not cases or any(not isinstance(c, NativeTrainingCase) for c in cases):
        raise TypeError("Nonempty fitting NativeTrainingCase objects required")
    cases = tuple(sorted(cases, key=lambda c: (c.patient_id, c.case_id)))
    started = time.monotonic()
    deadline = started + config.seconds
    costs = dict(attempted_steps=0, optimizer_attempts=0, optimizer_executed=0,
                 optimizer_returned=0, committed_steps=0, rejected_steps=0,
                 case_forwards=0, local_forwards=0, case_backwards=0,
                 regularizer_backwards=0, incomplete_accumulations=0)
    report = dict(schema="virtualst.native_query.fit.v001", status="NO_COMPLETE_PREDICTOR",
        config=asdict(config), query_config=asdict(query_config), costs=costs,
        phases={phase: dict(attempted=0, committed=0) for phase in ("warmup", "structured", "raw")},
        steps=[], data_access="supplied fitting cases only; no readers or downloads",
        complete_predictor=False, optimizer="AdamW betas(.9,.999),eps1e-8,decay0; explicit L2 only",
        regularizer="weight_decay/2*(mean selected-late squared change + mean new-parameter squared weight)",
        transaction="selected parameters and optimizer state commit together; CUDA synchronized",
        stopping="finite declared schedule/deadline, no optimum certificate")
    model = None

    def finish(status, stage):
        report.update(status=status, stopped_stage=stage,
                      elapsed_seconds=time.monotonic()-started, complete_predictor=model is not None)
        if model is not None:
            model.set_image_adaptation(True)
            model.eval()
            report["encoder_costs"] = dict(model.encoder.costs)
        return FitResult(model, report)

    preprocessing = fit_preprocessing(cases, panel_size=panel_size)
    if time.monotonic() >= deadline:
        return finish("NO_COMPLETE_PREDICTOR", "preprocessing_deadline")
    target_device = torch.device(device)
    if target_device.type not in ("cpu", "cuda"):
        raise ValueError("Explicit CPU/CUDA device required")
    if target_device.type == "cuda" and target_device.index is None:
        target_device = torch.device("cuda", torch.cuda.current_device())
    cuda_devices = [target_device.index] if target_device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.default_generator.manual_seed(query_config.seed)
        if cuda_devices:
            torch.cuda.default_generators[target_device.index].manual_seed(query_config.seed)
        import json
        backbone = backbone_factory(json.loads(canonical(base_reference)))
        encoder = NativeImageEncoder(backbone, base_reference=base_reference, device=target_device)
        candidate = NativeQueryModel(encoder, preprocessing, config=query_config)
    _synchronize(candidate.parameters())
    if time.monotonic() >= deadline:
        return finish("NO_COMPLETE_PREDICTOR", "construction_deadline")
    model = candidate
    image, new = tuple(model.image_parameters()), tuple(model.new_parameters())
    if not image or not new or len({id(p) for p in image+new}) != len(image+new):
        raise ValueError("Disjoint nonempty selected-image and new parameter groups required")
    if not all(bool(torch.isfinite(p).all()) for p in image+new):
        model = None
        return finish("NO_COMPLETE_PREDICTOR", "nonfinite_initialization")
    anchors = [p.detach().to(torch.float64).clone() for p in image]
    optimizer = torch.optim.AdamW([dict(params=image, lr=config.image_lr),
        dict(params=new, lr=config.new_lr)], betas=(.9, .999), eps=1e-8, weight_decay=0.)
    aligned, caches = {}, {}
    by_patient = defaultdict(lambda: dict(observed=0, supports=0))
    for case in cases:
        if time.monotonic() >= deadline:
            return finish("TIME_LIMIT", "prefix_preparation")
        counts, observed = align_case(case, preprocessing)
        aligned[case.case_id] = counts, observed
        by_patient[case.patient_id]["observed"] += int(observed.sum())
        by_patient[case.patient_id]["supports"] += case.image.n_supports
        caches[case.case_id] = encoder.prefix_cache(case.image)
    if any(v["observed"] <= 0 for v in by_patient.values()):
        raise ValueError("Every fitting patient must have observed selected-panel entries")
    report["patient_denominators"] = dict(sorted(by_patient.items()))
    report["preprocessing_identity"] = preprocessing.identity
    report["prefix_cache_bytes"] = sum(cache.nbytes for cache in caches.values())
    report["fitting_case_ids"] = [case.case_id for case in cases]
    patients = len(by_patient)
    for phase, phase_index, initial_weight, local_weight, group_weight in _phase_schedule(config):
        if time.monotonic() >= deadline:
            return finish("TIME_LIMIT", "before_update")
        costs["attempted_steps"] += 1
        report["phases"][phase]["attempted"] += 1
        model.train(True)
        model.set_image_adaptation(phase != "warmup")
        optimizer.zero_grad(set_to_none=True)
        record = dict(phase=phase, phase_index=phase_index, initial_weight=initial_weight,
                      local_weight=local_weight, group_weight=group_weight, case_losses=[])
        report["steps"].append(record)
        complete, failure = True, None
        for case in cases:
            if time.monotonic() >= deadline:
                complete, failure = False, "TIME_LIMIT"
                break
            counts, observed = aligned[case.case_id]
            denominator = by_patient[case.patient_id]
            output = model(case.image, prefix_cache=caches[case.case_id])
            costs["case_forwards"] += 1
            terms = loss_terms(output, counts, observed, preprocessing)
            raw = terms["final_sse"] + initial_weight*terms["initial_sse"]
            if local_weight:
                local = model(case.image, local_only=True, prefix_cache=caches[case.case_id])
                costs["local_forwards"] += 1
                local_terms = loss_terms(local, counts, observed, preprocessing)
                raw = raw + local_weight*local_terms["final_sse"]
            objective = (raw/(patients*denominator["observed"])/preprocessing.global_scale_squared
                         + group_weight*terms["group_sse"]/(patients*denominator["supports"]))
            if not bool(torch.isfinite(objective)):
                complete, failure = False, "NONFINITE_GRADIENT"
                break
            record["case_losses"].append(float(objective.detach()))
            if time.monotonic() >= deadline:
                complete, failure = False, "TIME_LIMIT"
                break
            objective.backward()
            costs["case_backwards"] += 1
            del output, terms, objective, raw
            if local_weight:
                del local, local_terms
        if complete and config.weight_decay:
            penalty = config.weight_decay*_regularizer(image, new, anchors)
            penalty.backward()
            costs["regularizer_backwards"] += 1
            record["regularization"] = float(penalty.detach())
            del penalty
        if not complete:
            optimizer.zero_grad(set_to_none=True)
            costs["incomplete_accumulations"] += 1
            costs["rejected_steps"] += 1
            record["status"] = failure
            return finish(failure, "partial_patient_accumulation")
        parameters = image+new
        try:
            norm = torch.nn.utils.clip_grad_norm_(parameters, config.gradient_clip, error_if_nonfinite=True)
            record["gradient_norm_before_clip"] = float(norm)
        except RuntimeError:
            optimizer.zero_grad(set_to_none=True)
            costs["rejected_steps"] += 1
            record["status"] = "NONFINITE_GRADIENT"
            return finish("NONFINITE_GRADIENT", "gradient_check")
        costs["optimizer_attempts"] += 1
        transaction = _optimizer_transaction(parameters, optimizer, deadline)
        record.update(transaction)
        costs["optimizer_executed"] += int(transaction["executed"])
        costs["optimizer_returned"] += int(transaction["returned"])
        optimizer.zero_grad(set_to_none=True)
        if transaction["status"] != "COMMITTED":
            costs["rejected_steps"] += 1
            return finish(transaction["status"], "optimizer_transaction")
        costs["committed_steps"] += 1
        report["phases"][phase]["committed"] += 1
    return finish("MAX_STEPS", "declared_schedule_complete")
