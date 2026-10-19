"""Frozen B-only joint-operator sensitivity scenarios with full B ancestry."""
from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
import json
import math
import time

import numpy as np
import torch

from virtualst.native_query_v001.encoder import _digest as _input_digest
from .contracts import (NativeHOnlyBatch, NativeTrainingCase, OPERATOR_ID,
    array_identity, checked_ids, checked_sha, clean_metadata, deadline_check, identity, owned_array)
from .model import _model_check


class JointScenarioBank:
    """Owned fitting-only codes[S,O,G,R]; operator IDs never denote patients."""
    def __init__(self, codes, available, scenario_ids, operator_ids, gene_ids,
                 model_identity, canonical_identity, training_patient_ids, metadata):
        self.scenario_ids = checked_ids(scenario_ids, "joint scenario IDs")
        self.operator_ids = checked_ids(operator_ids, "joint operator IDs") if operator_ids else ()
        self.training_patient_ids = checked_ids(training_patient_ids, "original B patients")
        self.gene_ids = checked_ids(gene_ids, "joint scenario genes")
        s, o, g = len(self.scenario_ids), len(self.operator_ids), len(self.gene_ids)
        self._codes = owned_array(codes, ndim=4)
        self._available = owned_array(available, dtype=np.bool_, shape=(s, o, g))
        if (self.scenario_ids[0] != "canonical" or self.operator_ids not in ((), (OPERATOR_ID,))
                or self._codes.shape[:3] != (s, o, g) or not 1 <= self._codes.shape[3] <= 4096
                or np.any(self._codes[~self._available] != 0)):
            raise ValueError("Canonical one-operator/empty-direct scenario axes and exact zero unavailable codes required")
        self.model_identity, self.canonical_identity = checked_sha(model_identity), checked_sha(canonical_identity)
        self._metadata_json = json.dumps(clean_metadata(metadata), sort_keys=True)
        self._identity = self._compute_identity()

    @property
    def codes(self): return self._codes.copy()
    @property
    def available(self): return self._available.copy()
    @property
    def metadata(self): return json.loads(self._metadata_json)
    @property
    def identity(self):
        self.validate(); return self._identity

    def _compute_identity(self):
        return identity(dict(scenario_ids=self.scenario_ids, operator_ids=self.operator_ids,
            training_patient_ids=self.training_patient_ids, gene_ids=self.gene_ids,
            model_identity=self.model_identity, canonical_identity=self.canonical_identity,
            metadata=self.metadata, codes=array_identity(self._codes), available=array_identity(self._available)))

    def validate(self):
        if self._identity != self._compute_identity(): raise ValueError("Joint scenario bank was mutated")
        return self


def _array_sha(value):
    return sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _check_B_images(model, images, caches=None):
    """Exact original five-input ancestry; cache hashes are independently bound."""
    images = tuple(images)
    if any(not isinstance(batch, NativeHOnlyBatch) for batch in images):
        raise TypeError("Only original B NativeHOnlyBatch inputs required")
    records = {row["case_id"]: row for row in model.preprocessing.metadata["training_cases"]}
    if (len(images) != len(records) or {batch.case_id for batch in images} != set(records)
            or len({batch.case_id for batch in images}) != len(images)):
        raise ValueError("Exact original B image case inventory required")
    if caches is not None and not isinstance(caches, Mapping):
        raise TypeError("B prefix caches must be a case_id mapping")
    for batch in images:
        record = records[batch.case_id]
        if (batch.patient_id != record["patient_id"] or list(batch.support_ids) != record["support_ids"]
                or batch.input_recipe_id != model.input_recipe_id
                or batch.geometry_feature_names != model.geometry_feature_names):
            raise ValueError("Original B patient/support/recipe ancestry changed")
        cache = None if caches is None else caches.get(batch.case_id)
        if cache is not None:
            model.encoder._validate_cache(batch, cache)
            hashes = cache.metadata["input_sha256"]
        else:
            batch.validate()
            hashes = {name: _input_digest(getattr(batch, name)) for name in
                      ("local_views", "context_views", "native_weights", "token_positions", "geometry")}
        if hashes != record["image_sha256"]: raise ValueError("Original B image/geometry ancestry changed")
    return tuple(sorted(images, key=lambda batch: (batch.patient_id, batch.case_id)))


def _check_B_cases(model, cases, caches=None):
    cases = tuple(cases)
    if not cases or any(not isinstance(case, NativeTrainingCase) for case in cases):
        raise TypeError("Nonempty exact original B training cases required")
    _check_B_images(model, [case.image for case in cases], caches)
    records = {row["case_id"]: row for row in model.preprocessing.metadata["training_cases"]}
    for case in cases:
        case.validate(); record = records[case.case_id]
        if (list(case.gene_ids) != record["gene_ids"] or _array_sha(case.counts) != record["counts_sha256"]
                or _array_sha(case.observed) != record["observed_sha256"]):
            raise ValueError("Original full-assay B count/mask ancestry changed")
    return tuple(sorted(cases, key=lambda case: (case.patient_id, case.case_id)))


def compile_joint_scenarios(model, B_cases, block_manifest, *, caches=None, deadline=math.inf):
    """Every deletion recomputes observed moments and the ONE global joint code.

    Trained theta and original B training ancestry remain present. This is a
    fixed-theta deterministic sensitivity bank, never an OOF/sample variance bank.
    """
    from .moments import compile_contrast_moments
    from .operator import solve_joint
    from .training import compile_joint_codes
    started = time.monotonic(); deadline_check(deadline)
    state = _model_check(model); versions = model._versions()
    cases = _check_B_cases(model, B_cases, caches)
    if type(block_manifest) is not dict or set(block_manifest) != {case.case_id for case in cases}:
        raise ValueError("Predeclared block manifest must map exactly all B case IDs")
    manifest = {}
    for case in cases:
        labels = block_manifest[case.case_id]
        if (type(labels) not in (list, tuple) or len(labels) != case.image.n_supports
                or any(type(label) is not str or not label or len(label) > 512 for label in labels)):
            raise ValueError("Nonempty predeclared geometric block IDs must align original supports")
        manifest[case.case_id] = list(labels)
    # Reproduce the same canonical arithmetic before exposing a calibration bank.
    # A mismatch cannot replace the previously installed complete dictionary.
    canonical_before = dict(model.costs)
    try:
        replay = compile_joint_codes(model, cases, model.preprocessing, caches, deadline=deadline)
        if replay.identity != state.identity:
            raise ValueError("Canonical joint dictionary replay differs from installed state")
    except BaseException:
        model.install_codes(state)
        raise
    canonical, available = state.codes.numpy(), state.available.numpy()
    codes, availability, scenario_ids = [canonical], [available], ["canonical"]
    costs = dict(original_ancestry_cases=len(cases), deletion_compilations=0, canonical_recompilations=1,
        ancestry_count_mask_bytes=sum(case.counts.numel() * case.counts.element_size()
            + case.observed.numel() * case.observed.element_size() for case in cases),
        ancestry_image_hash_bytes=sum(sum(getattr(case.image, name).numel() * getattr(case.image, name).element_size()
            for name in ("local_views", "context_views", "native_weights", "token_positions", "geometry"))
            for case in cases if caches is None or caches.get(case.case_id) is None))
    for key, amount in model.costs.items():
        if type(amount) in (int, float) and amount != canonical_before.get(key, 0):
            costs["canonical_" + key] = amount - canonical_before.get(key, 0)
    scenarios = []
    with torch.no_grad():
        if state.operator_ids:
            for patient in state.training_patient_ids:
                own = [case for case in cases if case.patient_id == patient]
                blocks = sorted({block for case in own for block in manifest[case.case_id]})
                for block in blocks:
                    deadline_check(deadline)
                    excluded = {case.case_id: tuple(support for support, label in
                        zip(case.image.support_ids, manifest[case.case_id]) if label == block) for case in own}
                    excluded = {key: value for key, value in excluded.items() if value}
                    moments = compile_contrast_moments(model, cases, model.preprocessing, caches,
                        deadline=deadline, excluded_supports=excluded)
                    if moments.patient_ids != state.training_patient_ids:
                        raise ValueError("Deletion must retain complete original B patient denominator")
                    solved = solve_joint(moments, state.training_patient_ids, config=model.config, deadline=deadline)
                    beta = solved.beta.to(device=model.encoder.compute_device)
                    value = model.codes_from_beta(beta).detach().cpu().numpy().copy()
                    valid = moments.available.any(dim=0).numpy()[None, :]
                    if np.any(value[~valid] != 0):
                        raise ValueError("Completely unavailable joint response must have exact null code")
                    codes.append(value); availability.append(valid)
                    scenario_ids.append("delete:" + identity(dict(patient_id=patient, block_id=block)))
                    record = dict(patient_id=patient, block_id=block,
                        excluded_supports={key: list(value) for key, value in excluded.items()},
                        moments_identity=moments.identity, solve_identity=solved.identity,
                        moments_costs=moments.costs, solve_costs=solved.costs)
                    scenarios.append(record); costs["deletion_compilations"] += 1
                    for prefix, counters in (("moment_", moments.costs), ("solve_", solved.costs)):
                        for key, amount in counters.items():
                            if type(amount) in (int, float): costs[prefix + key] = costs.get(prefix + key, 0) + amount
    deadline_check(deadline)
    if versions != model._versions() or model.compiled_state.identity != state.identity:
        raise ValueError("Joint model/dictionary/flags changed during deletion compilation")
    costs["seconds"] = time.monotonic() - started
    for key, value in costs.items(): model._charge("joint_scenarios_" + key, value)
    return JointScenarioBank(np.stack(codes), np.stack(availability), scenario_ids,
        state.operator_ids, state.gene_ids, state.model_identity, state.identity, state.training_patient_ids,
        dict(schema="virtualst.native_joint_operator.scenarios.v001", dictionary_identity=state.identity,
            B_patient_ids=list(state.training_patient_ids), B_case_ids=[case.case_id for case in cases],
            block_manifest=manifest, scenarios=scenarios,
            interpretation="fixed-theta joint sensitivity; all original B theta ancestry and fixed patient denominator retained",
            centering="fresh remaining observed set; first observed anchor then mean offsets", costs=costs))
