"""Training-only immutable native targets. No query, encoder or fitting on import.

Raw scene counts and masks remain authoritative. Public target access returns an
owned copy; identity checks bind complete raw bytes, observation identities and Z.
This cooperative API does not defend against hostile private-state replacement.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from collections.abc import Mapping

import torch
from torch import Tensor


def _file_source_pin():
    raw=Path(__file__).read_bytes()
    return {'native_image_learning/training_targets.py':dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())}


_IMPORTED_SOURCE_PINS=_file_source_pin()


def target_execution_source_pins():
    if _IMPORTED_SOURCE_PINS!=_file_source_pin():
        raise ValueError('loaded frozen-target implementation differs from current source')
    return copy.deepcopy(_IMPORTED_SOURCE_PINS)


def _json(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def _tensor_sha(value):
    x = value.detach().cpu().contiguous()
    digest = hashlib.sha256(str((str(x.dtype), tuple(x.shape))).encode())
    digest.update(x.numpy().tobytes())
    return digest.hexdigest()


def _scene_record(scene):
    scene.validate()
    # NativeContextTrainingScene retains its original integer-valued assay data;
    # construction never replaces scene.counts with floating surrogate counts.
    return dict(scene_id=scene.evidence.identity.scene_id, group_id=scene.group_id,
                gene_ids=list(scene.gene_ids), native_ids=list(scene.native_ids),
                device=str(scene.counts.device),
                observation_contract=scene.observation_contract.to_dict(),
                evidence_identity=repr(scene.evidence.identity),
                counts_sha256=_tensor_sha(scene.counts),
                observed_sha256=_tensor_sha(scene.observed))


class FrozenTrainingTargets:
    """One fitting-scope binding, fixed real Z and unchanged raw endpoint.

    ``targets_by_scene_id`` must cover exactly the supplied ordered scenes.
    ``target`` slices GENES, retains the original row order/device, and returns
    detached float64 values. Missing observations retain false masks/zero storage.
    Metadata is JSON-only and contains no teacher parameters or target arrays.
    """
    is_raw = False

    def __init__(self, scenes, targets_by_scene_id: Mapping, *, metadata):
        execution_pins=target_execution_source_pins()
        scenes = tuple(scenes)
        if not scenes:
            raise ValueError("nonempty exact target fitting scope required")
        records = [_scene_record(scene) for scene in scenes]
        meta = _json(metadata)
        target_space = meta.get('target_space', 'nonnegative_surrogate')
        if target_space not in ('original_raw_counts', 'nonnegative_surrogate', 'signed_surrogate'):
            raise ValueError('explicit supported target space required')
        if target_space == 'original_raw_counts' and not self.is_raw:
            raise ValueError('raw target identity requires the raw provider')
        ids = [record['scene_id'] for record in records]
        if len(set(ids)) != len(ids) or set(targets_by_scene_id) != set(ids):
            raise ValueError("targets must exactly cover unique fitting scenes")
        if any(scene.gene_ids != scenes[0].gene_ids for scene in scenes):
            raise ValueError("one ordered gene panel required")
        self._records = dict(zip(ids, records))
        self._order = tuple(ids)
        self._targets = {}
        self._target_hashes = {}
        for scene, key in zip(scenes, ids):
            value = targets_by_scene_id[key]
            if not isinstance(value, Tensor) or value.requires_grad or value.shape != scene.counts.shape:
                raise ValueError("fixed full native target tensor required")
            with torch.inference_mode(False):
                value = value.detach().to(device=scene.counts.device, dtype=torch.float64).clone()
            if not bool(torch.isfinite(value).all()) or (target_space != 'signed_surrogate' and bool((value < 0).any())):
                raise ValueError("target is nonfinite or violates its explicit signed/nonnegative space")
            if bool((value[~scene.observed] != 0).any()):
                raise ValueError("missing target entries cannot become observations")
            self._targets[key] = value
            self._target_hashes[key] = _tensor_sha(value)
        compact_records = []
        for record in records:
            compact = {key: copy.deepcopy(value) for key, value in record.items()
                       if key not in ('gene_ids', 'native_ids')}
            for name in ('gene_ids', 'native_ids'):
                compact[name + '_sha256'] = hashlib.sha256(json.dumps(record[name]).encode()).hexdigest()
                compact[name + '_count'] = len(record[name])
            compact_records.append(compact)
        self._receipt = dict(schema='native.training_targets.v1', kind='frozen_Z', target_space=target_space,
                            endpoint='original_Y', training_target='fixed_Z',provider_execution_source_pins=execution_pins,
                            scenes=compact_records, target_sha256=self._target_hashes.copy(), metadata=meta)
        self._identity = hashlib.sha256(json.dumps(self._receipt, sort_keys=True).encode()).hexdigest()

    def _validate_scene(self, scene):
        key = scene.evidence.identity.scene_id
        if key not in self._records or _scene_record(scene) != self._records[key]:
            raise ValueError("raw target, mask or fitting scene identity changed")
        if _tensor_sha(self._targets[key]) != self._target_hashes[key]:
            raise ValueError("frozen training targets changed")
        return key

    def validate(self, scenes):
        scenes = tuple(scenes)
        if tuple(scene.evidence.identity.scene_id for scene in scenes) != self._order:
            raise ValueError("training provider belongs to a different ordered fitting scope")
        for scene in scenes:
            self._validate_scene(scene)
        return self.identity()

    def target(self, scene, first=0, last=None):
        key = self._validate_scene(scene)
        n = len(scene.gene_ids)
        last = n if last is None else last
        if type(first) is not int or type(last) is not int or not 0 <= first <= last <= n:
            raise ValueError("ordered gene slice required")
        return self._targets[key][:, first:last].detach().clone()

    def identity(self):
        return dict(schema='native.training_target_identity.v1', sha256=self._identity,
                    is_raw=self.is_raw)

    def provenance(self):
        return dict(copy.deepcopy(self._receipt), identity=self.identity())

    def training_receipts(self):
        """Detailed training-only trials; never part of the saved H predictor."""
        return copy.deepcopy(getattr(self, '_teacher_fit_receipts', []))


class RawTrainingTargets(FrozenTrainingTargets):
    """Exact alpha0 branch: no teacher/config/features are consulted.

    Student consumers use is_raw to retain their original count initializer and
    arithmetic. Public floating targets are copies, never scene replacements.
    """
    is_raw = True

    def __init__(self, scenes):
        scenes = tuple(scenes)
        super().__init__(scenes, {scene.evidence.identity.scene_id: scene.counts for scene in scenes},
                         metadata=dict(alpha=0., teacher_fits=0, teacher_work=0, target_space='original_raw_counts'))
        self._receipt.update(kind='raw_native_counts', training_target='original_Y')
        self._identity = hashlib.sha256(json.dumps(self._receipt, sort_keys=True).encode()).hexdigest()
