"""Constructed RNA-origin exclusion regressions; no model, scaler or optimizer fits.

The immutable v001 types are read-only dependencies. Every allowed path uses a
mocked, zero-model UNRESOLVED base artifact; this file never calls the old fitter.
"""
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, sentinel

import numpy as np
import torch

from virtualst.method_construction_20261016 import relative_moment_nuisance_v002 as safe
from virtualst.method_construction_20261016.h_only_arrangement_v001.contract import (
    HOnlySection, InputAncestry)
from virtualst.method_construction_20261016.h_only_arrangement_v001.utils import digest, plain
from virtualst.method_construction_20261016.relative_moment_v001.contract import RawMomentSection
from virtualst.method_construction_20261016.relative_moment_v001.nuisance import (
    FoldSpec, PairMarginArtifact, PredeterminedFoldPlan)


EVIDENCE = (Path(__file__).resolve().parents[2] / 'work' /
            'method_construction_20261016' / 'relative_moment_nuisance_v002' / 'tests')
COST_KEY = 'rna_physical_support_guard_seconds'


def image(key, supports=('native:0', 'native:1'), *, no_edges=False):
    """Count-free H wrappers intentionally have distinct view/input identities."""
    n = len(supports)
    return HOnlySection(support_ids=supports,
        native_xy=np.array([[0, i] for i in range(n)], dtype=np.int64),
        gene_ids=('G', 'H'), features=np.array([[1., float(i)] for i in range(n)]),
        edges=np.empty((0, 2), dtype=np.int64) if no_edges else np.array([[0, 1]]),
        feature_producer_id='invented-RNA-alias-regression', input_identity='H:' + key,
        source_group='fitA', section_id=key, assay='invented-native-assay')


def raw(context, rna_inputs, *, counts=None, edge_pairs=None):
    n = context.n_supports
    return RawMomentSection(context,
        np.array([[i + 1, i + 2] for i in range(n)]) if counts is None else counts,
        np.ones((n, 2), dtype=bool), context.edges if edge_pairs is None else edge_pairs,
        (InputAncestry(context.input_identity, 'fitA'),) +
        tuple(InputAncestry(v, 'fitA', modality='training_truth') for v in rna_inputs))


def fixture(*, shared_rna=False, disjoint_supports=False,
            kind='buffer_support_exclusion', third_buffer=False):
    a_supports = ('blockA:0', 'blockA:1') if disjoint_supports else ('native:0', 'native:1')
    b_supports = ('blockB:0', 'blockB:1') if disjoint_supports else ('native:0', 'native:1')
    a, b = image('score-view', a_supports), image('train-view', b_supports)
    if third_buffer:
        # The third H view has no scored edges, but its declared RNA buffer
        # aliases a training endpoint. It must still participate in the guard.
        a = image('score-view', ('score:0', 'score:1'))
        b = image('train-view', ('buffer:0', 'buffer:1'))
        c = image('buffer-view', ('buffer:0', 'unscored:1'), no_edges=True)
        records = (raw(a, ('RNA:score',)), raw(b, ('RNA:buffer',)), raw(c, ('RNA:buffer',)))
        excluded0, excluded1 = (('buffer-view', 'buffer:0'),), ()
    else:
        records = (raw(a, ('RNA:shared' if shared_rna else 'RNA:score',)),
                   raw(b, ('RNA:shared' if shared_rna else 'RNA:train',)))
        excluded0 = tuple((a.section_id, s) for s in a.support_ids)
        excluded1 = tuple((b.section_id, s) for s in b.support_ids)
    images = {r.section_id: r.image for r in records}
    fields = tuple((key, 'invented-independent:' + key) for key in images)
    statement = 'Invented declared origins; no independence or unknown-alias certification.'
    folds = (
        FoldSpec('fold0', ((a.section_id, 0),), ((b.section_id, 0),), kind,
                 fields if kind == 'independent_fields' else (), excluded0, statement),
        FoldSpec('fold1', ((b.section_id, 0),), ((a.section_id, 0),), kind,
                 fields if kind == 'independent_fields' else (), excluded1, statement))
    return records, PredeterminedFoldPlan(images, {k: v.edges for k, v in images.items()},
                                         folds, 'invented-fixed-H-ID-RNA-origin-test')


def unresolved_stub():
    return PairMarginArtifact('UNRESOLVED', {}, {},
        {'nuisance_fit_attempts': 0, 'nuisance_models': 0,
         'nuisance_optimizer_updates': 0, 'fit_seconds': 0., 'prediction_seconds': 0.,
         'fold_receipts': [{'status': 'NOT_STARTED', 'updates': 0}]},
        {'scientific_result': False, 'evidence_kind': 'constructed',
         'failure_reason': 'Invented no-fit stub; no learned margins or fallback.'})


class RNAOriginExclusionChecks(unittest.TestCase):
    def setUp(self):
        self.forbidden = []
        # Guard/roundtrip tests must not instantiate even a nuisance model or
        # learn a scaler. A mistaken path is an immediate test failure.
        for target in (
            'torch.optim.AdamW',
            'virtualst.method_construction_20261016.relative_moment_v001.nuisance.DirectionalPairNet',
            'virtualst.method_construction_20261016.relative_moment_v001.scaler.fit_feature_scaler',
            'virtualst.method_construction_20261016.h_only_arrangement_v001.scaler.fit_scaler'):
            patcher = patch(target, side_effect=AssertionError('Forbidden fit/model path: ' + target))
            mocked = patcher.start()
            self.forbidden.append(mocked)
            self.addCleanup(patcher.stop)

    def tearDown(self):
        for mocked in self.forbidden:
            mocked.assert_not_called()

    def reject_before_base(self, records, plan, error=ValueError):
        with patch.object(safe, '_base_fit_nuisance',
                          side_effect=AssertionError('Guard must reject before the base fitter')) as base:
            with self.assertRaises(error) as caught:
                safe.fit_nuisance_safe(records, plan, scaler=sentinel.unfitted_scaler,
                                       allowed_fit_sources=('fitA',), held_sources=('heldE',))
            base.assert_not_called()
        return caught.exception

    def accept_stub(self, records, plan, entry=None):
        original = unresolved_stub()
        with patch.object(safe, '_base_fit_nuisance', return_value=original) as base:
            result = (safe.fit_nuisance_safe if entry is None else entry)(
                records, plan, scaler=sentinel.unfitted_scaler,
                allowed_fit_sources=('fitA',), held_sources=('heldE',), options=sentinel.options)
            base.assert_called_once_with(tuple(records), plan, scaler=sentinel.unfitted_scaler,
                allowed_fit_sources=('fitA',), held_sources=('heldE',), options=sentinel.options,
                evidence_kind='constructed')
        self.assertIs(type(result), PairMarginArtifact)
        self.assertEqual(result.status, 'UNRESOLVED')
        self.assertFalse(result.models)
        self.assertFalse(result.margins)
        return original, result

    def test_old_H_plan_accepts_same_RNA_native_support_alias_but_safe_fit_rejects(self):
        records, plan = fixture(shared_rna=True)
        self.assertNotEqual(records[0].image.input_identity, records[1].image.input_identity)
        # Construction itself is the old acceptance reproducer, with no old fit.
        plan.validate_binding()
        self.assertEqual(set(plan.images), {'score-view', 'train-view'})
        error = self.reject_before_base(records, plan)
        self.assertIn('physical supports', str(error))
        receipt = error.receipt
        self.assertEqual(receipt['status'], 'REJECTED_BEFORE_BASE_FIT')
        self.assertEqual(receipt['record_count'], 2)
        self.assertEqual(receipt['plan_identity'], plan.identity)
        self.assertEqual(receipt['folds'][0]['train_score_overlap']['unique_physical_key_count'], 2)
        self.assertEqual(receipt['folds'][0]['train_buffer_overlap']['unique_physical_key_count'], 2)
        with self.assertRaises(TypeError):
            receipt['folds'][0]['train']['physical_key_hash'] = 'altered'

    def test_third_H_view_buffer_alias_rejects_even_without_scored_edges(self):
        records, plan = fixture(third_buffer=True)
        self.assertEqual(len(records[2].edge_pairs), 0)
        error = self.reject_before_base(records, plan)
        fold = error.receipt['folds'][0]
        self.assertEqual(fold['train_score_overlap']['unique_physical_key_count'], 0)
        self.assertEqual(fold['train_buffer_overlap']['unique_physical_key_count'], 1)
        self.assertEqual(fold['declared_buffer_support_ref_count'], 1)
        self.assertEqual(len(error.receipt['record_bindings']), 3)

    def test_same_RNA_file_disjoint_original_blocks_admitted_in_buffer_mode(self):
        records, plan = fixture(shared_rna=True, disjoint_supports=True)
        _, artifact = self.accept_stub(records, plan)
        receipt = artifact.fit_info[safe.GUARD_KEY]
        self.assertEqual(receipt['status'], 'PASSED_DECLARED_ORIGIN_EXCLUSION')
        for fold in receipt['folds']:
            self.assertEqual(fold['shared_train_score_RNA_input_count'], 1)
            self.assertEqual(fold['train_score_overlap']['unique_physical_key_count'], 0)
            self.assertEqual(fold['train_buffer_overlap']['unique_physical_key_count'], 0)
        self.assertEqual(plain(safe.validate_guard_receipt(receipt, records, plan)), plain(receipt))

    def test_ordinary_independent_fields_with_distinct_RNA_files_admitted(self):
        records, plan = fixture(kind='independent_fields')
        _, artifact = self.accept_stub(records, plan)
        for fold in artifact.fit_info[safe.GUARD_KEY]['folds']:
            self.assertEqual(fold['shared_train_score_RNA_input_count'], 0)
        self.assertIn('Unknown aliases', artifact.fit_info[safe.GUARD_KEY]['provenance_boundary'])

    def test_independent_fields_reject_shared_RNA_file_even_disjoint_native_supports(self):
        records, plan = fixture(shared_rna=True, disjoint_supports=True, kind='independent_fields')
        error = self.reject_before_base(records, plan)
        self.assertIn('cannot share an original RNA input', str(error))
        fold = error.receipt['folds'][0]
        self.assertEqual(fold['train_score_overlap']['unique_physical_key_count'], 0)
        self.assertEqual(fold['train_buffer_overlap']['unique_physical_key_count'], 0)
        self.assertEqual(fold['shared_train_score_RNA_input_count'], 1)

    def test_multiple_declared_RNA_inputs_conservatively_protect_every_native_support(self):
        records, plan = fixture()
        changed = (records[0], raw(records[1].image, ('RNA:train', 'RNA:score')))
        error = self.reject_before_base(changed, plan)
        self.assertEqual(error.receipt['folds'][0]['train']['unique_physical_key_count'], 4)
        self.assertEqual(error.receipt['folds'][0]['train_score_overlap']['unique_physical_key_count'], 2)

    def test_fit_alias_is_the_guarded_entry(self):
        self.assertIs(safe.fit_nuisance, safe.fit_nuisance_safe)
        records, plan = fixture(shared_rna=True)
        with patch.object(safe, '_base_fit_nuisance', side_effect=AssertionError('No base fit')) as base:
            with self.assertRaisesRegex(ValueError, 'physical supports'):
                safe.fit_nuisance(records, plan, scaler=sentinel.unfitted_scaler,
                                  allowed_fit_sources=('fitA',))
            base.assert_not_called()

    def test_exact_plan_and_raw_record_types_required_before_base(self):
        records, plan = fixture()
        self.reject_before_base(records, object(), TypeError)
        self.reject_before_base((object(), records[1]), plan, TypeError)
        self.reject_before_base((), plan, TypeError)

    def test_complete_original_record_bank_required_before_base(self):
        records, plan = fixture()
        for changed in (records[:1], records + (records[0],)):
            with self.subTest(size=len(changed)):
                self.reject_before_base(changed, plan)

    def test_changed_H_wrapper_rejects_before_base(self):
        records, plan = fixture()
        changed_image = replace(records[0].image, features=np.array([[2., 0.], [0., 2.]]))
        changed = (raw(changed_image, ('RNA:score',)), records[1])
        self.assertNotEqual(changed[0].image.identity, plan.images[changed[0].section_id].identity)
        error = self.reject_before_base(changed, plan)
        self.assertIn('H/edge binding', str(error))

    def test_changed_original_edge_orientation_rejects_before_base(self):
        records, plan = fixture()
        changed = (raw(records[0].image, ('RNA:score',), edge_pairs=np.array([[1, 0]])), records[1])
        error = self.reject_before_base(changed, plan)
        self.assertIn('H/edge binding', str(error))

    def test_mutated_record_binding_rejects_before_base(self):
        records, plan = fixture()
        object.__setattr__(records[0], 'counts', np.array([[8, 9], [9, 10]]))
        error = self.reject_before_base(records, plan)
        self.assertIn('replaced after binding', str(error))

    def test_mutated_H_binding_rejects_before_base(self):
        records, plan = fixture()
        object.__setattr__(records[0].image, 'input_identity', 'H:replacement')
        self.reject_before_base(records, plan)

    def test_mutated_plan_binding_rejects_before_base(self):
        records, plan = fixture()
        object.__setattr__(plan, 'policy_id', 'replaced-policy')
        self.reject_before_base(records, plan)

    def test_mutated_nested_fold_cannot_retain_stale_plan_identity(self):
        records, plan = fixture()
        object.__setattr__(plan.folds[0], 'independence_statement', 'Changed after H-only plan binding')
        self.reject_before_base(records, plan)

    def test_receipt_is_deeply_immutable_and_deterministically_revalidated(self):
        records, plan = fixture()
        receipt = safe.validate_rna_support_exclusion(records, plan)
        self.assertIsInstance(receipt, Mapping)
        for mapping, key in ((receipt, 'record_count'), (receipt['record_bindings'][0], 'record_identity'),
                             (receipt['folds'][0]['train'], 'physical_key_hash')):
            with self.subTest(key=key), self.assertRaises(TypeError):
                mapping[key] = 'modified'
        self.assertEqual(plain(receipt), plain(safe.validate_rna_support_exclusion(records, plan)))
        self.assertEqual(plain(receipt), plain(safe.validate_guard_receipt(receipt, records, plan)))

    def test_guard_receipt_binds_exact_plan_policy(self):
        records, plan = fixture()
        receipt = safe.validate_rna_support_exclusion(records, plan)
        changed_plan = PredeterminedFoldPlan(plan.images, plan.edge_pairs, plan.folds, 'other-fixed-policy')
        with self.assertRaisesRegex(ValueError, 'different plan/records/physical origins'):
            safe.validate_guard_receipt(receipt, records, changed_plan)

    def test_guard_receipt_binds_raw_counts_and_origin_ancestry(self):
        records, plan = fixture()
        receipt = safe.validate_rna_support_exclusion(records, plan)
        changed_count = raw(records[0].image, ('RNA:score',), counts=records[0].counts + 1)
        changed_origin = raw(records[0].image, ('RNA:different-original-input',))
        for first in (changed_count, changed_origin):
            with self.subTest(identity=first.identity):
                changed = (first, records[1])
                safe.validate_rna_support_exclusion(changed, plan)
                with self.assertRaisesRegex(ValueError, 'different plan/records/physical origins'):
                    safe.validate_guard_receipt(receipt, changed, plan)

    def test_guard_receipt_rejects_unsealed_or_resealed_tampered_bindings(self):
        records, plan = fixture()
        receipt = safe.validate_rna_support_exclusion(records, plan)
        with self.assertRaises(TypeError):
            safe.validate_guard_receipt(None, records, plan)
        for reseal in (False, True):
            with self.subTest(reseal=reseal):
                changed = plain(receipt)
                changed['folds'][0]['train']['physical_key_hash'] = '0' * 64
                if reseal:
                    changed.pop('identity')
                    changed['identity'] = digest(changed)
                with self.assertRaises(ValueError):
                    safe.validate_guard_receipt(changed, records, plan)

    def test_UNRESOLVED_artifact_roundtrip_preserves_guard_costs_and_original_artifact(self):
        records, plan = fixture(shared_rna=True, disjoint_supports=True)
        original, result = self.accept_stub(records, plan)
        self.assertIsNot(original, result)
        self.assertNotIn(safe.GUARD_KEY, original.fit_info)
        self.assertNotIn(COST_KEY, original.cost)
        self.assertEqual(plain(original.fit_info), {k: v for k, v in plain(result.fit_info).items()
                                                 if k != safe.GUARD_KEY})
        self.assertEqual(plain(original.cost), {k: v for k, v in plain(result.cost).items() if k != COST_KEY})
        self.assertTrue(np.isfinite(result.cost[COST_KEY]))
        self.assertGreaterEqual(result.cost[COST_KEY], 0.)
        for key in ('nuisance_fit_attempts', 'nuisance_models', 'nuisance_optimizer_updates'):
            self.assertEqual(result.cost[key], 0)
        EVIDENCE.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix='UNRESOLVED_roundtrip_', dir=EVIDENCE)) / 'artifact'
        result.save(directory)
        loaded = PairMarginArtifact.load(directory)
        self.assertEqual(loaded.status, 'UNRESOLVED')
        self.assertFalse(loaded.models)
        self.assertFalse(loaded.margins)
        self.assertEqual(plain(loaded.cost), plain(result.cost))
        self.assertEqual(plain(loaded.fit_info), plain(result.fit_info))
        receipt = loaded.fit_info[safe.GUARD_KEY]
        self.assertEqual(plain(safe.validate_guard_receipt(receipt, records, plan)), plain(receipt))
        with self.assertRaises(TypeError):
            receipt['record_count'] = 900

    def test_actual_evidence_rejected_without_guard_or_base(self):
        records, plan = fixture()
        with patch.object(safe, 'validate_rna_support_exclusion',
                          side_effect=AssertionError('Constructed-only check must precede guard')) as guard:
            with patch.object(safe, '_base_fit_nuisance', side_effect=AssertionError('No actual fit')) as base:
                with self.assertRaisesRegex(ValueError, 'constructed-only'):
                    safe.fit_nuisance_safe(records, plan, scaler=sentinel.unfitted_scaler,
                                          allowed_fit_sources=('fitA',), evidence_kind='actual')
                guard.assert_not_called()
                base.assert_not_called()


if __name__ == '__main__':
    unittest.main()
