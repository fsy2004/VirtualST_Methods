"""H/ID exclusions and raw weighted CE; optimizer check is explicitly separate.

``run_constructed_check(directory)`` performs exactly two forty-update fits once
and persists their full cost. The ordinary unittest suite performs zero fits.
"""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from virtualst.method_construction_20261016.h_only_arrangement_v001.contract import HOnlySection, InputAncestry
from virtualst.method_construction_20261016.h_only_arrangement_v001.utils import plain
from virtualst.method_construction_20261016.relative_moment_v001.contract import RawMomentSection
from virtualst.method_construction_20261016.relative_moment_v001.scaler import fit_feature_scaler
from virtualst.method_construction_20261016.relative_moment_v001.nuisance import (
    FoldSpec, PredeterminedFoldPlan, CrossfitOptions, DirectionalPairNet,
    PairMarginArtifact, fit_nuisance, raw_margin_ce)


def fixture():
    images, records = {}, []
    for index, key in enumerate(('fieldA', 'fieldB', 'fieldC', 'fieldD')):
        image = HOnlySection(support_ids=('i', 'j'), native_xy=np.array([[0, 0], [0, 1]]),
            gene_ids=('G', 'H'), features=np.array([[1., 0.], [0., 1.]]), edges=np.array([[0, 1]]),
            feature_producer_id='invented-independent-field-roles', input_identity='H:' + key,
            source_group='fitA', section_id=key, assay='invented-native-assay')
        images[key] = image
        ancestry = (InputAncestry(image.input_identity, 'fitA'),
            InputAncestry('RNA:' + key, 'fitA', modality='training_truth'))
        counts = np.array([[9, 1], [10, 10]]) if index % 2 == 0 else np.array([[1, 9], [1, 1]])
        records.append(RawMomentSection(image, counts, np.ones((2, 2), dtype=bool), image.edges, ancestry))
    fields = tuple((key, 'independent-invented:' + key) for key in images)
    refs = tuple((key, 0) for key in images)
    statement = ('Constructed independent molecular fields with one shared conditional pair law; '
                 'independence is a declared synthetic input assumption, not inferred from graph buffers.')
    folds = (FoldSpec('fold0', refs[:2], refs[2:], independent_field_ids=fields, independence_statement=statement),
             FoldSpec('fold1', refs[2:], refs[:2], independent_field_ids=fields, independence_statement=statement))
    plan = PredeterminedFoldPlan(images, {key: value.edges for key, value in images.items()}, folds,
                                'fixed_H_ID_independent_fields_2folds')
    scaler = fit_feature_scaler(images.values(), allowed_fit_sources=('fitA',), held_sources=('heldE',))
    return tuple(records), plan, scaler


def _restore(snapshot):
    model = DirectionalPairNet(**plain(snapshot['architecture']))
    model.load_state_dict({key: torch.tensor(np.array(value), dtype=torch.float64)
                           for key, value in snapshot['state'].items()}, strict=True)
    return model


def run_constructed_check(directory):
    """One finite raw-learning receipt; no association fit and no tuning."""
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=False)
    records, plan, scaler = fixture()
    artifact = fit_nuisance(records, plan, scaler=scaler, allowed_fit_sources=('fitA',),
        held_sources=('heldE',), options=CrossfitOptions(max_steps=40, max_seconds=30.,
                                                     lr=.02, penalty=.0001, width=8, seed=20261017))
    artifact.save(directory / 'separate_nuisance_artifact')
    loaded = PairMarginArtifact.load(directory / 'separate_nuisance_artifact')
    comparison = []
    for record in records:
        margin = artifact.margins.get(record.section_id)
        comparison.append({'section_id': record.section_id,
            'row': None if margin is None else margin.row.tolist(),
            'column': None if margin is None else margin.column.tolist(),
            'independent_raw_pair_margin_target': [182/220, 38/220],
            'incorrect_mean_of_realized_endpoint_fractions': [.5, .5],
            'column_target': [.5, .5],
            'scored_truth_excluded': margin is not None and not any(a.modality == 'training_truth'
                and a.input_id == 'RNA:' + record.section_id for a in margin.input_ancestry)})
    roundtrip_exact = True
    for key, snapshot in artifact.models.items():
        first, second = _restore(snapshot), _restore(loaded.models[key])
        x, y = torch.tensor([[.1] * scaler.descriptor_dim], dtype=torch.float64), torch.tensor([[.2] * scaler.descriptor_dim], dtype=torch.float64)
        roundtrip_exact = roundtrip_exact and torch.equal(first(x, y), second(x, y))
    rows = np.array([value['row'][0] for value in comparison]) if artifact.margins else np.full((4, 2), np.nan)
    checks = {'resolved': artifact.status == 'RESOLVED', 'exact_two_fits': artifact.cost['nuisance_models'] == 2,
        'exact_80_updates': artifact.cost['nuisance_optimizer_updates'] == 80,
        'raw_mass_margin_recovered_within_fixed_point12': bool(np.max(abs(rows[:, 0] - 182/220)) < .12),
        'directionality_retained': bool(np.max(abs(np.array([v['column'][0] for v in comparison])[:, 0] - .5)) < .12) if artifact.margins else False,
        'both_objectives_decreased': all(v['final_objective'] < v['initial_objective'] for v in artifact.cost['fold_receipts']) if artifact.status == 'RESOLVED' else False,
        'scored_truth_excluded': all(v['scored_truth_excluded'] for v in comparison),
        'genuine_model_roundtrip_exact': roundtrip_exact,
        'margins_roundtrip_exact': all(loaded.margins[k].identity == v.identity for k, v in artifact.margins.items())}
    receipt = {'schema': 'relative_raw_nuisance_constructed_check.v1', 'scientific_result': False,
        'association_fits': 0, 'status': artifact.status, 'checks': checks, 'cost': plain(artifact.cost),
        'comparison': comparison, 'plan_identity': plan.identity, 'scaler_identity': scaler.identity,
        'fixed_fixture': 'Four invented independent fields, two pairs of unequal count totals; shared role H, two folds, forty updates each.',
        'limits': 'Computational estimator behavior only; no measured replication, nuisance consistency or scientific efficacy claim.'}
    (directory / 'result.json').write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False), encoding='utf-8')
    return receipt


class PairMarginNuisanceChecks(unittest.TestCase):
    def test_raw_ce_gradient_is_Tq_minus_raw_directional_targets_and_keeps_zero(self):
        logits = torch.tensor([[.2, -.2], [2., -2.]], dtype=torch.float64, requires_grad=True)
        reverse = torch.tensor([[-.1, .1], [1., -1.]], dtype=torch.float64, requires_grad=True)
        row = torch.tensor([[180., 20.], [0., 0.]], dtype=torch.float64)
        col = torch.tensor([[100., 100.], [0., 0.]], dtype=torch.float64)
        weights = torch.tensor([.25, .75], dtype=torch.float64)
        loss = raw_margin_ce(logits, reverse, row, col, weights); loss.backward()
        np.testing.assert_allclose(logits.grad.numpy(), (.25 * (200 * torch.softmax(logits[0], -1) - row[0])).detach().numpy()[None].repeat(2, 0) * [[1], [0]])
        np.testing.assert_allclose(reverse.grad[0].numpy(), (.25 * (200 * torch.softmax(reverse[0], -1) - col[0])).detach().numpy())
        np.testing.assert_array_equal(logits.grad[1].numpy(), [0., 0.])
        normalized = -(row[0] / row[0].sum() * torch.log_softmax(logits[0], -1)).sum()
        self.assertGreater(float(loss.detach()), 100 * float(normalized.detach()) * .25)

    def test_plan_is_H_only_complete_and_excludes_alias_fields_supports_buffers(self):
        records, plan, _ = fixture()
        self.assertEqual(sum(len(f.score_refs) for f in plan.folds), 4)
        with self.assertRaises(TypeError):
            PredeterminedFoldPlan({r.section_id: r for r in records}, plan.edge_pairs, plan.folds, 'RNA-forbidden')
        first = plan.folds[0]
        bad = replace(first, independent_field_ids=tuple((key, 'one-shared-field') for key in plan.images))
        with self.assertRaises(ValueError):
            PredeterminedFoldPlan(plan.images, plan.edge_pairs, (bad, plan.folds[1]), 'alias-field')
        bad = replace(first, excluded_support_ids=(('fieldC', 'i'),))
        with self.assertRaises(ValueError):
            PredeterminedFoldPlan(plan.images, plan.edge_pairs, (bad, plan.folds[1]), 'buffer-overlap')
        with self.assertRaises(ValueError):
            PredeterminedFoldPlan(plan.images, plan.edge_pairs, (first,), 'dropped-scored-edges')
        with self.assertRaises(ValueError):
            replace(first, independence_kind='buffer_support_exclusion', independence_statement='')

    def test_shared_support_overlap_rejected_even_under_explicit_mixing_statement(self):
        records, _, _ = fixture(); base = records[0].image
        context = replace(base, support_ids=('a', 'b', 'c'), native_xy=np.array([[0, 0], [0, 1], [0, 2]]),
            features=np.array([[1., 0.], [0., 1.], [1., 1.]]), edges=np.array([[0, 1], [1, 2]]))
        folds = (FoldSpec('a', (('fieldA', 0),), (('fieldA', 1),), independence_kind='buffer_support_exclusion',
                         independence_statement='Declared finite mixing assumption, without an independence claim.'),
                 FoldSpec('b', (('fieldA', 1),), (('fieldA', 0),), independence_kind='buffer_support_exclusion',
                         independence_statement='Declared finite mixing assumption, without an independence claim.'))
        with self.assertRaises(ValueError):
            PredeterminedFoldPlan({'fieldA': context}, {'fieldA': context.edges}, folds, 'shared-endpoint')

    def test_raw_missing_and_zero_information_leave_unresolved_without_fit(self):
        records, plan, scaler = fixture()
        variants = []
        zero = tuple(replace(r, counts=np.zeros_like(r.counts)) for r in records)
        variants.append(zero)
        counts = records[0].counts.copy(); mask = records[0].observed.copy(); counts[0, 0] = np.nan; mask[0, 0] = False
        variants.append((replace(records[0], counts=counts, observed=mask),) + records[1:])
        for changed in variants:
            artifact = fit_nuisance(changed, plan, scaler=scaler, allowed_fit_sources=('fitA',), held_sources=('heldE',))
            self.assertEqual(artifact.status, 'UNRESOLVED'); self.assertFalse(artifact.margins)
            self.assertEqual(artifact.cost['nuisance_models'], 0)
            self.assertEqual(artifact.cost['nuisance_optimizer_updates'], 0)

    def test_empty_complement_keeps_population_and_alias_RNA_fails_before_fit(self):
        records, plan, scaler = fixture()
        refs = tuple((r.section_id, 0) for r in records)
        fold = FoldSpec('empty', refs, (), independent_field_ids=tuple((r.section_id, r.section_id) for r in records),
                        independence_statement='Declared independent invented fields; no complementary information.')
        empty = PredeterminedFoldPlan(plan.images, plan.edge_pairs, (fold,), 'empty-complement')
        artifact = fit_nuisance(records, empty, scaler=scaler, allowed_fit_sources=('fitA',), held_sources=('heldE',))
        self.assertEqual(artifact.cost['nuisance_fit_attempts'], 0); self.assertFalse(artifact.margins)
        aliased = tuple(replace(r, input_ancestry=(r.input_ancestry[0],
            InputAncestry('same-RNA-input', 'fitA', modality='training_truth'))) for r in records)
        with self.assertRaises(ValueError):
            fit_nuisance(aliased, plan, scaler=scaler, allowed_fit_sources=('fitA',), held_sources=('heldE',))

    def test_source_boundary_scaler_and_fixed_caps(self):
        records, plan, scaler = fixture()
        with self.assertRaises(ValueError):
            fit_nuisance(records, plan, scaler=scaler, allowed_fit_sources=('fitA',), held_sources=('fitA',))
        for changes in ({'max_steps': 41}, {'max_seconds': np.inf}, {'max_seconds': 31}, {'lr': 0}, {'width': 0}):
            with self.assertRaises(ValueError):
                CrossfitOptions(**changes)
        # A same-source scaler fitted to a different H set is still forbidden.
        other = fit_feature_scaler([records[0].image], allowed_fit_sources=('fitA',), held_sources=('heldE',))
        with self.assertRaises(ValueError):
            fit_nuisance(records, plan, scaler=other, allowed_fit_sources=('fitA',), held_sources=('heldE',))

    def test_unresolved_separate_artifact_roundtrip_and_non_deployment_schema(self):
        artifact = PairMarginArtifact('UNRESOLVED', {}, {}, {'nuisance_optimizer_updates': 0}, {'failure': 'invented missing information'})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'nuisance'; artifact.save(path); loaded = PairMarginArtifact.load(path)
            self.assertEqual(loaded.status, 'UNRESOLVED'); self.assertFalse(loaded.margins)
            metadata = json.loads((path / 'nuisance.json').read_text())
            self.assertEqual(metadata['schema'], 'relative_separate_nuisance_artifact.v1')
            self.assertNotIn('deployment', metadata)


if __name__ == '__main__':
    unittest.main()
