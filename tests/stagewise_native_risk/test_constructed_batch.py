"""One finite constructed contract batch; no scientific efficacy assertion.

Run only after source writers freeze, with canonical src on PYTHONPATH:
python -m unittest discover -s tests/stagewise_native_risk -v
"""
import dataclasses
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import virtualst.stagewise_native_risk as snr


@contextmanager
def retained_directory(**kwargs):
    """Retain small generated evidence; never permanently delete workspace files."""
    yield tempfile.mkdtemp(**kwargs)


def tiny_batch():
    # Four groups; the last gene exists only in group d, so its excluded fold
    # must not borrow all-F panel knowledge. Each group has two slides/rows.
    x = np.array([[-3., 1.], [-2., 0.], [-1., 1.], [0., 0.],
                  [1., 1.], [2., 0.], [8., 1.], [10., 0.]])
    y = np.column_stack([np.arange(8.) % 3, np.ones(8), np.full(8, np.nan)])
    y[-2:, 2] = [0., 2.]
    mask = np.isfinite(y)
    rows = tuple('row%d' % i for i in range(8))
    features = snr.FixedFeatures(x, ('image', 'context'), base(), rows)
    return snr.NativeBatch(features, y, mask, np.repeat(['a', 'b', 'c', 'd'], 2),
                           ('g0', 'g1', 'd_only'), rows)


def config(**changes):
    values = dict(hidden=3, baseline_steps=2, expert_steps=2, checkpoint_every=1,
                  learning_rate=.01, beta=.5, eta=.1, ridge=0., epsilon=1e-6,
                  kmax=2, seed=712, row_block=2)
    values.update(changes)
    return snr.Config(**values)


def base():
    return snr.BaseReference('constructed:no-foundation-weights', 'fixed-two-features',
                             'fixed-context', 'one-row-one-native-support')


class ConstructedBatch(unittest.TestCase):
    def test_observed_only_mask_zero_and_group_denominator(self):
        y = np.array([[0., np.nan], [2., 4.], [6., np.nan]])
        m = np.array([[1., np.nan], [1., 2.], [3., np.nan]])
        mask = np.isfinite(y)
        groups = np.array(['same-group', 'same-group', 'other'])
        expected_w = np.array([[1/6, 0.], [1/6, 1/6], [.5, 0.]])
        np.testing.assert_allclose(snr.observed_weights(y, mask, groups), expected_w)
        self.assertAlmostEqual(snr.raw_risk(y, m, mask, groups), 2.75)
        changed = y.copy(); changed[0, 0] = 1.
        self.assertLess(snr.raw_risk(changed, m, mask, groups), 2.75)

    def test_scalar_line_edge_cases_and_actual_order_not_q(self):
        y = np.array([[2.], [2.]])
        m = np.ones_like(y); mask = np.ones_like(y, bool); groups = ['a', 'b']
        for h, ridge in [(m, 0.), (m, 2.), (np.zeros_like(m), 0.)]:
            trial = snr.line_candidate(y, m, h, mask, groups, ridge=ridge)
            self.assertEqual(trial['alpha'], 0.)
            self.assertFalse(trial['admissible'])
        trial = snr.line_candidate(y, m, np.full_like(m, 3.), mask, groups, ridge=4.)
        self.assertAlmostEqual(trial['A'], 2.)
        self.assertAlmostEqual(trial['B'], 4.)
        self.assertAlmostEqual(trial['alpha'], .25)
        self.assertAlmostEqual(trial['actual_delta'], .375)
        self.assertAlmostEqual(trial['predicted_delta'], .375)
        bad_q = snr.line_candidate(y, m, np.full_like(m, 1.25), mask, groups)
        good_risk = snr.line_candidate(y, m, np.full_like(m, 2.), mask, groups)
        bad_q.update(Q=-100., checkpoint=0)
        good_risk.update(Q=100., checkpoint=1)
        selected = snr.select_checkpoint([bad_q, good_risk])
        self.assertEqual(selected['checkpoint'], 1)
        later = dict(good_risk, checkpoint=2)
        self.assertEqual(snr.select_checkpoint([good_risk, later])['checkpoint'], 1)
        self.assertIsNone(snr.select_checkpoint([dict(trial, admissible=False)]))
        rounded = snr.line_candidate(y, m, np.full_like(m, 2.), mask, groups, ridge=1e300)
        self.assertGreater(rounded['predicted_delta'], 0.)
        self.assertLessEqual(rounded['actual_delta'], rounded['tolerance'])
        self.assertFalse(rounded['admissible'])

    def test_complete_gradient_finite_difference_anchor_once_and_frozen_previous(self):
        cfg = config()
        x = np.array([[-1., 1.], [.5, -1.], [2., .3]])
        y = np.array([[0., np.nan], [1., 2.], [4., 0.]])
        mask = np.isfinite(y); groups = ['a', 'a', 'b']
        previous = np.full_like(y, .7); previous[~mask] = np.nan
        old_previous = previous.copy()
        expert = snr.initialize_expert(2, 2, cfg, 17)
        anchor = tuple(p.copy() - .03 for p in expert.params)
        def objective(e, block, eta=.7):
            return snr.stage_objective_gradient(e, x, y, mask, groups, previous,
                                                anchor, .4, eta, row_block=block)
        q, grad = objective(expert, 1)
        q_all, grad_all = objective(expert, 99)
        self.assertAlmostEqual(q, q_all, places=12)
        _, grad_no_anchor = objective(expert, 1, 0.)
        for p, a, g, ga, gn in zip(expert.params, anchor, grad, grad_all, grad_no_anchor):
            np.testing.assert_allclose(g, ga, atol=1e-12)
            np.testing.assert_allclose(g-gn, .7*(p-a), atol=1e-12)
        step = 1e-6
        for pi, parameter in enumerate(expert.params):
            for index in np.ndindex(parameter.shape):
                plus = [p.copy() for p in expert.params]
                minus = [p.copy() for p in expert.params]
                plus[pi][index] += step; minus[pi][index] -= step
                qp = objective(snr.PositiveExpert(tuple(plus), cfg.epsilon), 2)[0]
                qm = objective(snr.PositiveExpert(tuple(minus), cfg.epsilon), 2)[0]
                self.assertAlmostEqual(grad[pi][index], (qp-qm)/(2*step), delta=2e-7)
        np.testing.assert_array_equal(previous, old_previous)

    def test_deterministic_matched_initialization(self):
        cfg = config()
        a = snr.initialize_expert(2, 3, cfg, 41)
        b = snr.initialize_expert(2, 3, cfg, 41)
        c = snr.initialize_expert(2, 3, cfg, 42)
        for pa, pb in zip(a.params, b.params):
            np.testing.assert_array_equal(pa, pb)
        self.assertTrue(any(not np.array_equal(pa, pc) for pa, pc in zip(a.params, c.params)))

    def test_new_h_only_reload_in_fresh_process(self):
        result = snr.fit_trajectory(tiny_batch(), config(kmax=0), base())
        self.assertIsNotNone(result.model)
        h = np.array([[.12, -.75], [4.1, .45], [-8., 3.]])
        h_features = snr.FixedFeatures(h, ('image', 'context'), base(), ('h0', 'h1', 'h2'))
        expected = result.model.predict(h_features)
        self.assertTrue(np.all(np.isfinite(expected)))
        self.assertTrue(np.all(expected > 0.))
        work = Path(__file__).resolve().parents[2] / 'work/research_hub_20261016/stagewise_native_risk/constructed_batch'
        work.mkdir(parents=True, exist_ok=True)
        with retained_directory(prefix='snr_constructed_', dir=work) as directory:
            directory = Path(directory)
            model_path = directory / 'model.npz'
            result.model.save(model_path)
            np.save(directory / 'h.npy', h)
            # This child has no fitting batch, labels, masks, optimizer, or fitted
            # Python object. Prediction receives a new H-only feature object.
            script = r'''
import sys
from pathlib import Path
import numpy as np
from virtualst.stagewise_native_risk import Predictor, FixedFeatures
class HOnly(FixedFeatures):
    @property
    def targets(self): raise AssertionError('deployment touched RNA targets')
    @property
    def labels(self): raise AssertionError('deployment touched labels')
    @property
    def counts(self): raise AssertionError('deployment touched counts')
root = Path(sys.argv[1])
model = Predictor.load(root / 'model.npz')
h = HOnly(np.load(root / 'h.npy', allow_pickle=False), model.feature_ids,
          model.base_reference, ('h0', 'h1', 'h2'))
np.save(root / 'prediction.npy', model.predict(h))
'''
            env = os.environ.copy()
            repo_src = str(Path(__file__).resolve().parents[2] / 'src')
            env['PYTHONPATH'] = repo_src
            completed = subprocess.run([sys.executable, '-c', script, str(directory)],
                                       env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            actual = np.load(directory / 'prediction.npy', allow_pickle=False)
            np.testing.assert_array_equal(actual, expected)
            self.assertLess(sum(p.stat().st_size for p in directory.rglob('*') if p.is_file()),
                            1_000_000)

    def test_stall_padding_immutable_state_and_four_plus_one_fold_local_refit(self):
        batch = tiny_batch()
        cfg = config(ridge=1e300)
        result = snr.fit_grouped(batch, cfg, base())
        self.assertIn(result.status, ('COMPLETE', 'STALLED_VALID'))
        self.assertEqual(len(result.folds), 4)
        self.assertIsNotNone(result.refit)
        self.assertEqual(result.selected_k, 0)
        self.assertEqual(result.validation_risks.shape, (4, 3))
        for i, fold in enumerate(result.folds):
            excluded = ('a', 'b', 'c', 'd')[i]
            self.assertEqual(fold.status, 'STALLED_VALID')
            self.assertNotIn(excluded, fold.model.provenance['boundary_groups'])
            keep = np.array([g != excluded for g in batch.groups])
            np.testing.assert_allclose(fold.model.mean, batch.features.values[keep].mean(axis=0))
            self.assertEqual(fold.model.panel, ('g0', 'g1') if excluded == 'd'
                             else ('g0', 'g1', 'd_only'))
            self.assertEqual(len(fold.prefixes), 3)
            prediction = fold.prefixes[0].predict(batch.features)
            initial_id = fold.prefixes[0].state_id
            for prefix in fold.prefixes[1:]:
                np.testing.assert_array_equal(prefix.predict(batch.features), prediction)
                self.assertEqual(prefix.state_id, initial_id)
            for p in fold.prefixes[0].baseline.params:
                with self.assertRaises(ValueError):
                    p.flat[0] = 999.
                with self.assertRaises(ValueError):
                    p.setflags(write=True)
            self.assertEqual(fold.prefixes[0].state_id, initial_id)
        self.assertEqual(result.refit.model.panel, ('g0', 'g1', 'd_only'))
        np.testing.assert_allclose(result.refit.model.mean, batch.features.values.mean(axis=0))
        self.assertEqual(set(result.refit.model.provenance['boundary_groups']), {'a', 'b', 'c', 'd'})
        np.testing.assert_array_equal(result.validation_risks[:, 0], result.validation_risks[:, 1])
        np.testing.assert_array_equal(result.validation_risks[:, 0], result.validation_risks[:, 2])

    def test_error_and_deadline_receipts_retain_last_accepted_baseline(self):
        import virtualst.stagewise_native_risk.core as core
        batch = tiny_batch(); cfg = config()
        original = core.stage_objective_gradient
        def failing(*args, **kwargs):
            if args[7] == cfg.beta:
                raise FloatingPointError('constructed stage failure')
            return original(*args, **kwargs)
        def expired(*args, **kwargs):
            if args[7] == cfg.beta:
                raise core._Deadline('constructed post-baseline deadline')
            return original(*args, **kwargs)
        work = Path(__file__).resolve().parents[2] / 'work/research_hub_20261016/stagewise_native_risk/constructed_batch'
        work.mkdir(parents=True, exist_ok=True)
        for handler, status in [(failing, 'ERROR'), (expired, 'DEADLINE')]:
            with self.subTest(status=status), retained_directory(dir=work) as directory:
                receipt = Path(directory) / 'receipt.jsonl'
                artifact = Path(directory) / 'last.npz'
                with patch.object(core, 'stage_objective_gradient', side_effect=handler):
                    result = snr.fit_trajectory(batch, cfg, base(), receipt, artifact)
                self.assertEqual(result.status, status)
                self.assertIsNotNone(result.model)
                self.assertEqual(len(result.model.experts), 0)
                self.assertEqual(len(result.prefixes), 1)
                self.assertEqual(result.model.state_id, result.prefixes[0].state_id)
                events = [json.loads(line) for line in receipt.read_text().splitlines()]
                self.assertEqual(events[-1]['status'], status)
                self.assertEqual(events[-1]['last_state'], result.model.state_id)
                self.assertEqual(events[-1]['last_state_path'], str(artifact))
                self.assertIn('error', events[-1])
                self.assertEqual(events[-1]['work']['backwards_attempted'],
                                 events[-1]['work']['backwards'] + 1)
                self.assertEqual(events[-1]['work']['forwards_attempted'],
                                 events[-1]['work']['forwards'] + 1)
                loaded = snr.Predictor.load(artifact)
                np.testing.assert_array_equal(loaded.predict(batch.features), result.model.predict(batch.features))
        deadline = snr.fit_trajectory(batch, cfg, base(), deadline=time.monotonic()-1.)
        self.assertEqual(deadline.status, 'DEADLINE')
        self.assertIsNone(deadline.model)
        bad_y = batch.targets.copy(); bad_y[0, 0] = np.nan
        bad = dataclasses.replace(batch, targets=bad_y)
        invalid = snr.fit_trajectory(bad, cfg, base())
        self.assertEqual(invalid.status, 'ERROR')
        self.assertIsNone(invalid.model)

    def test_trajectory_risk_nonincrease_without_assuming_learning_success(self):
        batch = tiny_batch()
        result = snr.fit_trajectory(batch, config(), base())
        self.assertIn(result.status, ('COMPLETE', 'STALLED_VALID'))
        self.assertEqual(len(result.prefixes), 3)
        risks = [snr.raw_risk(batch.targets, p.predict(batch.features), batch.mask,
                             batch.groups) for p in result.prefixes]
        self.assertTrue(all(b <= a for a, b in zip(risks, risks[1:])), risks)
        for i, prefix in enumerate(result.prefixes):
            self.assertLessEqual(len(prefix.experts), i)
            self.assertTrue(all(0. <= alpha <= 1. for alpha in prefix.coefficients))
        for event in result.events:
            if event.get('event') == 'accepted':
                self.assertGreater(event['actual_delta'], event['tolerance'])
        # A valid stalled prefix is a successful software contract, not a
        # fabricated learning improvement. No positive-gain assertion is made.

    def test_empty_eligible_validation_is_error_and_kzero_is_four_plus_one(self):
        batch = tiny_batch()
        mask = batch.mask.copy(); mask[:2] = False; mask[:2, 2] = True
        y = batch.targets.copy(); y[:2, 2] = [1., 2.]
        mask[2:, 2] = False
        separated = dataclasses.replace(batch, targets=y, mask=mask)
        invalid = snr.fit_grouped(separated, config(kmax=0), base())
        self.assertEqual(invalid.status, 'ERROR')
        self.assertIsNone(invalid.selected_k)
        complete = snr.fit_grouped(batch, config(kmax=0), base())
        self.assertEqual(complete.status, 'COMPLETE')
        self.assertEqual(len(complete.folds), 4)
        self.assertIsNotNone(complete.refit)
        self.assertEqual(complete.validation_risks.shape, (4, 1))
        self.assertEqual(complete.selected_k, 0)

    def test_state_identity_includes_prediction_changing_epsilon(self):
        batch = tiny_batch()
        model = snr.fit_trajectory(batch, config(kmax=0), base()).model
        changed = dataclasses.replace(model, baseline=snr.PositiveExpert(
            model.baseline.params, model.baseline.epsilon + .125))
        np.testing.assert_allclose(changed.predict(batch.features)-model.predict(batch.features), .125)
        self.assertNotEqual(changed.state_id, model.state_id)

    def test_repeated_artifact_write_failure_returns_error_and_terminal_receipt(self):
        work = Path(__file__).resolve().parents[2] / 'work/research_hub_20261016/stagewise_native_risk/constructed_batch'
        work.mkdir(parents=True, exist_ok=True)
        with retained_directory(dir=work) as directory:
            receipt = Path(directory) / 'receipt.jsonl'
            artifact = Path(directory) / 'cannot-save.npz'
            with patch.object(snr.Predictor, 'save', side_effect=OSError('constructed unavailable artifact sink')):
                result = snr.fit_trajectory(tiny_batch(), config(kmax=0), base(), receipt, artifact)
            self.assertEqual(result.status, 'ERROR')
            self.assertIsNotNone(result.model)
            events = [json.loads(line) for line in receipt.read_text().splitlines()]
            self.assertEqual(events[-1]['event'], 'terminal')
            self.assertEqual(events[-1]['status'], 'ERROR')
            self.assertEqual(events[-1]['last_state'], result.model.state_id)
            self.assertIsNone(events[-1]['last_state_path'])
            self.assertIn('unavailable artifact sink', json.dumps(events[-1]))
            self.assertEqual(events[-1]['work']['exports_attempted'], 1)
            self.assertEqual(events[-1]['work']['exports'], 0)

    def test_grouped_coverage_and_work_match_actual_calls_including_final_export(self):
        import virtualst.stagewise_native_risk.core as core
        counts = dict(predict=0, gradient=0, save=0)
        predict = snr.PositiveExpert.predict
        gradient = core.stage_objective_gradient
        save = snr.Predictor.save
        def counted_predict(expert, x):
            counts['predict'] += 1
            return predict(expert, x)
        def counted_gradient(*args, **kwargs):
            counts['gradient'] += 1
            return gradient(*args, **kwargs)
        def counted_save(model, path):
            counts['save'] += 1
            return save(model, path)
        batch = tiny_batch()
        work = Path(__file__).resolve().parents[2] / 'work/research_hub_20261016/stagewise_native_risk/constructed_batch'
        work.mkdir(parents=True, exist_ok=True)
        with retained_directory(dir=work) as directory:
            receipt = Path(directory) / 'grouped.jsonl'
            artifact = Path(directory) / 'grouped.npz'
            with patch.object(snr.PositiveExpert, 'predict', new=counted_predict), \
                 patch.object(core, 'stage_objective_gradient', new=counted_gradient), \
                 patch.object(snr.Predictor, 'save', new=counted_save):
                result = snr.fit_grouped(batch, config(kmax=0, baseline_steps=1), base(), receipt, artifact)
            self.assertEqual(result.status, 'COMPLETE')
            self.assertEqual(result.work['trajectories'], 5)
            self.assertEqual(result.work['forwards'], counts['predict'] + counts['gradient'])
            self.assertEqual(result.work['backwards'], counts['gradient'])
            self.assertEqual(result.work['exports'], counts['save'])
            self.assertEqual(result.work['optimizer_steps'], 5)
            coverage = result.model.provenance['selection']['coverage']
            self.assertEqual(len(coverage), 4)
            for entry in coverage:
                excluded = entry['excluded_group']
                rows = np.array([g == excluded for g in batch.groups])
                self.assertEqual(entry['eligible_entries'], 4)
                self.assertEqual(entry['observed_entries_all_genes'], 6 if excluded == 'd' else 4)
                self.assertEqual(tuple(entry['panel']), ('g0', 'g1') if excluded == 'd'
                                 else ('g0', 'g1', 'd_only'))
                self.assertEqual(tuple(entry['validation_rows']), tuple(np.asarray(batch.row_ids)[rows]))
                self.assertNotIn(excluded, entry['training_denominators'])
            events = [json.loads(line) for line in receipt.read_text().splitlines()]
            self.assertEqual(events[-1]['event'], 'selection_terminal')
            self.assertEqual(events[-1]['work'], result.work)
            self.assertEqual(events[-1]['coverage'], coverage)

    def test_early_deadline_and_empty_group_receipts_keep_input_boundary(self):
        batch = tiny_batch()
        mask = batch.mask.copy(); mask[:2] = False
        empty = dataclasses.replace(batch, mask=mask)
        for inputs, deadline, status in [(batch, -1., 'DEADLINE'), (empty, None, 'ERROR')]:
            with self.subTest(status=status):
                result = snr.fit_trajectory(inputs, config(), base(), deadline=deadline)
                self.assertEqual(result.status, status)
                boundary = result.events[-1]['input_boundary']
                self.assertEqual(set(boundary['groups']), {'a', 'b', 'c', 'd'})
                self.assertEqual(tuple(boundary['rows']), batch.row_ids)
                self.assertEqual(tuple(boundary['gene_ids']), batch.gene_ids)
                self.assertEqual(boundary['base_reference'], dataclasses.asdict(base()))

    def test_finalization_overrun_is_deadline_not_completed(self):
        import virtualst.stagewise_native_risk.core as core
        work = Path(__file__).resolve().parents[2] / 'work/research_hub_20261016/stagewise_native_risk/constructed_batch'
        work.mkdir(parents=True, exist_ok=True)
        for operation in ('final_prediction', 'trajectory_export', 'terminal_receipt', 'grouped_export'):
            with self.subTest(operation=operation), retained_directory(dir=work) as directory:
                now = [0.]
                original_predict, original_save, original_dumps = snr.Predictor.predict, snr.Predictor.save, core.json.dumps
                def predict(model, *args, **kwargs):
                    output = original_predict(model, *args, **kwargs)
                    if operation == 'final_prediction' and model.status == 'COMPLETE':
                        now[0] = 101.
                    return output
                def save(model, *args, **kwargs):
                    output = original_save(model, *args, **kwargs)
                    if ((operation == 'trajectory_export' and model.status == 'COMPLETE') or
                        (operation == 'grouped_export' and 'selection' in model.provenance)):
                        now[0] = 101.
                    return output
                def dumps(obj, *args, **kwargs):
                    output = original_dumps(obj, *args, **kwargs)
                    if (operation == 'terminal_receipt' and isinstance(obj, dict) and
                        obj.get('event') == 'terminal' and obj.get('status') == 'COMPLETE'):
                        now[0] = 101.
                    return output
                receipt = Path(directory) / 'deadline.jsonl'
                artifact = Path(directory) / 'last.npz'
                with patch.object(core.time, 'monotonic', side_effect=lambda: now[0]), \
                     patch.object(snr.Predictor, 'predict', new=predict), \
                     patch.object(snr.Predictor, 'save', new=save), \
                     patch.object(core.json, 'dumps', new=dumps):
                    fit = snr.fit_grouped if operation == 'grouped_export' else snr.fit_trajectory
                    result = fit(tiny_batch(), config(kmax=0, baseline_steps=0), base(),
                                 receipt, artifact, deadline=100.)
                self.assertEqual(result.status, 'DEADLINE')
                self.assertIsNotNone(result.model)
                events = [json.loads(line) for line in receipt.read_text().splitlines()]
                self.assertEqual(events[-1]['status'], 'DEADLINE')
                self.assertEqual(events[-1]['last_state'], result.model.state_id)


if __name__ == '__main__':
    unittest.main()
