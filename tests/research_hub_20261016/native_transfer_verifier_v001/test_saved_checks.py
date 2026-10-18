"""Invented saved artifacts only; no package/model/training imports."""
import importlib.util
import io
import json
from pathlib import Path
import sys
import unittest
import uuid
import zipfile
from unittest.mock import patch

import numpy as np


REPO = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location('native_transfer_saved_checker',
    REPO / 'tools/research_hub_20261016/verify_native_transfer_v001.py')
checker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(checker)
WORK = REPO / 'work/research_hub_20261016/native_transfer_checker_v001'


def invented_card():
    pin = dict(path='declared-only/no-original-file', bytes=1, sha256='a' * 64)
    card = dict(schema='virtualst.native_transfer.card.v001', arm_ids=list(checker.ARMS),
        fit_case_ids=list(checker.FIT), held_case_ids=list(checker.HELD), configuration_count_per_arm=1,
        configurations={a: dict(max_steps=3) for a in checker.ARMS}, seed=20261017,
        support_selection_seed=20261017, model_seed=20261018, support_policy=dict(fit=2, held=3),
        context_size=2, panel=dict(size=4, rule='invented-case-equal-ranking'), feature_width=3,
        feature_basis_identity='b' * 64, source_pins=[pin], source_digest=checker.digest([pin]),
        cases=[dict(case_id=c, patient_id='patient-' + c, source_key='source-' + c,
            role='fit' if c in checker.FIT else 'held', image=pin, counts=pin, selection=pin, features=pin)
            for c in checker.FIT + checker.HELD], limits=dict(wall_seconds=60., RSS_bytes=10**8, GPU_bytes=10**8))
    card['card_id'] = checker.digest(card)
    return card


def invented_ridge_report(card):
    """A small, manually invented completed receipt; no solver is invoked."""
    card['fit'] = dict(seconds=12.)
    card['configurations']['span_ridge'].update(geometry='identity', final_reserve_seconds=2.)
    train, genes = list(checker.FIT), ['g0', 'g1', 'g2', 'g3']
    patients = ['patient-' + c for c in train]
    panel = dict(schema='virtualst.fusion.fit_panel.v001', training_case_ids=train,
        patient_ids=patients, gene_ids=genes, size=4, rule=card['panel']['rule'])
    panel['identity'] = checker.digest(panel)
    inventory = dict(schema='virtualst.native_transfer.full_assay_inventory.v001', gene_ids=genes,
        training_case_ids=train, array_widths=[4] * 4, missing_rule='NaN/False_only;observed_zero_is_observed')
    inventory['identity'] = checker.digest(inventory)
    boundary = dict(schema='virtualst.native_transfer.boundary.v001', case_ids=train, patient_ids=patients,
        panel_identity=panel['identity'], gene_ids=genes, preprocessing_identity='d' * 64,
        full_assay_inventory=inventory, row_shape=[8, 1], costs=dict(boundary_calls=1),
        cost_units=dict(boundary_calls='one boundary construction'))
    head = dict(schema='virtualst.native_transfer.hierarchical_solve.v001', gene_count=4, rows=8,
        features=1, nuisance_columns=0, program_columns=0, local_factorizations=4, shared_factorizations=0,
        local_dimension=1, shared_dimension=0, exact_linear_system_solves=True, iterative_optimizer_steps=0,
        objective=1., stationarity_residual_norm=0., conditional_signed_objective_gap_upper=0.,
        normalized_signed_gap_upper=0., elapsed_seconds=.001)
    costs = dict.fromkeys(checker.TRANSFER_COUNTERS, 0)
    costs.update(wrapper_fit_calls=1, context_calls=4, support_aggregation_calls=16, panel_calls=1,
        boundary_calls=1, preprocessing_calls=1, preprocessing_svd_calls=2, core_solve_calls=1,
        core_solve_returns=1, local_cholesky_factorizations_completed=4,
        final_head_calls=1, final_compositions=1, model_constructions=1, native_risk_evaluations=4)
    contexts = []
    for case in train:
        context = dict(case_id=case)
        contexts.append(dict(context, identity=checker.digest(context)))
    report = dict(schema='virtualst.native_transfer.fit.v001', status='COMPLETE', mode='ridge', geometry='identity',
        seed=20261018, training_case_ids=train, training_patient_ids=patients, panel_size=4, context_size=2,
        max_steps=3, all_fitting_gene_union_identity=checker.digest(genes), all_fitting_gene_ids=genes,
        final_panel=panel, final_head_complete=True, final_predictor_complete=True, deadline_met=True,
        deployment_nuisance=False, backbone_adapted=False, output_units='expected_observed_native_count',
        elapsed_seconds=.01, seconds=10., final_reserve_seconds_requested=2.,
        scalar_bounds=dict(beta=[.25, 4.], ridge=[.01, 10.], nuisance_ridge=[.01, 10.]),
        loading_spectral_bound=2., eta=.1, halving_trials=6, armijo=1e-4, contexts=contexts, episode_panels=[],
        owned_gene_ids=genes, owned_gene_union_identity=checker.digest(genes),
        initialization=dict(protocol='identity', rank=0, restricted_rows_reorthogonalized=False),
        boundaries=[boundary], costs=costs, cost_units={key: 'explicit invented unit: ' + key for key in costs},
        core_solve_records=[dict(phase='final_all_T_head', boundary_case_ids=train, panel_identity=panel['identity'],
            status='RETURNED', report=head, local_factorizations_completed=4, shared_factorizations_completed=0, wall_seconds=.001)],
        final_head=head, optimization_trace=[], accepted_updates=0, final_head_theta_identity='e' * 64, final_theta_identity='e' * 64,
        autograd_backward_kernel_solve_counts=None, autograd_backward_kernel_solve_count_status='not instrumented',
        partial_failed_core_factorization_counts='unknown; each failed call retained')
    return report, panel


class SavedPrimitiveTests(unittest.TestCase):
    def setUp(self):
        self.root = WORK / ('fixture_' + self._testMethodName + '_' + uuid.uuid4().hex)
        self.root.mkdir(parents=True, exist_ok=False)

    def archive(self, name, **arrays):
        path = self.root / name
        with path.open('xb') as stream:
            np.savez(stream, **arrays)
        return path

    def test_bounded_nonpickle_npz_rejects_objects_and_size(self):
        good = self.archive('good.npz', x=np.arange(8, dtype=np.float64))
        value, _ = checker._archive(good, fields=('x',), numeric=True)
        np.testing.assert_array_equal(value['x'], np.arange(8))
        bad = self.archive('object.npz', x=np.array([{'execute': 'never'}], dtype=object))
        with self.assertRaisesRegex(ValueError, 'Unsafe NPY'):
            checker._archive(bad)
        with self.assertRaisesRegex(ValueError, 'oversized'):
            checker._archive(good, cap=64)

    def test_archive_rejects_duplicate_members_and_header_shape_lie(self):
        buf = io.BytesIO()
        np.save(buf, np.array([1.], dtype=np.float64), allow_pickle=False)
        duplicate = self.root / 'duplicates.npz'
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            with zipfile.ZipFile(duplicate, 'x') as archive:
                archive.writestr('x.npy', buf.getvalue())
                archive.writestr('x.npy', buf.getvalue())
        with self.assertRaisesRegex(ValueError, 'member'):
            checker._archive(duplicate)
        malicious = io.BytesIO()
        np.lib.format.write_array_header_1_0(malicious,
            dict(descr='<f8', fortran_order=False, shape=(2**30,)))
        path = self.root / 'header_lie.npz'
        with zipfile.ZipFile(path, 'x') as archive:
            archive.writestr('x.npy', malicious.getvalue())
        with self.assertRaisesRegex(ValueError, 'payload/header'):
            checker._archive(path)

    def test_json_duplicates_nonfinite_and_identity_corruption_rejected(self):
        for bad in ('{"identity":1,"identity":2}', '{"x":NaN}'):
            with self.assertRaises(ValueError):
                checker._loads(bad)
        body = dict(schema='invented', unicode='患者')
        signed = dict(body, identity=checker.digest(body))
        checker._identity(signed)
        signed['unicode'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'identity'):
            checker._identity(signed)

    def test_paths_and_relocated_original_root_are_confined(self):
        (self.root / 'predictions').mkdir()
        path = self.root / 'predictions' / 'x.npz'
        path.write_bytes(b'invented bytes')
        pin = checker.file_pin(path, self.root)
        absolute = dict(pin, path='Z:/original/job/predictions/x.npz')
        self.assertEqual(checker._pin(self.root, absolute, 'Z:/original/job'), path)
        for bad in ('../outside', 'a/../../outside', 'Z:/other/x.npz'):
            with self.assertRaises(ValueError):
                checker._path(self.root, bad, 'Z:/original/job')

    def test_observed_zeros_missing_entries_and_decomposition(self):
        y = np.array([[0., np.nan, 2.], [2., np.nan, 6.], [4., np.nan, 10.]])
        observed = np.isfinite(y)
        prediction = np.array([[1., 9., 1.], [3., 9., 5.], [5., 9., 9.]])
        result = checker.decomposition(prediction, y, observed)
        self.assertEqual(result['raw_mse'], 1.)
        self.assertEqual(result['squared_gene_mean_residual_component'], 1.)
        self.assertEqual(result['centered_residual_component'], 0.)
        corrupt = dict(result, raw_mse=.5)
        with self.assertRaisesRegex(ValueError, 'raw_mse'):
            checker._check_decomposition(corrupt, result)

    def test_primary_is_fixed_equal_case_and_strictly_above_twenty(self):
        rows = [dict(case_id=case, mse=dict(softplus_direct=10., patient_meta=8.))
                for case in checker.HELD]
        result = checker.contrast(rows, 'patient_meta', 'softplus_direct', primary=True)
        self.assertEqual(result['status'], 'BELOW_MINIMUM')
        rows[-1]['mse']['patient_meta'] = 7.99
        self.assertEqual(checker.contrast(rows, 'patient_meta', 'softplus_direct', primary=True)['status'], 'ABOVE_MINIMUM')
        rows[-1]['mse']['softplus_direct'] = 0.
        result = checker.contrast(rows, 'patient_meta', 'softplus_direct', primary=True)
        self.assertIsNone(result['mean_case_relative_reduction_percent'])
        self.assertEqual(result['status'], 'UNKNOWN')

    def test_no_torch_or_science_package_imported(self):
        self.assertNotIn('torch', sys.modules)
        self.assertFalse(any(name.startswith('virtualst.') for name in sys.modules))

    def test_constructed_dimensions_do_not_weaken_actual_or_seed_gate(self):
        card = invented_card()
        checker._card(card, 'constructed')
        with self.assertRaisesRegex(ValueError, 'Strict actual'):
            checker._card(card, 'actual')
        card['support_selection_seed'] = 20261018
        card['card_id'] = checker.digest({k: v for k, v in card.items() if k != 'card_id'})
        with self.assertRaisesRegex(ValueError, 'support/model seeds'):
            checker._card(card, 'constructed')

    def test_twenty_wrappers_exact_lopo_and_no_configuration_selection(self):
        card = invented_card()
        bycase = {c['case_id']: c for c in card['cases']}
        def panel(train):
            value = dict(schema='virtualst.fusion.fit_panel.v001', training_case_ids=list(train),
                patient_ids=[bycase[c]['patient_id'] for c in train], gene_ids=['g0', 'g1', 'g2', 'g3'],
                size=4, rule=card['panel']['rule'])
            return dict(value, identity=checker.digest(value))
        def fixture(name, corrupt=False):
            root = self.root / name
            (root / 'fit_runs').mkdir(parents=True)
            folds, models = {}, {}
            for arm in checker.ARMS:
                folds[arm] = []
                for held in (*checker.FIT, None):
                    train = [c for c in checker.FIT if c != held]
                    boundary_panel = panel(train)
                    fit_id = arm + '__' + (held or 'final')
                    path = 'fit_runs/' + fit_id + '.json'
                    wrapper = dict(fit_id=fit_id, card_id=card['card_id'], arm_id=arm,
                        engine=checker.ENGINES[arm], held_case_id=held, train_case_ids=train,
                        final_panel_identity=boundary_panel['identity'], all_fitting_gene_union_identity='c' * 64,
                        configuration=card['configurations'][arm], report=dict(status='complete'))
                    if corrupt and arm == 'patient_meta' and held == 'A1':
                        wrapper['train_case_ids'] = list(checker.FIT)
                    (root / path).write_bytes(checker.canonical(wrapper))
                    if held:
                        folds[arm].append(dict(held_case_id=held, train_case_ids=train, panel=boundary_panel,
                            fit_report_path=path, mse=2., sse=8., n_observed=4))
                    else:
                        models[arm] = dict(final_fit_report=path)
            (root / 'diagnostic_folds.json').write_bytes(checker.canonical(dict(
                purpose='Diagnostics only; no arm/config selection', by_arm=folds)))
            summary = dict(fit_started=20, fit_returned=20, selected_states=4, deployment_model_reloads=4,
                root_panel_constructions=5, fitting_original_count_reads=4, held_original_count_reads=4,
                scientific_fit_calls=0, wrapper_fits_by_arm={a: 5 for a in checker.ARMS}, nested_cost_policy='Separate explicit units')
            (root / 'fitting_summary.json').write_bytes(checker.canonical(summary))
            return root, models
        good, models = fixture('good20')
        with patch.object(checker, '_report', return_value={'unit': 'isolated-boundary-test'}):
            reports, summary, _ = checker._fits(good, card, bycase, panel(checker.FIT), models, mode='constructed')
            self.assertEqual(len(reports), 20)
            self.assertEqual(summary['scientific_fit_calls'], 0)
            bad, models = fixture('corrupt_held_ancestry', corrupt=True)
            with self.assertRaisesRegex(ValueError, 'Wrapper prospective boundary'):
                checker._fits(bad, card, bycase, panel(checker.FIT), models, mode='constructed')

    def test_legacy_adam_call_units_are_independent_of_history_length(self):
        card = invented_card()
        card['configurations']['softplus_direct']['control'] = dict(reference_enabled=False, gamma=0.)
        bycase = {c['case_id']: c for c in card['cases']}
        report = dict(status='max_steps', case_ids=list(checker.FIT), gene_ids=['g0'],
            patient_ids=[bycase[c]['patient_id'] for c in checker.FIT], expected_feature_identity=card['feature_basis_identity'],
            latest_finite_state=True, control=card['configurations']['softplus_direct']['control'],
            seed=20261018, max_steps=3, reference_enabled=False, joint_training_enabled=False,
            posterior_saved_for_deployment=False, optimizer_attempts=3, optimizer_executed=3, optimizer_committed=2,
            model_constructions=1, bank_constructions=1, reference_bank_constructions=1,
            posterior_constructions=0, posterior_count=0, elapsed_seconds=.01,
            history=[dict(committed=True), dict(committed=True)])
        value = checker._report(report, 'softplus_direct', list(checker.FIT), dict(gene_ids=['g0']), card, bycase, 'c' * 64)
        self.assertEqual(value['counters']['optimizer_attempts'], 3)
        self.assertEqual(value['counters']['optimizer_committed'], 2)
        self.assertEqual(len(value['cost_units']), len(value['counters']))

    def test_nested_factorization_counts_and_unknown_work_have_distinct_units(self):
        card = invented_card()
        report, panel = invented_ridge_report(card)
        bycase = {c['case_id']: c for c in card['cases']}
        value = checker._transfer_report(report, 'span_ridge', list(checker.FIT), panel,
            card, bycase, report['all_fitting_gene_union_identity'])
        self.assertEqual(value['counters']['core_solve_calls'], 1)
        self.assertEqual(value['counters']['local_cholesky_factorizations_completed'], 4)
        self.assertIsNone(value['unknown_diagnostics']['autograd_backward_kernel_solve_counts'])
        corrupt = json.loads(json.dumps(report))
        corrupt['core_solve_records'][0]['report']['local_factorizations'] = 5
        with self.assertRaisesRegex(ValueError, 'factorization units'):
            checker._transfer_report(corrupt, 'span_ridge', list(checker.FIT), panel,
                card, bycase, report['all_fitting_gene_union_identity'])
        missing = json.loads(json.dumps(report))
        del missing['cost_units']['core_solve_returns']
        with self.assertRaisesRegex(ValueError, 'counter values/units'):
            checker._transfer_report(missing, 'span_ridge', list(checker.FIT), panel,
                card, bycase, report['all_fitting_gene_union_identity'])

    def test_all_sixteen_predictions_precede_seal_and_every_held_read(self):
        card = invented_card()
        reports, features, contexts, predictions, models, events = {}, {}, {}, {}, {}, []
        def event(name, **fields):
            events.append(dict(event=name, **fields))
        def saved(relative):
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'Invented event-only artifact; never parsed as H or a model')
            return checker.file_pin(path, self.root)
        for case, source in zip(checker.FIT + checker.HELD, card['cases']):
            event('PINNED_INPUT_READ', kind='selection', case_id=case,
                **{k: source['selection'][k] for k in ('bytes', 'sha256')})
        for case, source in zip(checker.FIT + checker.HELD, card['cases']):
            pin = saved('features/' + case + '.npz')
            source['features'] = pin
            features[case] = dict(pin=pin, feature_identity=pin['sha256'])
            contexts[case] = dict(case_id=case)
            event('PINNED_INPUT_READ', kind='features', case_id=case, bytes=pin['bytes'], sha256=pin['sha256'])
            event('CACHED_H_FEATURE_READY', case_id=case, pin=pin)
            event('H_ONLY_CONTEXT_READY', case_id=case, context_identity=checker.digest(contexts[case]))
        for case in checker.FIT:
            source = next(c for c in card['cases'] if c['case_id'] == case)
            event('PINNED_INPUT_READ', kind='counts', case_id=case, **{k: source['counts'][k] for k in ('bytes', 'sha256')})
            event('COUNT_GZIP_TRAVERSAL', case_id=case, role='fit')
        for arm in checker.ARMS:
            for held in (*checker.FIT, None):
                fit_id = arm + '__' + (held or 'final')
                wrapper = dict(arm_id=arm, engine=checker.ENGINES[arm], held_case_id=held,
                    train_case_ids=[c for c in checker.FIT if c != held], final_panel_identity='d' * 64,
                    all_fitting_gene_union_identity='c' * 64, report=dict(status='COMPLETE'))
                reports[fit_id] = wrapper
                event('FIT_STARTED', fit_id=fit_id, panel_identity=wrapper['final_panel_identity'],
                    **{k: wrapper[k] for k in ('arm_id', 'engine', 'held_case_id', 'train_case_ids', 'all_fitting_gene_union_identity')})
                event('FIT_RETURNED', fit_id=fit_id, arm_id=arm, status='COMPLETE', report_path='fit_runs/' + fit_id + '.json')
                if held:
                    event('DIAGNOSTIC_FOLD_SCORED', arm_id=arm, held_case_id=held)
            models[arm] = dict(identity=checker.digest(arm))
        for arm in checker.ARMS:
            event('DEPLOYMENT_MODEL_RELOADED', arm_id=arm, model_identity=models[arm]['identity'])
            for case in checker.HELD:
                pin = saved('predictions/' + arm + '__' + case + '.npz')
                predictions[arm + '/' + case] = pin
                event('PREDICTION_SAVED', arm_id=arm, case_id=case, pin=pin)
        seal = dict(identity='f' * 64, predictions=predictions)
        event('PREDICTION_SEALED', seal_identity=seal['identity'])
        for case in checker.HELD:
            source = next(c for c in card['cases'] if c['case_id'] == case)
            event('PINNED_INPUT_READ', kind='counts', case_id=case, **{k: source['counts'][k] for k in ('bytes', 'sha256')})
            event('COUNT_GZIP_TRAVERSAL', case_id=case, role='held')
            event('HELD_TRUTH_SAVED', case_id=case, pin=saved('truth/' + case + '.npz'))
        event('RESULT_SAVED', status='COMPLETE')
        def ledger(rows, name):
            path = self.root / name
            path.mkdir()
            payload = b''.join(checker.canonical(dict(row, seq=i, elapsed_s=i / 100.)) + b'\n' for i, row in enumerate(rows))
            (path / 'events.jsonl').write_bytes(payload)
            return payload
        original = ledger(events, 'original_ledger')
        (self.root / 'events.jsonl').write_bytes(original)
        self.assertEqual(checker._events(self.root, card, reports, models, features, contexts, seal, None), len(events))
        bad = list(events)
        held_index = next(i for i, row in enumerate(bad) if row['event'] == 'PINNED_INPUT_READ'
            and row.get('kind') == 'counts' and row['case_id'] == 'E1')
        held_read = bad.pop(held_index)
        seal_index = next(i for i, row in enumerate(bad) if row['event'] == 'PREDICTION_SEALED')
        bad.insert(seal_index, held_read)
        corrupted = ledger(bad, 'held_before_seal_ledger')
        # Use a read-only monkeypatch for the ledger only; no valid artifact is overwritten.
        from unittest.mock import patch as patch_path
        with patch_path.object(Path, 'read_text', autospec=True, side_effect=lambda p, **kw:
                corrupted.decode() if p.name == 'events.jsonl' else p.read_bytes().decode()):
            with self.assertRaisesRegex(ValueError, 'Held-before-seal'):
                checker._events(self.root, card, reports, models, features, contexts, seal, None)


if __name__ == '__main__':
    unittest.main()
