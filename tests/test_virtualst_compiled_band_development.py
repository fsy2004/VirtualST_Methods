"""Three constructed cost-runner groups; no scientific arrays or real fits."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from virtualst import compiled_band_development as runner
from virtualst.data import persist_prediction
from virtualst.model import Prediction
from virtualst.observation import ImageCase, CountObservation
from virtualst.projective_staged import initialize_fine


torch.set_num_threads(1)


def image(name, n=8):
    return ImageCase(name, 'source_'+name, tuple(name+':'+str(i) for i in range(n)),
        torch.arange(n*2, dtype=torch.float64).reshape(n, 2),
        torch.tensor([[i, i+1] for i in range(n-1)], dtype=torch.long).reshape(-1, 2),
        runner.ASSAY, runner.SUPPORT, 'constructed common H-only producer')


def native(img, genes):
    y = torch.ones((len(img.support_ids), len(genes)), dtype=torch.float64); y[0, 0] = 0.
    mask = torch.ones_like(y, dtype=torch.bool); mask[1, 1] = False; y[~mask] = float('nan')
    return CountObservation(img.support_ids, genes, y, mask, runner.ASSAY, runner.SUPPORT, 'constructed integer counts')


def prediction(img, genes, delta=0.):
    return Prediction(img.case_id, img.support_ids, genes,
        torch.full((len(img.support_ids), len(genes)), delta, dtype=torch.float64),
        torch.zeros((len(img.support_ids), 0), dtype=torch.float64), dict(constructed=True))


def pin(root, path):
    target = Path(root)/path
    return dict(path=path, bytes=target.stat().st_size, sha256=runner.digest(target))


def config():
    dummy = dict(path='constructed.json', bytes=1, sha256='0'*64)
    return dict(schema=runner.SCHEMA, date='2026-10-16', status='FROZEN_BEFORE_REAL_INTAKE',
        seed=20261016, arms=list(runner.ARMS), fit_sections=list(runner.FIT_SECTIONS),
        fine_sections=list(runner.FINE_SECTIONS), eval_sections=list(runner.EVAL_SECTIONS), genes=128,
        new_steps=20, planned_new_updates=40, projective_options=asdict(runner.FIXED_OPTIONS),
        screen=runner.SCREEN.copy(), control_log_mean_tolerance=runner.CONTROL_LOG_MEAN_TOLERANCE,
        geometry_options=dict(coarse_cut_depth=2, band_count=3, band_policy=runner.BAND_POLICY),
        feature_producer=dict(producer='constructed', feature_width=2), image_intake_metadata=dummy,
        contract=dummy, parent_panel=dummy, parent_config=dummy, common_checkpoint=dummy, common_history=dummy,
        frozen_checkpoint=dummy, frozen_history=dummy,
        frozen_predictions=[dict(dummy, case=case) for case in runner.EVAL_SECTIONS],
        historical_cost=dict(parent_updates=20, frozen_additional_updates=20, frozen_ancestry_updates=40,
            frozen_additional_fit_seconds=11.495728599998984),
        output='work/compiled_band_development_20261016/run01', **runner.RESOURCE_LIMITS)


def historical_fixture(root, cfg, images, genes):
    folder = Path(root)/'historical'; folder.mkdir()
    for name, value in [('common', 1.), ('frozen', 2.)]:
        with (folder/(name+'.npz')).open('xb') as stream:
            np.savez_compressed(stream, constructed=np.asarray([value]))
        cfg[name+'_checkpoint'] = pin(root, 'historical/'+name+'.npz')
    common = dict(status='COMPLETE', new_updates=20, elapsed_seconds=2., parameter_sha256='parent-parameters',
        model_sha256=cfg['common_checkpoint']['sha256'], model_report=dict(kind='common isolated fine checkpoint',
            fine_checkpoint_parameter_sha256='parent-parameters', training=dict(steps=20, seconds=1.)))
    frozen = dict(status='COMPLETE', arm='isolated_fine_only', fit_seconds=11.495728599998984,
        model_sha256=cfg['frozen_checkpoint']['sha256'], cost=dict(new_updates=20, ancestry_updates=40),
        model_report=dict(common_fine_checkpoint_parameter_sha256='parent-parameters'))
    for name, value in [('common', common), ('frozen', frozen)]:
        relative = 'historical/'+name+'.json'
        (Path(root)/relative).write_text(json.dumps(value), encoding='utf-8')
        cfg[name+'_history'] = pin(root, relative)
    cfg['frozen_predictions'] = []
    for section in runner.EVAL_SECTIONS:
        relative = 'historical/'+section+'.npz'
        persist_prediction(prediction(images[section], genes), Path(root)/relative,
            model_id=cfg['frozen_checkpoint']['sha256'], metadata=dict(original_fine_field=True))
        cfg['frozen_predictions'].append(dict(case=section, **pin(root, relative)))
    return common, frozen


class ConstructedBase:
    def __init__(self, genes):
        self.gene_ids, self.options = tuple(genes), runner.FIXED_OPTIONS
        self.assay, self.support = runner.ASSAY, runner.SUPPORT
        self.fit_case_ids = self.offset_fit_case_ids = runner.FINE_SECTIONS
        self.image_fit_case_ids = runner.FIT_SECTIONS
        self.bands = tuple(SimpleNamespace(program=[SimpleNamespace(in_features=5)]) for _ in range(3))
        self.report = dict(kind='common isolated fine checkpoint', fine_checkpoint_parameter_sha256='parent-parameters',
            training=dict(steps=20))


class ConstructedCompiled:
    """A zero-optimization runner fake, separate from the actual model seam."""
    def __init__(self, genes, parameterization):
        self.gene_ids, self.parameterization = tuple(genes), parameterization
        self.basis_rows = 5 if parameterization == 'basis' else 0
        self.report = dict(common_fine_checkpoint_parameter_sha256='parent-parameters',
            first_stage=dict(steps=20), second_stage=dict(steps=20), new_optimizer_updates=20,
            ancestry_optimizer_updates=40, optimizer_reset=True, weight_decay=0.,
            initialization=dict(r=self.basis_rows), cache=dict(RNA_values=False),
            costs=dict(initialization_seconds=0., svd_seconds=0., cache_seconds=0., optimization_seconds=0.,
                inference_compilation_seconds=0., total_fit_seconds=0., trainable_parameters=5,
                fixed_basis_bytes=0, cached_H_bytes=0, precomposed_inference_bytes=0))

    def parameters(self): return iter([torch.zeros(5, dtype=torch.float64)])
    def predict(self, case, genes): return prediction(case.image, genes)

    def save(self, path):
        with Path(path).open('xb') as stream:
            np.savez_compressed(stream, genes=np.asarray(self.gene_ids), mode=np.asarray(self.parameterization))
        return runner.digest(path)

    @classmethod
    def load(cls, path, *, expected_sha256):
        assert runner.digest(path) == expected_sha256
        with np.load(path, allow_pickle=False) as saved:
            return cls(tuple(saved['genes'].tolist()), str(saved['mode']))


class CompiledBandDevelopmentChecks(unittest.TestCase):
    def test_fixed_schedule_source_history_pins_and_twelve_field_terminal_barrier(self):
        with TemporaryDirectory() as folder:
            cfg = config(); runner.validate_config(cfg, root=folder)
            for key, value in [('fine_sections', ['A1', 'C1']), ('new_steps', 21), ('planned_new_updates', 60),
                               ('arms', list(reversed(runner.ARMS))), ('total_seconds', 901),
                               ('output', 'work/compiled_band_development_20261016/run02')]:
                changed = deepcopy(cfg); changed[key] = value
                with self.subTest(key=key), self.assertRaises(ValueError): runner.validate_config(changed, root=folder)
            changed = deepcopy(cfg); changed['screen']['min_additional_fit_speedup'] = 1.5
            with self.assertRaises(ValueError): runner.validate_config(changed, root=folder)
            cfg['code_pins'] = []
            for relative in runner.REQUIRED_SOURCE_PATHS:
                path = Path(folder)/relative; path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'constructed dependency'); cfg['code_pins'].append(pin(folder, relative))
            self.assertEqual(len(cfg['code_pins']), 22)
            runner.verify_pins(folder, cfg['code_pins']); runner.verify_source_closure(cfg['code_pins'])
            with self.assertRaises(ValueError): runner.verify_source_closure(cfg['code_pins'][:-1])
            images = {section:image(section) for section in (*runner.FIT_SECTIONS, *runner.EVAL_SECTIONS)}
            historical_fixture(folder, cfg, images, ('GA', 'GB'))
            literal = tuple('gene'+str(i) for i in range(128))
            inventory = [dict(section=section, source_group='source_'+section) for section in images]
            metadata = [dict(section=section, nodes=8, feature_width=2) for section in images]
            for name, value in [('contract', dict(observed_inventory=inventory)),
                                ('parent_panel', dict(gene_ids=literal, fit_sections=runner.FIT_SECTIONS)),
                                ('image_intake_metadata', metadata)]:
                relative = name+'.json'; (Path(folder)/relative).write_text(json.dumps(value), encoding='utf-8')
                cfg[name] = pin(folder, relative)
            parent = {name:cfg[name] for name in ('contract','parent_panel','feature_producer','image_intake_metadata','geometry_options','projective_options')}
            parent.update(schema='virtualst.projective_development_config.v1', code_pins=cfg['code_pins'][:20])
            (Path(folder)/'parent.json').write_text(json.dumps(parent), encoding='utf-8'); cfg['parent_config'] = pin(folder, 'parent.json')
            with patch.object(runner, 'freeze_panel', return_value=literal) as headers:
                self.assertEqual(runner.verify_frozen_inputs(cfg, Path(folder))[1], literal)
                self.assertEqual(tuple(row['section'] for row in headers.call_args.args[0]), runner.FIT_SECTIONS)
                bad = deepcopy(cfg); bad['common_checkpoint'] = bad['frozen_checkpoint']
                with self.assertRaises(ValueError): runner.verify_frozen_inputs(bad, Path(folder))
            attempts, entries = [dict(arm=arm, status='COMPLETE') for arm in runner.ARMS], []
            for arm in runner.ARMS:
                for section in runner.EVAL_SECTIONS:
                    path = Path(folder)/(arm+'_'+section+'.npz')
                    persist_prediction(prediction(images[section], ('GA','GB')), path, model_id=arm)
                    entries.append(dict(arm=arm, case=section, path=path.name, sha256=runner.digest(path)))
            self.assertEqual(runner.prediction_barrier(entries, attempts, folder)['complete_fields'], 12)
            with self.assertRaises(ValueError): runner.prediction_barrier(entries[:-1], attempts, folder)
            attempts[0].update(status='FAILED', error='constructed terminal failure')
            reduced = [entry for entry in entries if entry['arm'] != runner.ARMS[0]]
            self.assertEqual(runner.prediction_barrier(reduced, attempts, folder)['complete_fields'], 8)
            (Path(folder)/reduced[0]['path']).write_bytes(b'tampered')
            with self.assertRaises(ValueError): runner.prediction_barrier(reduced, attempts, folder)

    def test_original_fine_bytes_log_tolerance_and_descriptive_cost_accuracy_thresholds(self):
        with TemporaryDirectory() as folder:
            cfg, genes = config(), ('GA','GB')
            images = {section:image(section) for section in runner.EVAL_SECTIONS}
            history = historical_fixture(folder, cfg, images, genes)
            cases = {section:runner.canonical_case(img, runner.band_definitions(3)) for section,img in images.items()}
            output = Path(folder)/'output'; output.mkdir()
            monitor = runner.ResourceMonitor(cfg, output); monitor.threadpool_info = lambda:[]
            with patch.object(runner.StagedProjectiveField, 'load', side_effect=AssertionError('no frozen model load')):
                entries, detail = runner._execute_arm('frozen_fine', cfg, Path(folder), output, cases,
                    genes, (), None, history, 0., monitor)
            self.assertEqual(detail['cost']['new_updates'], 0)
            for entry, source in zip(entries, cfg['frozen_predictions']):
                self.assertEqual((output/entry['path']).read_bytes(), (Path(folder)/source['path']).read_bytes())
            source = cfg['frozen_predictions'][0]; img = images['E1']
            check = runner.compare_frozen_log_mean(prediction(img, genes, 1e-10), Path(folder)/source['path'],
                image=img, genes=genes, model_id=cfg['frozen_checkpoint']['sha256'], expected_sha256=source['sha256'])
            self.assertFalse(check['bitwise_agreement_claim'])
            with self.assertRaises(ValueError):
                runner.compare_frozen_log_mean(prediction(img, genes, 1e-8), Path(folder)/source['path'],
                    image=img, genes=genes, model_id=cfg['frozen_checkpoint']['sha256'], expected_sha256=source['sha256'])
        def aggregate(values):
            return dict(source_groups={str(i):dict(poisson_deviance=value) for i,value in enumerate(values)},
                mean=dict(poisson_deviance=sum(values)/4, count_mse=1., graph_difference_mse=1.))
        means = dict(cached_full=aggregate([1.]*4), compiled_basis=aggregate([1.005]*4), frozen_fine=aggregate([1.]*4))
        attempts = [dict(arm=arm, status='COMPLETE', additional_fit_wall_seconds=(10. if arm == 'cached_full' else 4.9),
            single_model_historical_total_seconds=20.) for arm in runner.ARMS]
        self.assertTrue(runner.continuation_screen(means, attempts)['passed'])
        slower = deepcopy(attempts); slower[1]['additional_fit_wall_seconds'] = 5.1
        self.assertFalse(runner.continuation_screen(means, slower)['passed'])
        adverse = deepcopy(means); adverse['compiled_basis'] = aggregate([.97,.98,.99,1.06])
        self.assertFalse(runner.continuation_screen(adverse, attempts)['passed'])
        mixed = deepcopy(means); mixed['compiled_basis'] = aggregate([.97,.98,.99,1.04])
        self.assertTrue(runner.continuation_screen(mixed, attempts)['passed'])
        boundary = deepcopy(means); boundary['compiled_basis'] = aggregate([.97,.98,1.01,1.05])
        self.assertTrue(runner.continuation_screen(boundary, attempts)['passed'])
        failed = deepcopy(attempts); failed[0]['status'] = 'FAILED'
        self.assertEqual(runner.continuation_screen(means, failed)['status'], 'UNAVAILABLE_FAILED_ARM')

    def test_actual_compiled_persistence_and_constructed_fine_only_harness_global_abort(self):
        definitions = runner.band_definitions(3)
        actual = {section:runner.canonical_case(image(section), definitions)
            for section in (*runner.FIT_SECTIONS, *runner.EVAL_SECTIONS)}
        pairs = tuple((actual[s], runner.frontier_from_native(actual[s], native(actual[s].image, ('GA','GB'))))
            for s in runner.FINE_SECTIONS)
        base = initialize_fine(pairs, image_cases=tuple(actual[s] for s in runner.FIT_SECTIONS),
            options=runner.FIXED_OPTIONS, fine_steps=1)
        with TemporaryDirectory() as folder:
            for mode in ('full','basis'):
                model = runner.fit_compiled(base, pairs, parameterization=mode, steps=1, diagnostic_cases=tuple(actual.values()))
                path = Path(folder)/(mode+'_actual.npz'); identity = model.save(path)
                restored = runner.CompiledBandField.load(path, expected_sha256=identity)
                predicted = restored.predict(actual['E1'], ('GB','GA'))
                runner.exact_prediction_agreement(model.predict(actual['E1'], ('GB','GA')), predicted)
                target = Path(folder)/(mode+'_actual_field.npz'); persist_prediction(predicted, target, model_id=identity)
                runner.read_mean_field(target, image=actual['E1'].image, genes=('GB','GA'), model_id=identity,
                    expected_sha256=runner.digest(target))
                self.assertEqual(model.report['cache']['case_ids'], list(runner.FINE_SECTIONS))
                self.assertFalse(model.report['cache']['RNA_values'])
            cfg = config(); genes = tuple('gene'+str(i) for i in range(128))
            images = {section:image(section) for section in (*runner.FIT_SECTIONS, *runner.EVAL_SECTIONS)}
            history = historical_fixture(folder, cfg, images, genes)
            inventory = {section:dict(section=section) for section in images}
            metadata = [dict(section=section, nodes=8, feature_width=2) for section in images]
            frozen = (inventory, genes, metadata, *history, (), ())
            output, reads, calls = Path(folder)/cfg['output'], [], []
            def counts(row, img, query, root):
                section = row['section']; reads.append(section)
                self.assertNotIn(section, ('C1','D1'))
                if section in runner.EVAL_SECTIONS:
                    barrier = json.loads((output/'prediction_barrier.json').read_text())
                    self.assertFalse(barrier['held_truth_opened']); self.assertEqual(barrier['complete_fields'], 12)
                return native(img, query)
            def fit(parent, training_pairs, *, parameterization, steps, diagnostic_cases, guard):
                self.assertEqual(tuple(case.image.case_id for case,obs in training_pairs), runner.FINE_SECTIONS)
                self.assertEqual(tuple(case.image.case_id for case in diagnostic_cases), (*runner.FIT_SECTIONS,*runner.EVAL_SECTIONS))
                self.assertEqual(steps, 20); calls.append(parameterization)
                return ConstructedCompiled(genes, parameterization)
            with patch.object(runner, 'verify_frozen_inputs', return_value=frozen), \
                 patch.object(runner, 'load_cached_image', side_effect=lambda row,*a,**k:images[row['section']]), \
                 patch.object(runner, 'bind_feature_producer', side_effect=lambda value,producer:value), \
                 patch.object(runner, '_counts', side_effect=counts), \
                 patch.object(runner.StagedProjectiveField, 'load', return_value=ConstructedBase(genes)), \
                 patch.object(runner, 'fit_compiled', side_effect=fit), \
                 patch.object(runner, 'CompiledBandField', ConstructedCompiled), patch('builtins.print'):
                result = runner.run(cfg, root=folder)
            self.assertEqual(calls, ['full','basis'])
            self.assertEqual(reads, [*runner.FINE_SECTIONS,*runner.EVAL_SECTIONS])
            self.assertEqual(result['status'], 'COMPLETE'); self.assertEqual(len(result['metrics']), 12)
            self.assertEqual(result['cost_accounting']['completed_new_updates'], 40)
            self.assertEqual(result['cost_accounting']['parent_refits'], 0)
            self.assertTrue(all(row['max_abs_log_mean_error'] == 0. for row in result['training'][0]['original_fine_equivalence']))
            with self.assertRaises(FileExistsError): runner.run(cfg, root=folder)
            abort_root = Path(folder)/'abort'; abort_root.mkdir(); abort_reads = []
            with patch.object(runner, 'verify_frozen_inputs', return_value=frozen), \
                 patch.object(runner, 'load_cached_image', side_effect=lambda row,*a,**k:images[row['section']]), \
                 patch.object(runner, 'bind_feature_producer', side_effect=lambda value,producer:value), \
                 patch.object(runner, '_counts', side_effect=lambda row,img,query,root:(abort_reads.append(row['section']) or native(img,query))), \
                 patch.object(runner.StagedProjectiveField, 'load', return_value=ConstructedBase(genes)), \
                 patch.object(runner, 'fit_compiled', side_effect=runner.GlobalBudgetExceeded('constructed global abort')):
                with self.assertRaises(runner.GlobalBudgetExceeded): runner.run(cfg, root=abort_root)
            self.assertEqual(abort_reads, list(runner.FINE_SECTIONS))
            failure = abort_root/cfg['output']/'result.json'
            self.assertFalse(json.loads(failure.read_text())['held_truth_opened'])
            self.assertFalse((failure.parent/'prediction_barrier.json').exists())


if __name__ == '__main__': unittest.main(verbosity=2)
