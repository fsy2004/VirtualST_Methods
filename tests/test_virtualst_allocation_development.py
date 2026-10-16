"""Three constructed runner groups; no scientific arrays or real model fits."""
from copy import deepcopy
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from virtualst import allocation_development as runner
from virtualst.data import persist_prediction
from virtualst.model import Prediction
from virtualst.observation import ImageCase, CountObservation


torch.set_num_threads(1)


def pin(root, path):
    target = Path(root)/path
    return dict(path=path, bytes=target.stat().st_size, sha256=runner.digest(target))


def image(case, nodes=2):
    return ImageCase(case, 'source_'+case, tuple(case+':'+str(i) for i in range(nodes)),
        torch.arange(nodes*2, dtype=torch.float64).reshape(nodes, 2),
        torch.tensor([[i, i+1] for i in range(nodes-1)], dtype=torch.long).reshape(-1, 2),
        runner.ASSAY, runner.SUPPORT, json.dumps(dict(section=case)))


def prediction(img, genes, value=1.):
    return Prediction(img.case_id, img.support_ids, genes,
        torch.full((len(img.support_ids), len(genes)), math.log(value), dtype=torch.float64),
        torch.zeros((len(img.support_ids), 0), dtype=torch.float64), dict(constructed=True))


def config():
    dummy = dict(path='constructed.json', bytes=1, sha256='0'*64)
    return dict(schema=runner.SCHEMA, date='2026-10-16', status='FROZEN_BEFORE_REAL_INTAKE',
        seed=20261016, arms=list(runner.ARMS), fit_sections=list(runner.FIT_SECTIONS),
        eval_sections=list(runner.EVAL_SECTIONS), genes=128,
        allocation_options=asdict(runner.FIXED_OPTIONS), feature_producer=dict(producer='constructed H&E'),
        output='work/allocation_development_20261016/run01', contract=dummy,
        parent_panel=dummy, base_checkpoint=dummy,
        base_predictions=[dict(dummy, case=case) for case in runner.EVAL_SECTIONS],
        base_historical_cost=dict(steps=80, fit_seconds=1., trainable_parameters=5, source=dummy),
        frozen_best_selection=dict(arm='molecular_raw', adaptive_choice=True,
            selection_basis='constructed previously viewed development receipt'), **runner.RESOURCE_LIMITS)


def historical_fixture(root, cfg, images, genes):
    folder = Path(root)/'historical'; folder.mkdir()
    checkpoint = folder/'model.npz'
    with checkpoint.open('xb') as stream: np.savez_compressed(stream, constructed=np.asarray([1.]))
    cfg['base_checkpoint'] = pin(root, 'historical/model.npz')
    identity = cfg['base_checkpoint']['sha256']
    cfg['base_predictions'] = []
    for case in runner.EVAL_SECTIONS:
        path = folder/(case+'.npz')
        persist_prediction(prediction(images[case], genes, 1.25), path, model_id=identity,
            metadata=dict(arm='molecular_raw', original_metadata=True))
        cfg['base_predictions'].append(dict(case=case, **pin(root, 'historical/'+path.name)))
    receipt = dict(arm='molecular_raw', status='COMPLETE', model_sha256=identity,
        fit_seconds=1., cost=dict(student_updates=80, trainable_parameters=5))
    (folder/'attempt.json').write_text(json.dumps(receipt), encoding='utf-8')
    cfg['base_historical_cost']['source'] = pin(root, 'historical/attempt.json')


class ConstructedAllocation:
    """A no-optimization harness object; it never delegates to the real learner."""
    calls = []

    def __init__(self, mode):
        self.mode = mode
        self.report = dict(training=dict(steps=80, seconds=0., history=[]), mode=mode,
            native_target='constructed', real_model_fit=False)

    @classmethod
    def fit(cls, training, *, options, guard):
        cls.calls.append(options.mode)
        for img, observation in training:
            observation.validate(img)
            assert torch.isnan(observation.counts[~observation.observed]).all()
            assert bool((observation.counts[observation.observed] == 0).any())
        guard()
        return cls(options.mode)

    def parameters(self):
        return iter([torch.zeros(5, dtype=torch.float64)])

    def save(self, path):
        with Path(path).open('xb') as stream:
            np.savez_compressed(stream, mode=np.asarray(self.mode))
        return runner.digest(path)

    @classmethod
    def load(cls, path, *, expected_sha256):
        assert runner.digest(path) == expected_sha256
        with np.load(path, allow_pickle=False) as saved:
            return cls(str(saved['mode']))

    def predict(self, img, genes):
        return prediction(img, genes, 1. if self.mode == 'tree' else 1.1)


class AllocationDevelopmentChecks(unittest.TestCase):
    def test_fixed_config_dependency_pins_and_terminal_prediction_barrier(self):
        with TemporaryDirectory() as folder:
            cfg = config(); runner.validate_config(cfg, root=folder, output=cfg['output'])
            for key, value in [('genes', 127), ('arms', list(reversed(runner.ARMS))),
                               ('total_seconds', 901), ('output', 'work/allocation_development_20261016/run02')]:
                changed = deepcopy(cfg); changed[key] = value
                with self.subTest(key=key), self.assertRaises(ValueError):
                    runner.validate_config(changed, root=folder)
            changed = deepcopy(cfg); changed['allocation_options']['steps'] = 81
            with self.assertRaises(ValueError): runner.validate_config(changed, root=folder)
            changed = deepcopy(cfg); changed['frozen_best_selection']['adaptive_choice'] = False
            with self.assertRaises(ValueError): runner.validate_config(changed, root=folder)
            pins = []
            for relative in runner.REQUIRED_SOURCE_PATHS:
                target = Path(folder)/relative; target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b'constructed dependency')
                pins.append(pin(folder, relative))
            self.assertEqual(len(runner.REQUIRED_SOURCE_PATHS), 17)
            runner.verify_pins(folder, pins); runner.verify_source_closure(pins)
            with self.assertRaises(ValueError): runner.verify_source_closure(pins[:-1])
            with self.assertRaises(ValueError): runner.verify_source_closure(pins+[pins[0]])
            attempts = [dict(arm=arm, status='COMPLETE') for arm in runner.ARMS]
            entries = []
            for arm in runner.ARMS:
                for case in runner.EVAL_SECTIONS:
                    path = Path(folder)/(arm+'_'+case+'.npz')
                    persist_prediction(prediction(image(case), ('GA', 'GB')), path, model_id=arm)
                    entries.append(dict(arm=arm, case=case, path=path.name, sha256=runner.digest(path)))
            self.assertEqual(runner.prediction_barrier(entries, attempts, folder)['complete_fields'], 16)
            with self.assertRaises(ValueError): runner.prediction_barrier(entries[:-1], attempts, folder)
            attempts[0].update(status='FAILED', error='constructed terminal error')
            reduced = [entry for entry in entries if entry['arm'] != runner.ARMS[0]]
            self.assertEqual(runner.prediction_barrier(reduced, attempts, folder)['complete_fields'], 12)
            (Path(folder)/reduced[0]['path']).write_bytes(b'tampered')
            with self.assertRaises(ValueError): runner.prediction_barrier(reduced, attempts, folder)
            now = [0.]
            monitor = runner.ResourceMonitor(cfg, folder, clock=lambda:now[0],
                process=SimpleNamespace(memory_info=lambda:SimpleNamespace(rss=100)))
            monitor.threadpool_info = lambda:[]; monitor.begin_arm('tree_allocation'); now[0] = 301.
            with self.assertRaises(TimeoutError): monitor.guard()
            monitor.end_arm(); now[0] = 901.
            with self.assertRaises(runner.GlobalBudgetExceeded): monitor.guard()

    def test_frozen_best_copies_original_bytes_and_masked_deviance_identity(self):
        with TemporaryDirectory() as folder:
            cfg, genes = config(), ('GA', 'GB')
            images = {case:image(case) for case in runner.EVAL_SECTIONS}
            historical_fixture(folder, cfg, images, genes)
            cfg['code_pins'] = []
            for relative in runner.REQUIRED_SOURCE_PATHS:
                target = Path(folder)/relative; target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b'constructed source closure')
                cfg['code_pins'].append(pin(folder, relative))
            inventory = [dict(section=case, source_group='source_'+case)
                for case in (*runner.FIT_SECTIONS, *runner.EVAL_SECTIONS)]
            literal = tuple('gene'+str(i) for i in range(128))
            for name, value in [('contract', dict(observed_inventory=inventory)),
                                ('parent_panel', dict(gene_ids=literal, fit_sections=runner.FIT_SECTIONS))]:
                relative = name+'.json'
                (Path(folder)/relative).write_text(json.dumps(value), encoding='utf-8')
                cfg[name] = pin(folder, relative)
            with patch.object(runner, 'freeze_panel', return_value=literal) as headers:
                self.assertEqual(runner.verify_frozen_inputs(cfg, Path(folder))[2], literal)
                self.assertEqual([row['section'] for row in headers.call_args.args[0]], list(runner.FIT_SECTIONS))
                bad_cost = deepcopy(cfg); bad_cost['base_historical_cost']['fit_seconds'] = 2.
                with self.assertRaises(ValueError): runner.verify_frozen_inputs(bad_cost, Path(folder))
            output = Path(folder)/'output'; output.mkdir()
            monitor = runner.ResourceMonitor(cfg, output); monitor.threadpool_info = lambda:[]
            with patch.object(runner.AllocationField, 'load', side_effect=AssertionError('no baseline model load')):
                entries, detail = runner._execute_arm('frozen_best', cfg, Path(folder), output,
                    (), images, genes, runner.FIXED_OPTIONS, monitor)
            self.assertEqual(detail['fit_seconds'], 0.)
            for entry, source in zip(entries, cfg['base_predictions']):
                self.assertEqual((output/entry['path']).read_bytes(), (Path(folder)/source['path']).read_bytes())
                self.assertEqual(entry['model_id'], cfg['base_checkpoint']['sha256'])
            first = entries[0]
            with self.assertRaises(ValueError):
                runner.read_mean_field(output/first['path'], image=images['E1'], genes=tuple(reversed(genes)),
                    model_id=first['model_id'], expected_sha256=first['sha256'])
            with self.assertRaises(ValueError):
                runner.read_mean_field(output/first['path'], image=images['E1'], genes=genes,
                    model_id='wrong-model', expected_sha256=first['sha256'])
            img = image('masked', 3)
            counts = torch.tensor([[0., float('nan'), 3., float('nan')],
                [2., 0., float('nan'), float('nan')],
                [float('nan'), 0., 1., float('nan')]], dtype=torch.float64)
            observation = CountObservation(img.support_ids, ('A', 'zero', 'C', 'absent'), counts,
                ~torch.isnan(counts), runner.ASSAY, runner.SUPPORT, 'constructed masked counts')
            mean = torch.tensor([[1., 2., 1., 3.], [2., 3., 4., 5.], [6., 1., 2., 7.]], dtype=torch.float64)
            result = runner.deviance_decomposition(mean, observation)
            primary = runner.count_metrics(mean, observation, img)['poisson_deviance']
            self.assertAlmostEqual(result['native_deviance'], primary, places=13)
            self.assertAlmostEqual(result['observed_mass_deviance']+result['allocation_deviance'], primary, places=13)
            self.assertEqual(result['per_gene'][1]['allocation_deviance_sum'], 0.)
            self.assertEqual(result['per_gene'][3]['observed_cells'], 0)
            self.assertEqual(result['observed_cells'], 6)
            y = [3., 1.]; mu = [1., 2.]
            expected = 2*sum(a*math.log((a/sum(y))/(b/sum(mu))) for a,b in zip(y,mu))
            self.assertAlmostEqual(result['per_gene'][2]['allocation_deviance_sum'], expected, places=13)

    def test_constructed_harness_sixteen_fields_before_truth_and_global_abort(self):
        genes = tuple('gene'+str(i) for i in range(128))
        images = {case:image(case) for case in (*runner.FIT_SECTIONS, *runner.EVAL_SECTIONS)}
        inventory = {case:dict(section=case, source_group=img.source_group) for case,img in images.items()}
        panel = dict(gene_ids=genes, fit_sections=runner.FIT_SECTIONS)
        with TemporaryDirectory() as folder:
            # Exercise the real model-to-persistence seam without any optimizer
            # step. This catches native-row alignment that a fake cannot cover.
            actual_image = image('actual-constructed', 3)
            actual_counts = CountObservation(actual_image.support_ids, ('GA', 'GB'),
                torch.tensor([[0., 1.], [2., 0.], [1., 3.]], dtype=torch.float64),
                torch.ones((3, 2), dtype=torch.bool), runner.ASSAY, runner.SUPPORT, 'constructed only')
            for mode in ('tree', 'flat'):
                actual = runner.AllocationField._initialized(((actual_image, actual_counts),),
                    replace(runner.FIXED_OPTIONS, mode=mode))
                actual._seal(dict(kind='constructed unoptimized persistence seam',
                    training=dict(steps=0), real_scientific_fit=False))
                actual_path = Path(folder)/(mode+'_unoptimized.npz')
                identity = actual.save(actual_path)
                restored = runner.AllocationField.load(actual_path, expected_sha256=identity)
                predicted = restored.predict(actual_image, ('GB', 'GA'))
                runner.exact_prediction_agreement(actual.predict(actual_image, ('GB', 'GA')), predicted)
                field_path = Path(folder)/(mode+'_field.npz')
                persist_prediction(predicted, field_path, model_id=identity)
                runner.read_mean_field(field_path, image=actual_image, genes=('GB', 'GA'),
                    model_id=identity, expected_sha256=runner.digest(field_path))
            cfg = config(); historical_fixture(folder, cfg, images, genes)
            output, reads = Path(folder)/cfg['output'], []
            def counts(row, img, query, root):
                case = row['section']; reads.append(case)
                if case in runner.EVAL_SECTIONS:
                    barrier = json.loads((output/'prediction_barrier.json').read_text())
                    self.assertFalse(barrier['held_truth_opened'])
                    self.assertEqual(barrier['complete_fields'], 16)
                y = torch.ones((2, len(query)), dtype=torch.float64)
                observed = torch.ones_like(y, dtype=torch.bool); observed[0, 1] = False
                y[0, 0] = 0.; y[~observed] = float('nan')
                return CountObservation(img.support_ids, query, y, observed,
                    runner.ASSAY, runner.SUPPORT, 'constructed raw integers')
            frozen = (inventory, panel, genes, tuple('source_'+s for s in runner.FIT_SECTIONS),
                tuple('source_'+s for s in runner.EVAL_SECTIONS))
            ConstructedAllocation.calls = []
            with patch.object(runner, 'verify_frozen_inputs', return_value=frozen), \
                 patch.object(runner, 'load_cached_image', side_effect=lambda row,*a,**k:images[row['section']]), \
                 patch.object(runner, 'bind_feature_producer', side_effect=lambda value,producer:value), \
                 patch.object(runner, '_counts', side_effect=counts), \
                 patch.object(runner, 'AllocationField', ConstructedAllocation), patch('builtins.print'):
                result = runner.run(cfg, root=folder)
            self.assertEqual(ConstructedAllocation.calls, ['tree', 'flat'])
            self.assertEqual(reads, [*runner.FIT_SECTIONS, *runner.EVAL_SECTIONS])
            self.assertEqual(result['status'], 'COMPLETE')
            self.assertEqual(len(result['metrics']), 16)
            self.assertEqual(len(result['deviance_diagnostics']), 16)
            self.assertEqual(sum(a['cost']['student_updates'] for a in result['training']), 160)
            self.assertTrue(all(a['cost']['teacher_fits'] == 0 for a in result['training']))
            with self.assertRaises(FileExistsError): runner.run(cfg, root=folder)
            abort_root = Path(folder)/'abort'; abort_root.mkdir(); aborted_reads = []
            with patch.object(runner, 'verify_frozen_inputs', return_value=frozen), \
                 patch.object(runner, 'load_cached_image', side_effect=lambda row,*a,**k:images[row['section']]), \
                 patch.object(runner, 'bind_feature_producer', side_effect=lambda value,producer:value), \
                 patch.object(runner, '_counts', side_effect=lambda row,*a:aborted_reads.append(row['section'])), \
                 patch.object(runner, '_execute_arm', side_effect=runner.GlobalBudgetExceeded('constructed global abort')):
                with self.assertRaises(runner.GlobalBudgetExceeded): runner.run(cfg, root=abort_root)
            self.assertEqual(aborted_reads, list(runner.FIT_SECTIONS))
            abort_output = abort_root/cfg['output']
            self.assertFalse((abort_output/'prediction_barrier.json').exists())
            failure = json.loads((abort_output/'result.json').read_text())
            self.assertFalse(failure['held_truth_opened'])
            self.assertEqual(failure['status'], 'FAILED')


if __name__ == '__main__':
    unittest.main(verbosity=2)
