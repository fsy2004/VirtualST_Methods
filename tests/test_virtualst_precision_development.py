"""Three constructed runner groups; no scientific data or fits."""
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from virtualst import precision_development as runner
from virtualst.data import persist_prediction
from virtualst.model import Prediction
from virtualst.molecular_circuit import CircuitState
from virtualst.observation import ImageCase, CountObservation
from virtualst.tree_precision import compile_precision


torch.set_num_threads(1)


def config():
    pin = dict(path='constructed.json', bytes=1, sha256='0'*64)
    return dict(schema=runner.SCHEMA, date='2026-10-16', status='FROZEN_BEFORE_REAL_INTAKE',
        seed=20261016, arms=list(runner.ARMS), fit_sections=list(runner.FIT_SECTIONS),
        eval_sections=list(runner.EVAL_SECTIONS), genes=128,
        molecular_options=asdict(runner.FIXED_OPTIONS), geometry_options=runner.GEOMETRY_OPTIONS.copy(),
        feature_producer=dict(producer='constructed H&E', feature_width=2),
        output='work/precision_development_20261016/constructed',
        contract=pin, parent_panel=pin, base_checkpoint=pin,
        base_predictions=[dict(pin, case=section) for section in runner.EVAL_SECTIONS],
        base_historical_cost=dict(steps=80, fit_seconds=21.275270600001022,
            trainable_parameters=60830, source=pin), **runner.RESOURCE_LIMITS)


def prediction(case, genes=('GA', 'GB')):
    return Prediction(case, (case+':0', case+':1'), genes,
        torch.zeros((2, len(genes)), dtype=torch.float64),
        torch.zeros((2, 1), dtype=torch.float64), dict(constructed=True))


@dataclass(frozen=True)
class ConstructedGeometry:
    operators: dict
    sha256: str = 'constructed-geometry'
    teacher_folds: tuple = ()

    @property
    def cost(self):
        return dict(teacher_fits=4, teacher_updates=160, teacher_fit_seconds=0.,
            teacher_parameter_updates=0, geometry_compile_seconds=0.)

    def validate(self, pairs, options):
        return self


def geometry():
    state = CircuitState(torch.tensor([.4, .6], dtype=torch.float64).log(),
        torch.tensor([[[.8, .2], [.3, .7]], [[.6, .4], [.2, .8]]], dtype=torch.float64).log(),
        torch.tensor([[[1., 2.], [3., 1.]], [[2., 1.], [1., 4.]]], dtype=torch.float64).log(),
        torch.tensor([-1, 0, 0]), torch.tensor([1, 2]))
    return ConstructedGeometry(dict(case=compile_precision(state,
        torch.tensor([[True, False], [True, True]]), diagonal_floor=1., innovation_ridge=0.)))


class PrecisionDevelopmentChecks(unittest.TestCase):
    def test_config_closure_resource_and_prediction_barrier(self):
        with TemporaryDirectory() as folder:
            cfg = config(); runner.validate_config(cfg, root=folder, output=cfg['output'])
            for key, value in [('genes', 127), ('arms', list(reversed(runner.ARMS))),
                               ('arm_seconds', 301), ('output', '../escape')]:
                changed = deepcopy(cfg); changed[key] = value
                with self.subTest(key=key), self.assertRaises(ValueError):
                    runner.validate_config(changed, root=folder)
            changed = deepcopy(cfg); changed['geometry_options']['diagonal_floor'] = 1e-8
            with self.assertRaises(ValueError): runner.validate_config(changed, root=folder)
            pins = []
            for relative in runner.REQUIRED_SOURCE_PATHS:
                target = Path(folder)/relative; target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b'constructed dependency')
                pins.append(dict(path=relative, bytes=target.stat().st_size, sha256=runner.digest(target)))
            (Path(folder)/'src/virtualst/unrelated_next_algorithm.py').write_bytes(b'independent')
            runner.verify_pins(folder, pins); runner.verify_source_closure(pins)
            self.assertEqual(len(runner.REQUIRED_SOURCE_PATHS), 18)
            with self.assertRaises(ValueError): runner.verify_source_closure(pins[:-1])
            now = [0.]
            monitor = runner.ResourceMonitor(cfg, folder, clock=lambda:now[0],
                process=SimpleNamespace(memory_info=lambda:SimpleNamespace(rss=100)))
            monitor.threadpool_info = lambda:[]; monitor.begin_arm('geometry'); now[0] = 301.
            with self.assertRaises(TimeoutError): monitor.guard()
            monitor.end_arm(); now[0] = 1201.
            with self.assertRaises(runner.GlobalBudgetExceeded): monitor.guard()
            attempts = [dict(arm=arm, status='COMPLETE') for arm in runner.ARMS]
            entries = []
            for arm in runner.ARMS:
                for section in runner.EVAL_SECTIONS:
                    target = Path(folder)/(arm+'_'+section+'.npz')
                    persist_prediction(prediction(section), target, model_id=arm)
                    entries.append(dict(arm=arm, case=section, path=target.name,
                        sha256=runner.digest(target), model_id=arm))
            self.assertEqual(runner.prediction_barrier(entries, attempts, folder)['complete_fields'], 20)
            with self.assertRaises(ValueError): runner.prediction_barrier(entries[:-1], attempts, folder)
            attempts[0].update(status='FAILED', error='constructed failure')
            reduced = [entry for entry in entries if entry['arm'] != runner.ARMS[0]]
            self.assertEqual(runner.prediction_barrier(reduced, attempts, folder)['complete_fields'], 16)
            (Path(folder)/reduced[0]['path']).write_bytes(b'tampered')
            with self.assertRaises(ValueError): runner.prediction_barrier(reduced, attempts, folder)

    def test_geometry_snapshot_preserves_all_tensor_bits_and_static_structure(self):
        fixed = geometry()
        with TemporaryDirectory() as folder:
            receipt = runner.save_geometry_snapshot(fixed, folder)
            description = json.loads((Path(folder)/receipt['structure_path']).read_text())
            verified = runner.verify_geometry_snapshot(fixed, Path(folder)/receipt['path'],
                expected_sha256=receipt['sha256'], metadata=description)
            self.assertGreater(verified['arrays'], 20)
            self.assertEqual(verified['geometry_sha256'], fixed.sha256)
            self.assertIn('not implemented', description['loader_claim'])
            self.assertTrue(any('_topology' in entry['path'] for entry in description['arrays']))
            self.assertTrue(any('_gains' in entry['path'] for entry in description['arrays']))
            fixed.operators['case'].mean[0, 0] += 1.
            with self.assertRaises(ValueError):
                runner.verify_geometry_snapshot(fixed, Path(folder)/receipt['path'],
                    expected_sha256=receipt['sha256'], metadata=description)
            (Path(folder)/receipt['path']).write_bytes(b'changed archive')
            with self.assertRaises(ValueError):
                runner.verify_geometry_snapshot(fixed, Path(folder)/receipt['path'],
                    expected_sha256=receipt['sha256'], metadata=description)

    def test_constructed_harness_prepares_once_and_persists_twenty_before_truth(self):
        genes = tuple('gene'+str(index) for index in range(128))
        inventory = {section:dict(section=section, source_group='source_'+section)
            for section in (*runner.FIT_SECTIONS, *runner.EVAL_SECTIONS)}
        panel = dict(gene_ids=genes, fit_sections=runner.FIT_SECTIONS)
        images = {section:ImageCase(section, row['source_group'], (section+':0', section+':1'),
            torch.eye(2, dtype=torch.float64), torch.tensor([[0, 1]]), runner.ASSAY, runner.SUPPORT,
            json.dumps(dict(section=section))) for section, row in inventory.items()}
        fixed = geometry()
        base = SimpleNamespace(gene_ids=genes, fit_groups=tuple('source_'+s for s in runner.FIT_SECTIONS),
            assay=runner.ASSAY, support=runner.SUPPORT, report=dict(teaching=False),
            options=runner.FIXED_OPTIONS, parameters=lambda:iter([torch.zeros(60830)]),
            requires_grad_=lambda value:None)
        with TemporaryDirectory() as folder:
            cfg = config(); output = Path(folder)/cfg['output']; reads = []; seen_geometry = []
            def counts(record, img, query, root):
                section = record['section']; reads.append(section)
                if section in runner.EVAL_SECTIONS:
                    barrier = json.loads((output/'prediction_barrier.json').read_text())
                    self.assertFalse(barrier['held_truth_opened'])
                    self.assertEqual(barrier['complete_fields'], 20)
                    self.assertEqual(len(barrier['entries']), 20)
                return CountObservation(img.support_ids, query,
                    torch.ones((2, len(query)), dtype=torch.float64),
                    torch.ones((2, len(query)), dtype=torch.bool),
                    runner.ASSAY, runner.SUPPORT, 'constructed counts')
            def execute(arm, cfg, root, out, training, cases, query, baseline, options, cache, monitor):
                self.assertEqual(reads, list(runner.FIT_SECTIONS))
                seen_geometry.append(cache)
                entries = []
                for section in runner.EVAL_SECTIONS:
                    target = out/(arm+'_'+section+'.npz')
                    persist_prediction(prediction(section, query), target, model_id=arm)
                    entries.append(dict(arm=arm, case=section, path=target.name,
                        sha256=runner.digest(target), model_id=arm))
                return entries, dict(fit_seconds=0., cost=dict(constructed=True))
            with patch.object(runner, 'verify_frozen_inputs', return_value=(inventory, panel, genes,
                    tuple('source_'+s for s in runner.FIT_SECTIONS),
                    tuple('source_'+s for s in runner.EVAL_SECTIONS))), \
                 patch.object(runner, 'load_cached_image', side_effect=lambda row,*a,**k:images[row['section']]), \
                 patch.object(runner, 'bind_feature_producer', side_effect=lambda value,producer:value), \
                 patch.object(runner.MolecularField, 'load', return_value=base), \
                 patch.object(runner, '_counts', side_effect=counts), \
                 patch.object(runner, 'prepare_crossfit_geometry', return_value=fixed) as prepare, \
                 patch.object(runner, '_execute_arm', side_effect=execute), patch('builtins.print'):
                result = runner.run(cfg, root=folder, output=cfg['output'])
            prepare.assert_called_once()
            self.assertTrue(all(cache is fixed for cache in seen_geometry))
            self.assertEqual(result['status'], 'COMPLETE')
            self.assertEqual(result['geometry_stage']['cost']['teacher_fits'], 4)
            self.assertEqual(result['geometry_stage']['cost']['teacher_updates'], 160)
            self.assertEqual(result['cost_accounting']['shared_teacher_fits_charged'], 4)
            self.assertEqual(result['cost_accounting']['shared_teacher_updates_charged'], 160)
            self.assertEqual(sum(result['cost_accounting']['per_arm_new_teacher_fits'].values()), 0)
            self.assertEqual(len(result['metrics']), 20)
            self.assertEqual(reads, [*runner.FIT_SECTIONS, *runner.EVAL_SECTIONS])
            with self.assertRaises(FileExistsError): runner.run(cfg, root=folder)


if __name__ == '__main__':
    unittest.main(verbosity=2)
