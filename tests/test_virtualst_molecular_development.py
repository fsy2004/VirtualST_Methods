"""Four constructed check groups; no real cohort arrays or model fits."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from virtualst import molecular_development as runner
from virtualst.count_operator import OperatorOptions
from virtualst.data import persist_prediction
from virtualst.model import Prediction
from virtualst.molecular_field import MolecularFieldOptions
from virtualst.observation import CountObservation, ImageCase


torch.set_num_threads(1)


def config():
    pin = dict(path='constructed.json', bytes=1, sha256='0'*64)
    return dict(schema=runner.SCHEMA, date='2026-10-16',
        status='FROZEN_BEFORE_REAL_INTAKE', seed=20261016, arms=list(runner.ARMS),
        fit_sections=list(runner.FIT_SECTIONS), eval_sections=list(runner.EVAL_SECTIONS),
        genes=128, output='work/molecular_development_20261016/constructed',
        contract=pin, parent_panel=pin, base_checkpoint=pin,
        base_predictions=[dict(pin, case=section) for section in runner.EVAL_SECTIONS],
        base_historical_cost=dict(steps=80, fit_seconds=1., source=pin),
        feature_producer=dict(producer='constructed H&E', feature_width=2),
        molecular_options=asdict(MolecularFieldOptions(states=2, hidden_width=2,
            teacher_steps=1, student_steps=1, fourier_width=0)),
        spectral_options=asdict(OperatorOptions(radius=1., steps=1, temperature=1.,
            fourier_width=0, aggregation='mean', seed=20261016)),
        arm_seconds=20, total_seconds=60, rss_bytes=4*1024**3, output_bytes=1024**2)


def image(section, genes=('g0', 'g1')):
    return ImageCase(section, 'source_'+section, ('i0', 'i1'),
        torch.eye(2, dtype=torch.float64), torch.tensor([[0, 1]]),
        runner.ASSAY, runner.SUPPORT, json.dumps(dict(section=section)))


def prediction(case='E1', genes=('g0', 'g1')):
    return Prediction(case, ('i0', 'i1'), genes,
        torch.zeros((2, len(genes)), dtype=torch.float64),
        torch.zeros((2, 1), dtype=torch.float64), dict(constructed=True))


class MolecularDevelopmentChecks(unittest.TestCase):
    def test_fixed_configuration_roles_and_resource_guards(self):
        with TemporaryDirectory() as folder:
            cfg = config()
            runner.validate_config(cfg, root=folder, output=cfg['output'])
            code_pins = []
            for relative in runner.REQUIRED_SOURCE_PATHS:
                source = Path(folder)/relative
                source.parent.mkdir(parents=True, exist_ok=True)
                source.write_bytes(b'constructed execution dependency')
                code_pins.append(dict(path=relative, bytes=source.stat().st_size,
                    sha256=runner.digest(source)))
            runner.verify_source_closure(code_pins)
            (Path(folder)/'src/virtualst/tree_precision.py').write_bytes(b'independent new source')
            runner.verify_pins(folder, code_pins)
            runner.verify_source_closure(code_pins)
            with self.assertRaises(ValueError):
                runner.verify_source_closure(code_pins[:-1])
            changes = [('arms', list(reversed(runner.ARMS))), ('seed', 2),
                ('fit_sections', ['E1', 'B1', 'C1', 'D1']), ('genes', 127),
                ('output', '../escape'), ('arm_seconds', float('inf')),
                ('feature_producer', {})]
            for key, value in changes:
                changed = deepcopy(cfg); changed[key] = value
                with self.subTest(key=key), self.assertRaises(ValueError):
                    runner.validate_config(changed, root=folder)
            for key, value in [('aggregation', 'entropic'), ('fourier_width', 1)]:
                changed = deepcopy(cfg); changed['spectral_options'][key] = value
                with self.subTest(option=key), self.assertRaises(ValueError):
                    runner.validate_config(changed, root=folder)
            inventory = {section:dict(source_group=section) for section in
                (*runner.FIT_SECTIONS, *runner.EVAL_SECTIONS)}
            runner.validate_roles(inventory)
            inventory['E1']['source_group'] = 'A1'
            with self.assertRaises(ValueError):
                runner.validate_roles(inventory)
            now = [0.]
            process = SimpleNamespace(memory_info=lambda:SimpleNamespace(rss=100))
            monitor = runner.ResourceMonitor(cfg, folder, clock=lambda:now[0], process=process)
            monitor.threadpool_info = lambda:[]
            monitor.begin_arm('constructed')
            now[0] = 21.
            with self.assertRaises(TimeoutError): monitor.guard()
            monitor.end_arm(); now[0] = 61.
            with self.assertRaises(runner.GlobalBudgetExceeded): monitor.guard()

    def test_identity_pins_and_exact_prediction_roundtrip(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'field.npz'
            original = prediction()
            persist_prediction(original, path, model_id='constructed')
            pin = dict(path=path.name, bytes=path.stat().st_size, sha256=runner.digest(path))
            runner.verify_pins(folder, [pin])
            runner.compare_historical_prediction(original, path, pin['sha256'])
            runner.exact_prediction_agreement(original, prediction())
            changed = prediction(); changed.state[0, 0] = .1
            with self.assertRaises(ValueError): runner.exact_prediction_agreement(original, changed)
            changed = prediction(); changed.log_mean[0, 0] = .1
            with self.assertRaises(ValueError):
                runner.compare_historical_prediction(changed, path, pin['sha256'])
            with self.assertRaises(ValueError): runner.verify_pins(folder, [dict(pin, path='../escape')])
            path.write_bytes(b'changed')
            with self.assertRaises(ValueError): runner.verify_pins(folder, [pin])

    def test_prediction_barrier_failure_and_source_equal_units(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            attempts = [dict(arm=arm, status='COMPLETE') for arm in runner.ARMS]
            entries = []
            for arm in runner.ARMS:
                for section in runner.EVAL_SECTIONS:
                    path = output/(arm+'_'+section+'.npz')
                    persist_prediction(prediction(section), path, model_id=arm)
                    entries.append(dict(arm=arm, case=section, path=path.name,
                        sha256=runner.digest(path), model_id=arm))
            self.assertEqual(runner.prediction_barrier(entries, attempts, output)['complete_fields'], 20)
            with self.assertRaises(ValueError): runner.prediction_barrier(entries[:-1], attempts, output)
            attempts[0].update(status='FAILED', error='constructed fit failure')
            partial = [entry for entry in entries if entry['arm'] != runner.ARMS[0]]
            self.assertEqual(runner.prediction_barrier(partial, attempts, output)['complete_fields'], 16)
            (output/partial[0]['path']).write_bytes(b'tampered')
            with self.assertRaises(ValueError): runner.prediction_barrier(partial, attempts, output)
        rows = [dict(arm='a', source_group=group, **{key:value for key in runner.METRICS})
            for group, value in [('s1', 1.), ('s1', 3.), ('s2', 8.)]]
        self.assertEqual(runner.source_equal_aggregate(rows)['a']['mean']['count_mse'], 5.)
        tiny = image('fit')
        obs = CountObservation(tiny.support_ids, ('g0', 'g1'),
            torch.tensor([[0., float('nan')], [2., 4.]], dtype=torch.float64),
            torch.tensor([[True, False], [True, True]]), runner.ASSAY, runner.SUPPORT, 'constructed')
        self.assertTrue(torch.allclose(runner.training_constant([(tiny, obs)], ('g0', 'g1'), 1e-8),
            torch.tensor([1., 4.], dtype=torch.float64), rtol=0., atol=1e-15))

    def test_constructed_full_harness_opens_held_counts_only_after_twenty_fields(self):
        genes = tuple('gene'+str(index) for index in range(128))
        panel = dict(gene_ids=genes, anchor_genes=genes[:2], fit_sections=runner.FIT_SECTIONS)
        inventory = {section:dict(section=section, source_group='source_'+section) for section in
            (*runner.FIT_SECTIONS, *runner.EVAL_SECTIONS)}
        images = {section:image(section, genes) for section in inventory}
        base = SimpleNamespace(family='direct_mlp', gene_ids=genes, anchor_genes=genes[:2],
            scaler=SimpleNamespace(fit_groups=tuple('source_'+s for s in runner.FIT_SECTIONS)),
            prior_fit_groups=(), assay=runner.ASSAY, support=runner.SUPPORT,
            requires_grad_=lambda value:None)
        with TemporaryDirectory() as folder:
            cfg = config(); output = Path(folder)/cfg['output']; read_order = []
            def counts(record, img, panel_genes, root):
                section = record['section']; read_order.append(section)
                if section in runner.EVAL_SECTIONS:
                    self.assertTrue((output/'prediction_barrier.json').is_file())
                    barrier = json.loads((output/'prediction_barrier.json').read_text())
                    self.assertFalse(barrier['held_truth_opened'])
                    self.assertEqual(barrier['complete_fields'], 20)
                    self.assertEqual(len(barrier['entries']), 20)
                return CountObservation(img.support_ids, panel_genes,
                    torch.ones((2, len(panel_genes)), dtype=torch.float64),
                    torch.ones((2, len(panel_genes)), dtype=torch.bool),
                    runner.ASSAY, runner.SUPPORT, 'constructed numeric counts')
            def execute(arm, cfg, root, out, training, cases, panel_genes, *unused):
                self.assertEqual(read_order, list(runner.FIT_SECTIONS))
                entries = []
                for section in runner.EVAL_SECTIONS:
                    path = out/(arm+'_'+section+'.npz')
                    persist_prediction(prediction(section, panel_genes), path, model_id=arm)
                    entries.append(dict(arm=arm, case=section, path=path.name,
                        sha256=runner.digest(path), model_id=arm))
                return entries, dict(fit_seconds=0., prediction_seconds=0., cost=dict(constructed=True))
            with patch.object(runner, 'verify_frozen_inputs', return_value=(inventory, panel, genes,
                    tuple('source_'+s for s in runner.FIT_SECTIONS),
                    tuple('source_'+s for s in runner.EVAL_SECTIONS))), \
                 patch.object(runner, 'load_cached_image', side_effect=lambda row,*a,**k:images[row['section']]), \
                 patch.object(runner, 'bind_feature_producer', side_effect=lambda value,producer:value), \
                 patch.object(runner, 'load_model', return_value=base), \
                 patch.object(runner, '_counts', side_effect=counts), \
                 patch.object(runner, '_execute_arm', side_effect=execute), \
                 patch('builtins.print'):
                result = runner.run(cfg, root=folder, output=cfg['output'])
            self.assertEqual(result['status'], 'COMPLETE')
            self.assertEqual(read_order, [*runner.FIT_SECTIONS, *runner.EVAL_SECTIONS])
            self.assertEqual(len(result['metrics']), 20)
            with self.assertRaises(FileExistsError): runner.run(cfg, root=folder)


if __name__ == '__main__':
    unittest.main(verbosity=2)
