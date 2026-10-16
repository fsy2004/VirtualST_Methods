"""Three constructed cached-runner groups; no real-data intake or fits."""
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

from virtualst import projective_development as runner
from virtualst.data import persist_prediction
from virtualst.model import Prediction
from virtualst.observation import ImageCase, CountObservation


torch.set_num_threads(1)


def image(name, n=8):
    return ImageCase(name, 'source_'+name, tuple(name+':'+str(i) for i in range(n)),
        torch.arange(n*2, dtype=torch.float64).reshape(n, 2),
        torch.tensor([[i, i+1] for i in range(n-1)], dtype=torch.long).reshape(-1, 2),
        runner.ASSAY, runner.SUPPORT, 'constructed common H-only producer')


def native(img, genes):
    y = torch.ones((len(img.support_ids), len(genes)), dtype=torch.float64)
    y[0, 0] = 0.
    observed = torch.ones_like(y, dtype=torch.bool)
    observed[1, 1] = False; y[~observed] = float('nan')
    return CountObservation(img.support_ids, genes, y, observed, runner.ASSAY, runner.SUPPORT,
        'constructed masked integer native counts')


def prediction(img, genes):
    return Prediction(img.case_id, img.support_ids, genes,
        torch.zeros((len(img.support_ids), len(genes)), dtype=torch.float64),
        torch.zeros((len(img.support_ids), 0), dtype=torch.float64), dict(constructed=True))


def pin(root, path):
    target = Path(root)/path
    return dict(path=path, bytes=target.stat().st_size, sha256=runner.digest(target))


def config():
    dummy = dict(path='constructed.json', bytes=1, sha256='0'*64)
    return dict(schema=runner.SCHEMA, date='2026-10-16', status='FROZEN_BEFORE_REAL_INTAKE',
        seed=20261016, arms=list(runner.ARMS), fit_sections=list(runner.FIT_SECTIONS),
        fine_sections=list(runner.FINE_SECTIONS), coarse_sections=list(runner.COARSE_SECTIONS),
        eval_sections=list(runner.EVAL_SECTIONS), genes=128, fine_steps=20, second_steps=20,
        projective_options=asdict(runner.FIXED_OPTIONS),
        geometry_options=dict(coarse_cut_depth=2, band_count=3, band_policy=runner.BAND_POLICY),
        feature_producer=dict(producer='constructed', feature_width=2),
        image_intake_metadata=dummy, contract=dummy, parent_panel=dummy, base_checkpoint=dummy,
        base_predictions=[dict(dummy, case=case) for case in runner.EVAL_SECTIONS],
        base_historical_cost=dict(steps=80, trainable_parameters=118456, fit_seconds=1., source=dummy),
        frozen_best_selection=dict(arm='tree_allocation', adaptive_choice=True,
            selection_basis='constructed historical all-four-fine adaptive reference'),
        output='work/projective_development_20261016/run01', **runner.RESOURCE_LIMITS)


class ConstructedStaged:
    """Pure harness fake: no optimizer or real learner is called."""
    def __init__(self, genes, sharing='isolated'):
        self.gene_ids = tuple(genes)
        self.report = dict(fine_checkpoint_parameter_sha256='constructed-common-fine',
            common_fine_checkpoint_parameter_sha256='constructed-common-fine',
            training=dict(steps=20), first_stage=dict(steps=20), second_stage=dict(steps=20), optimizer_reset=True,
            actual_optimizer_updates=0, sharing=sharing)

    def parameters(self): return iter([torch.zeros(5, dtype=torch.float64)])

    def infer(self, case):
        return SimpleNamespace(log_total=torch.full((len(self.gene_ids),),
            math.log(len(case.image.support_ids)), dtype=torch.float64),
            log_child_probability=torch.zeros((len(case.tree.parent)-1, len(self.gene_ids)), dtype=torch.float64))

    def predict(self, case, genes): return prediction(case.image, genes)

    def save(self, path):
        with Path(path).open('xb') as stream:
            np.savez_compressed(stream, genes=np.asarray(self.gene_ids), sharing=np.asarray(self.report['sharing']))
        return runner.digest(path)

    @classmethod
    def load(cls, path, *, expected_sha256):
        assert runner.digest(path) == expected_sha256
        with np.load(path, allow_pickle=False) as saved:
            return cls(tuple(saved['genes'].tolist()), str(saved['sharing']))


class ProjectiveDevelopmentChecks(unittest.TestCase):
    def test_fixed_config_dependency_pins_terminal_barrier_and_finite_budgets(self):
        with TemporaryDirectory() as folder:
            cfg = config(); runner.validate_config(cfg, root=folder)
            for key, value in [('fine_sections', ['A1', 'C1']), ('fine_steps', 21),
                               ('arms', list(reversed(runner.ARMS))), ('total_seconds', 1201),
                               ('output', 'work/projective_development_20261016/run02')]:
                changed = deepcopy(cfg); changed[key] = value
                with self.subTest(key=key), self.assertRaises(ValueError): runner.validate_config(changed, root=folder)
            changed = deepcopy(cfg); changed['projective_options']['weight_decay'] = .0001
            with self.assertRaises(ValueError): runner.validate_config(changed, root=folder)
            changed = deepcopy(cfg); changed['geometry_options']['coarse_cut_depth'] = 3
            with self.assertRaises(ValueError): runner.validate_config(changed, root=folder)
            pins = []
            for relative in runner.REQUIRED_SOURCE_PATHS:
                path = Path(folder)/relative; path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'constructed dependency'); pins.append(pin(folder, relative))
            self.assertEqual(len(pins), 20)
            runner.verify_pins(folder, pins); runner.verify_source_closure(pins)
            with self.assertRaises(ValueError): runner.verify_source_closure(pins[:-1])
            with self.assertRaises(ValueError): runner.verify_source_closure(pins+[pins[0]])
            attempts, entries = [dict(arm=arm, status='COMPLETE') for arm in runner.ARMS], []
            for arm in runner.ARMS:
                for section in runner.EVAL_SECTIONS:
                    path = Path(folder)/(arm+'_'+section+'.npz')
                    persist_prediction(prediction(image(section), ('GA', 'GB')), path, model_id=arm)
                    entries.append(dict(arm=arm, case=section, path=path.name, sha256=runner.digest(path)))
            self.assertEqual(runner.prediction_barrier(entries, attempts, folder)['complete_fields'], 20)
            with self.assertRaises(ValueError): runner.prediction_barrier(entries[:-1], attempts, folder)
            attempts[0].update(status='FAILED', error='constructed terminal failure')
            reduced = [entry for entry in entries if entry['arm'] != runner.ARMS[0]]
            self.assertEqual(runner.prediction_barrier(reduced, attempts, folder)['complete_fields'], 16)
            (Path(folder)/reduced[0]['path']).write_bytes(b'tampered')
            with self.assertRaises(ValueError): runner.prediction_barrier(reduced, attempts, folder)
            now = [0.]
            monitor = runner.ResourceMonitor(cfg, folder, clock=lambda:now[0],
                process=SimpleNamespace(memory_info=lambda:SimpleNamespace(rss=100)))
            monitor.threadpool_info = lambda:[]; monitor.begin_arm('common_fine'); now[0] = 301.
            with self.assertRaises(TimeoutError): monitor.guard()
            monitor.end_arm(); now[0] = 1201.
            with self.assertRaises(runner.GlobalBudgetExceeded): monitor.guard()

    def test_computational_depth_cut_complete_descendant_masks_and_H_only_band_rule(self):
        img, genes = image('constructed'), ('GA', 'GB')
        case = runner.canonical_case(img, runner.band_definitions(3))
        duplicate = runner.canonical_case(img, runner.band_definitions(3))
        self.assertEqual(case.tree.identity(), duplicate.tree.identity())
        self.assertEqual(case.tree.leaf_support_ids, img.support_ids)
        self.assertEqual(case.tree.node_band[0], 0)
        self.assertTrue(all(case.tree.node_band[node] == -1 for node in case.tree.leaf_nodes.tolist()))
        cut = runner.depth_cut(case); self.assertEqual(len(cut), 4)
        counts = native(img, genes)
        fine = runner.frontier_from_native(case, counts)
        self.assertEqual(fine.node_ids, tuple(case.tree.node_ids[node] for node in case.tree.leaf_nodes.tolist()))
        torch.testing.assert_close(fine.counts[fine.observed], counts.counts[counts.observed], atol=0, rtol=0)
        coarse = runner.frontier_from_native(case, counts, coarse=True); coarse.validate(case)
        self.assertEqual(coarse.node_ids, tuple(case.tree.node_ids[node] for node in cut))
        self.assertEqual(int(coarse.observed[:, 1].sum()), 3)
        self.assertTrue(torch.isnan(coarse.counts[~coarse.observed]).all())
        self.assertEqual(float(coarse.counts[:, 0].sum()), float(counts.counts[:, 0].sum()))
        self.assertTrue(all(float(value).is_integer() for value in coarse.counts[coarse.observed]))
        tiny = runner.canonical_case(image('tiny', 3), runner.band_definitions(3))
        self.assertEqual(len(runner.depth_cut(tiny)), 3)  # Shallower terminal leaves remain in the cut.
        with self.assertRaises(ValueError): runner.canonical_case(img, runner.band_definitions(1))
        with TemporaryDirectory() as folder:
            cfg = config()
            metadata = [dict(section=section, nodes=8, feature_width=2)
                for section in (*runner.FIT_SECTIONS, *runner.EVAL_SECTIONS)]
            path = Path(folder)/'image_intake.json'; path.write_text(json.dumps(metadata), encoding='utf-8')
            cfg['image_intake_metadata'] = pin(folder, path.name)
            cfg['code_pins'] = [dict(path=relative) for relative in runner.REQUIRED_SOURCE_PATHS]
            common = ({}, {}, tuple('gene'+str(i) for i in range(128)), (), ())
            with patch.object(runner, 'verify_common_inputs', return_value=common):
                self.assertEqual(runner.verify_frozen_inputs(cfg, Path(folder))[-1], metadata)
                cfg['geometry_options']['band_count'] = 4
                with self.assertRaises(ValueError): runner.verify_frozen_inputs(cfg, Path(folder))

    def test_actual_staged_persistence_and_constructed_twenty_field_harness_before_truth(self):
        definitions = runner.band_definitions(3)
        actual_cases = {section:runner.canonical_case(image(section), definitions) for section in runner.FIT_SECTIONS}
        fine = tuple((actual_cases[s], runner.frontier_from_native(actual_cases[s], native(actual_cases[s].image, ('GA', 'GB'))))
            for s in runner.FINE_SECTIONS)
        coarse = tuple((actual_cases[s], runner.frontier_from_native(actual_cases[s], native(actual_cases[s].image, ('GA', 'GB')), coarse=True))
            for s in runner.COARSE_SECTIONS)
        # Three tiny constructed optimizer updates exercise the actual adapter/
        # staged-model/save/load/native-persistence seam; no scientific fit.
        base = runner.initialize_fine(fine, image_cases=tuple(actual_cases.values()),
            options=runner.FIXED_OPTIONS, fine_steps=1)
        with TemporaryDirectory() as folder:
            for sharing in ('isolated', 'shared'):
                model = runner.fork_stage(base, coarse, sharing=sharing, steps=1, stage='coarse')
                path = Path(folder)/(sharing+'_actual.npz'); identity = model.save(path)
                loaded = runner.StagedProjectiveField.load(path, expected_sha256=identity)
                case = actual_cases['A1']; predicted = loaded.predict(case, ('GB', 'GA'))
                runner.exact_prediction_agreement(model.predict(case, ('GB', 'GA')), predicted)
                target = Path(folder)/(sharing+'_actual_field.npz')
                persist_prediction(predicted, target, model_id=identity)
                runner.read_mean_field(target, image=case.image, genes=('GB', 'GA'), model_id=identity,
                    expected_sha256=runner.digest(target))
                runner._h_only_checks(base, model, actual_cases, protect=sharing == 'isolated')
            cfg = config(); genes = tuple('gene'+str(i) for i in range(128))
            images = {section:image(section) for section in (*runner.FIT_SECTIONS, *runner.EVAL_SECTIONS)}
            history = Path(folder)/'historical'; history.mkdir()
            checkpoint = history/'tree_model.npz'
            with checkpoint.open('xb') as stream: np.savez_compressed(stream, constructed=np.asarray([1.]))
            cfg['base_checkpoint'] = pin(folder, 'historical/tree_model.npz')
            cfg['base_predictions'] = []
            for section in runner.EVAL_SECTIONS:
                target = history/(section+'.npz')
                persist_prediction(prediction(images[section], genes), target, model_id=cfg['base_checkpoint']['sha256'])
                cfg['base_predictions'].append(dict(case=section, **pin(folder, 'historical/'+target.name)))
            inventory = {section:dict(section=section) for section in images}
            metadata = [dict(section=section, nodes=8, feature_width=2) for section in images]
            frozen = (inventory, dict(gene_ids=genes), genes, (), (), metadata)
            output, reads, calls = Path(folder)/cfg['output'], [], []
            def counts(row, img, query, root):
                section = row['section']; reads.append(section)
                if section in runner.EVAL_SECTIONS:
                    barrier = json.loads((output/'prediction_barrier.json').read_text())
                    self.assertFalse(barrier['held_truth_opened']); self.assertEqual(barrier['complete_fields'], 20)
                return native(img, query)
            def initialize(pairs, *, image_cases, options, fine_steps, guard):
                self.assertEqual(tuple(case.image.case_id for case,obs in pairs), runner.FINE_SECTIONS)
                self.assertEqual(tuple(case.image.case_id for case in image_cases), runner.FIT_SECTIONS)
                self.assertEqual(fine_steps, 20); self.assertEqual(options.weight_decay, 0.)
                calls.append('common20'); return ConstructedStaged(genes)
            def fork(common, pairs, *, sharing, steps, stage, guard):
                self.assertEqual(steps, 20)
                self.assertEqual(tuple(case.image.case_id for case,obs in pairs),
                    runner.COARSE_SECTIONS if stage == 'coarse' else runner.FINE_SECTIONS)
                calls.append(sharing+'_'+stage); return ConstructedStaged(genes, sharing)
            def embed(common, *, diagnostic_cases):
                self.assertEqual(tuple(case.image.case_id for case in diagnostic_cases),
                    (*runner.FIT_SECTIONS, *runner.EVAL_SECTIONS))
                return SimpleNamespace(report=dict(embedding=dict(max_abs_log_mean_error=0.,
                    max_abs_log_split_error=0., checked_case_ids=list(images), tolerance=1e-12)))
            with patch.object(runner, 'verify_frozen_inputs', return_value=frozen), \
                 patch.object(runner, 'load_cached_image', side_effect=lambda row,*a,**k:images[row['section']]), \
                 patch.object(runner, 'bind_feature_producer', side_effect=lambda value,producer:value), \
                 patch.object(runner, '_counts', side_effect=counts), \
                 patch.object(runner, 'initialize_fine', side_effect=initialize), \
                 patch.object(runner, 'fork_stage', side_effect=fork), \
                 patch.object(runner, 'embed_shared', side_effect=embed), \
                 patch.object(runner, 'StagedProjectiveField', ConstructedStaged), patch('builtins.print'):
                result = runner.run(cfg, root=folder)
            self.assertEqual(calls, ['common20', 'isolated_fine_only', 'isolated_coarse', 'shared_fine_only', 'shared_coarse'])
            self.assertEqual(reads, [*runner.FIT_SECTIONS, *runner.EVAL_SECTIONS])
            self.assertEqual(result['status'], 'COMPLETE'); self.assertEqual(len(result['metrics']), 20)
            self.assertEqual(result['cost_accounting']['common_fine_updates_charged_once'], 20)
            self.assertEqual(result['cost_accounting']['completed_branch_updates'], 80)
            self.assertTrue(all(a['model_report']['optimizer_reset'] for a in result['training'][:4]))
            for entry, historical in zip(result['predictions'][-4:], cfg['base_predictions']):
                self.assertEqual((output/entry['path']).read_bytes(), (Path(folder)/historical['path']).read_bytes())
            with self.assertRaises(FileExistsError): runner.run(cfg, root=folder)
            abort_root = Path(folder)/'abort'; abort_root.mkdir(); abort_reads = []
            with patch.object(runner, 'verify_frozen_inputs', return_value=frozen), \
                 patch.object(runner, 'load_cached_image', side_effect=lambda row,*a,**k:images[row['section']]), \
                 patch.object(runner, 'bind_feature_producer', side_effect=lambda value,producer:value), \
                 patch.object(runner, '_counts', side_effect=lambda row,img,query,root: (abort_reads.append(row['section']) or native(img, query))), \
                 patch.object(runner, 'initialize_fine', side_effect=runner.GlobalBudgetExceeded('constructed global abort')):
                with self.assertRaises(runner.GlobalBudgetExceeded): runner.run(cfg, root=abort_root)
            self.assertEqual(abort_reads, list(runner.FIT_SECTIONS))
            failure_path = abort_root/cfg['output']/'result.json'
            self.assertFalse(json.loads(failure_path.read_text())['held_truth_opened'])
            self.assertFalse((failure_path.parent/'prediction_barrier.json').exists())


if __name__ == '__main__': unittest.main(verbosity=2)
