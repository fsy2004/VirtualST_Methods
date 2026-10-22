"""Necessary invented A1 behavior contracts, authored without execution.

ROOT alone may execute after all source authors stop. These use the authentic
frozen native backward/global energy as controls and tiny invented RGB/counts.
"""
import copy
from dataclasses import replace
import gc
import math
import time
import unittest
import weakref

import torch

from _energy_fixtures import energy_fixture
from virtualst.native_response_energy_replay_v001.backward import (
    REPLAY_HOOK_STAGE, _RESOURCE_KEYS, _WORK_KEYS, capture_scale_tape,
    native_backward_replay, preflight_energy_resources, replay_scale_case_vjps,
    validate_replay_proof)
from virtualst.native_response_field_v001.operator import global_field_scale
from virtualst.native_response_optimized_v001.learning import native_backward, _residual_case
from virtualst.native_response_optimized_v001.contracts import (
    IncompleteFit, canonical, stable_id, tensor_record)


def _arguments(x, **changes):
    result = {name: x[name] for name in ('tensor_config', 'energy_config', 'config',
        'limits', 'ledger', 'deadline')}
    result.update(changes)
    return result


def _validate(x, proof):
    return validate_replay_proof(proof, tensor_config=x['tensor_config'],
        energy_config=x['energy_config'], config=x['config'], field_spec=x['field_spec'])


def _grads(model):
    return {name: None if p.grad is None else p.grad.detach().clone()
        for name, p in model.named_parameters()}


def _state(x):
    model = x['model']
    return dict(parameters={name: tensor_record(p) for name, p in model.named_parameters()},
        buffers={name: tensor_record(p) for name, p in model.named_buffers()},
        flags={name: p.requires_grad for name, p in model.named_parameters()},
        modes={name: module.training for name, module in model.named_modules()},
        prep=model.prep.identity,
        prepared={cid: pc.identity for cid, pc in x['prepared'].items()})


def _nonzero_context(model):
    with torch.no_grad():
        model.context_weight.copy_(torch.linspace(.27, -.39, model.field_spec.morphotypes,
            dtype=torch.float64))
        model.context_bias.fill_(.18)


class EnergyBackwardContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_full_native_all_parameter_gradients_match_frozen_and_shared_patient_unit(self):
        x = energy_fixture('ebfull', zero_loss_case=True)
        try:
            model = x['model']; _nonzero_context(model); before = _state(x)
            self.assertGreater(model.prep.patient_D['p0'], 0)
            with x['bank'].lease(x['B']), x['session'].lease(x['B'], include_assays=True):
                old_loss, old_reports = native_backward(model, x['prepared'], x['bank'],
                    x['session'], limits=x['limits'], ledger=x['ledger'], deadline=x['deadline'])
                expected = _grads(model); model.zero_grad(set_to_none=True)
                loss, reports, proof = native_backward_replay(model, x['prepared'],
                    x['bank'], x['session'], **_arguments(x))
            self.assertEqual(loss, old_loss)
            self.assertEqual(len(reports), len(old_reports))
            self.assertEqual(_state(x), before)
            for name, parameter in model.named_parameters():
                if expected[name] is None:
                    self.assertIsNone(parameter.grad, name)
                else:
                    torch.testing.assert_close(parameter.grad, expected[name],
                        rtol=2e-8, atol=3e-10, msg=name)
                    self.assertEqual(proof['gradient_records'][name], tensor_record(parameter.grad))
            for name in ('U', 'S', 'W', 'context_weight', 'context_bias',
                    'reader_hidden.weight', 'reader_output.weight', 'background.weight', 'omega_raw'):
                self.assertIsNotNone(expected[name], name)
            self.assertGreater(abs(proof['kappa']), 1e-12)
            self.assertLess(abs(float(model.U.detach()@model.U.grad)),
                2e-7*max(1., float(torch.linalg.vector_norm(model.U.grad))))
            self.assertEqual(proof['nu'], float(model.scale(x['prepared']).detach()))
            rows = {row['case_id']: row for row in proof['cases']}
            self.assertEqual(rows['b0']['denominator'], rows['b1']['denominator'])
            self.assertEqual(rows['b1']['denominator'], 2*(3+2)*x['field_spec'].local_dim)
            # An all-missing native case still contributes its response energy
            # and receives a nonzero scalar seed from other cases' native loss.
            self.assertGreater(rows['b1']['energy'], 0.)
            self.assertNotEqual(rows['b1']['scalar_upstream'], 0.)
            active = [e for e in x['ledger'].events if e['phase'] == 'native_active_set'
                and e.get('case_id') == 'b1']
            self.assertTrue(active); self.assertTrue(all(e['observed'] == 0 for e in active))
            wrong = sum(row['energy']/(2*row['supports']*x['field_spec'].local_dim)
                for row in proof['cases'])
            self.assertFalse(math.isclose(math.sqrt(wrong), proof['nu'], rel_tol=1e-7))
            _validate(x, proof)
            # Plain JSON only: no per-case covector vector/response graph.
            self.assertEqual(canonical(proof), canonical(copy.deepcopy(proof)))
            self.assertEqual(set(proof['resources']), _RESOURCE_KEYS)
            self.assertEqual(set(proof['work']), _WORK_KEYS)
        finally:
            x['engine'].close()

    def test_scalar_tape_matches_exact_original_energy_nu_and_actual_native_kappa(self):
        x = energy_fixture('ebtape')
        try:
            model = x['model']; _nonzero_context(model)
            with torch.no_grad():
                expected = global_field_scale(x['prepared'], model.S, model.U,
                    model.context_weight, model.context_bias, B_case_ids=model.prep.B_case_ids,
                    patient_N=model.prep.patient_N, spec=model.field_spec)
            tape = capture_scale_tape(model, x['prepared'], **_arguments(x))
            self.assertEqual(float(tape.nu.detach()), float(expected))
            self.assertTrue(all(v.is_leaf and v.requires_grad and v.grad_fn is None
                and v.shape == torch.Size([]) for v in tape.leaves.values()))
            self.assertTrue(tape.nu.grad_fn is not None)
            native_nu = tape.nu.detach().clone().requires_grad_(True)
            self.assertIsNot(native_nu, tape.nu)
            with x['bank'].lease(x['B']), x['session'].lease(x['B'], include_assays=True):
                for cid in model.prep.B_case_ids:
                    _residual_case(model, x['prepared'][cid], x['bank'], x['session'],
                        x['limits'], x['ledger'], x['deadline'], native_nu, backward=True)
            kappa = native_nu.grad.detach().clone()
            self.assertTrue(bool(torch.isfinite(kappa))); self.assertNotEqual(float(kappa), 0.)
            torch.autograd.backward(tape.nu, kappa)
            reference_leaves = [torch.tensor(row['energy'], dtype=torch.float64,
                requires_grad=True) for row in tape.rows]
            terms = [leaf/row['denominator'] for leaf, row in zip(reference_leaves, tape.rows)]
            reference_total = terms[0]
            for term in terms[1:]:
                reference_total = reference_total+term
            reference_nu = torch.sqrt(reference_total)
            torch.autograd.backward(reference_nu, kappa)
            for row, leaf in zip(tape.rows, reference_leaves):
                self.assertEqual(float(tape.leaves[row['case_id']].grad), float(leaf.grad))
            replay_scale_case_vjps(model, x['prepared'], tape,
                ledger=x['ledger'], deadline=x['deadline'])
            self.assertEqual([e['case_id'] for e in x['ledger'].events
                if e['phase'] == 'ENERGY_REPLAY_CASE_RETURN'], ['b2', 'b1', 'b0'])
        finally:
            x['engine'].close()

    def test_repeated_root_zero_rhs_complete_native_backward_matches_original(self):
        x = energy_fixture('ebzero', config_changes={'rank': 2})
        try:
            model = x['model']
            with torch.no_grad():
                model.S.zero_()
                model.reader_output.weight.zero_(); model.reader_output.bias.zero_()
                model.background.weight.zero_(); model.background.bias.zero_()
                # Explicit invented accepted prepared state gives exactly zero
                # fixed response, exercising original finite zero-RHS adjoint.
                for pc in x['prepared'].values():
                    pc.fixed.zero_(); pc._identity = stable_id(pc._record())
            with x['bank'].lease(x['B']), x['session'].lease(x['B'], include_assays=True):
                old_loss, _ = native_backward(model, x['prepared'], x['bank'], x['session'],
                    limits=x['limits'], ledger=x['ledger'], deadline=x['deadline'])
                expected = _grads(model); model.zero_grad(set_to_none=True)
                loss, reports, proof = native_backward_replay(model, x['prepared'],
                    x['bank'], x['session'], **_arguments(x))
            self.assertEqual(loss, old_loss)
            self.assertTrue(all(report['complete'] for report in reports))
            self.assertEqual(len(reports), len(x['B']))
            for name, p in model.named_parameters():
                if expected[name] is None:
                    self.assertIsNone(p.grad, name)
                else:
                    torch.testing.assert_close(p.grad, expected[name], rtol=2e-8, atol=3e-10, msg=name)
            _validate(x, proof)
        finally:
            x['engine'].close()

    def test_zero_scalar_seed_and_exact_zero_energy_case_still_reverse_every_case(self):
        x = energy_fixture('ebseed')
        try:
            model = x['model']; C, m, D = (x['field_spec'].morphotypes,
                x['field_spec'].channels, x['field_spec'].global_dim)
            with torch.no_grad():
                pc = x['prepared']['b1']
                pc.inventory.zero_(); pc.inventory[:, 0] = 1.
                pc.summary.copy_(pc.inventory.mean(0)); pc._identity = stable_id(pc._record())
                model.U.zero_()
                model.U[m*D] = 1.  # only self-feature 1; b1 has feature 1 zero
            tape = capture_scale_tape(model, x['prepared'], **_arguments(x))
            by_id = {row['case_id']: row for row in tape.rows}
            self.assertEqual(by_id['b1']['energy'], 0.)
            self.assertGreater(float(tape.nu.detach()), 1e-8)
            torch.autograd.backward(tape.nu, torch.zeros((), dtype=torch.float64))
            replay_scale_case_vjps(model, x['prepared'], tape,
                ledger=x['ledger'], deadline=x['deadline'])
            self.assertEqual(tape.work.values['replay_attempts'], 3)
            self.assertEqual(tape.work.values['replay_returns'], 3)
            self.assertTrue(all(row['scalar_upstream'] == 0. for row in tape.rows))
            self.assertEqual(by_id['b1']['replayed_energy'], 0.)
            for name in ('U', 'S', 'context_weight', 'context_bias'):
                value = getattr(model, name).grad
                self.assertIsNotNone(value, name)
                self.assertTrue(torch.equal(value, torch.zeros_like(value)), name)
        finally:
            x['engine'].close()

    def test_saved_tensor_lifetimes_allow_at_most_one_energy_replay_case_graph(self):
        x = energy_fixture('eblife')
        try:
            ledger = x['ledger']; refs = {}; entries = []; unpacked = []
            class Capsule:
                def __init__(self, value, case_id):
                    self.value = value.detach(); self.case_id = case_id
            def active_case():
                for event in reversed(ledger.events):
                    if event['phase'] == 'ENERGY_REPLAY_CASE_ENTRY':
                        return event['case_id']
                    if event['phase'] == 'ENERGY_REPLAY_CASE_RETURN':
                        return None
                return None
            def pack(value):
                cid = active_case(); box = Capsule(value, cid)
                if cid is not None:
                    refs.setdefault(cid, []).append(weakref.ref(box))
                    alive = {case for case, rows in refs.items() if any(ref() is not None for ref in rows)}
                    self.assertLessEqual(len(alive), 1, str(alive))
                return box
            def unpack(box):
                if box.case_id is not None:
                    unpacked.append(box.case_id)
                return box.value
            def hook(stage, cid, model):
                self.assertEqual(stage, REPLAY_HOOK_STAGE); gc.collect()
                self.assertFalse(any(ref() is not None for rows in refs.values() for ref in rows))
                entries.append(cid)
            with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
                tape = capture_scale_tape(x['model'], x['prepared'], **_arguments(x))
                self.assertFalse(refs)  # capture creates only scalar-tape saved state
                del tape
                with x['bank'].lease(x['B']), x['session'].lease(x['B'], include_assays=True):
                    _, _, proof = native_backward_replay(x['model'], x['prepared'],
                        x['bank'], x['session'], replay_hook=hook, **_arguments(x))
            gc.collect()
            self.assertEqual(entries, ['b2', 'b1', 'b0'])
            self.assertEqual(set(refs), set(x['B'])); self.assertEqual(set(unpacked), set(x['B']))
            self.assertFalse(any(ref() is not None for rows in refs.values() for ref in rows))
            _validate(x, proof)
        finally:
            x['engine'].close()

    def test_receiver_nuisance_array_rejects_before_any_field_guard_or_capture(self):
        x = energy_fixture('ebbound', config_changes={'fixed_channels': 16, 'learned_channels': 16},
            max_array_bytes=50000)
        try:
            edges = max(pc.graph['sender'].numel() for pc in x['prepared'].values())
            channels = x['config'].m
            self.assertGreater(8*edges*channels*(channels+3), x['limits'].max_array_bytes)
            # Same NEW receiver E*m*(m+3) admission regression as the frozen
            # tensor fix. Domain corruption proves shape rejection occurs first.
            with torch.no_grad():
                x['model'].U.zero_()
            with self.assertRaises(IncompleteFit) as caught:
                capture_scale_tape(x['model'], x['prepared'], **_arguments(x))
            self.assertEqual(caught.exception.reason, 'INCOMPLETE_TENSOR_BUDGET')
            self.assertEqual(x['ledger'].counts.get('energy_replay_capture_attempts', 0), 0)
            self.assertEqual(x['ledger'].counts.get('energy_replay_fingerprint_attempts', 0), 0)
        finally:
            x['engine'].close()

    def test_exact_extra_reserve_edge_and_total_resident_bound_precede_value_guard(self):
        x = energy_fixture('ebextra')
        try:
            resources = preflight_energy_resources(x['model'], x['prepared'], **_arguments(x))
            exact = replace(x['energy_config'], max_extra_bytes=resources['extra_reserved_bytes'])
            admitted = preflight_energy_resources(x['model'], x['prepared'],
                **_arguments(x, energy_config=exact))
            self.assertEqual(admitted['extra_reserved_bytes'], exact.max_extra_bytes)
            with torch.no_grad():
                x['model'].U.zero_()
            with self.assertRaises(IncompleteFit) as caught:
                capture_scale_tape(x['model'], x['prepared'], **_arguments(x,
                    energy_config=replace(exact, max_extra_bytes=exact.max_extra_bytes-1)))
            self.assertEqual(caught.exception.reason, 'INCOMPLETE_ENERGY_REPLAY_BUDGET')
            limited = replace(x['tensor_config'], max_resident_bytes=resources['total_reserved_bytes']-1)
            with self.assertRaises(IncompleteFit) as total:
                capture_scale_tape(x['model'], x['prepared'], **_arguments(x, tensor_config=limited))
            self.assertEqual(total.exception.reason, 'INCOMPLETE_ENERGY_REPLAY_BUDGET')
            self.assertEqual(x['ledger'].counts.get('energy_replay_fingerprint_attempts', 0), 0)
        finally:
            x['engine'].close()

    def test_prepared_guard_rejects_mutation_before_capture_response(self):
        x = energy_fixture('ebguard')
        try:
            with torch.no_grad():
                x['prepared']['b2'].nuisance[0, 0, 0] += .01
            with self.assertRaisesRegex(ValueError, 'Prepared full-case state changed'):
                capture_scale_tape(x['model'], x['prepared'], **_arguments(x))
            self.assertEqual(x['ledger'].counts.get('energy_replay_capture_attempts', 0), 0)
        finally:
            x['engine'].close()

    def test_replay_parameter_mutation_rejects_before_first_case_and_keeps_failure_metadata(self):
        x = energy_fixture('ebmut')
        try:
            def hook(stage, cid, model):
                self.assertEqual(stage, REPLAY_HOOK_STAGE)
                with torch.no_grad():
                    model.context_bias.add_(.01)
            with x['bank'].lease(x['B']), x['session'].lease(x['B'], include_assays=True):
                with self.assertRaisesRegex(ValueError, 'old parameters') as caught:
                    native_backward_replay(x['model'], x['prepared'], x['bank'],
                        x['session'], replay_hook=hook, **_arguments(x))
            receipt = caught.exception.energy_replay_receipt
            self.assertFalse(receipt['complete']); self.assertEqual(receipt['failure_phase'], 'replay_identity')
            self.assertEqual(receipt['work']['replay_attempts'], 0)
            self.assertEqual(receipt['work']['native_returns'], 3)
            self.assertEqual(sum(e['phase'] == 'ENERGY_REPLAY_FAILURE'
                for e in x['ledger'].events), 1)
            canonical(receipt)
        finally:
            x['engine'].close()

    def test_late_case_original_exception_and_partial_returns_are_retained(self):
        x = energy_fixture('eblate')
        try:
            sentinel = RuntimeError('invented last-energy-case failure')
            def hook(stage, cid, model):
                if cid == 'b0':
                    raise sentinel
            with x['bank'].lease(x['B']), x['session'].lease(x['B'], include_assays=True):
                with self.assertRaises(RuntimeError) as caught:
                    native_backward_replay(x['model'], x['prepared'], x['bank'],
                        x['session'], replay_hook=hook, **_arguments(x))
            self.assertIs(caught.exception, sentinel)
            receipt = sentinel.energy_replay_receipt
            self.assertEqual(receipt['failure_phase'], 'replay_hook')
            self.assertEqual(receipt['work']['replay_returns'], 2)
            self.assertEqual([r['case_id'] for r in receipt['cases'] if r['replayed_energy'] is not None], ['b1', 'b2'])
            self.assertTrue(any(e['phase'] == 'ENERGY_REPLAY_FAILURE'
                and e['failure_phase'] == 'replay_hook' for e in x['ledger'].events))
        finally:
            x['engine'].close()

    def test_deadline_from_replay_hook_retains_original_timeout_and_no_case_return(self):
        x = energy_fixture('ebtime')
        try:
            def hook(stage, cid, model):
                raise TimeoutError('invented replay deadline')
            with x['bank'].lease(x['B']), x['session'].lease(x['B'], include_assays=True):
                with self.assertRaisesRegex(TimeoutError, 'invented replay deadline') as caught:
                    native_backward_replay(x['model'], x['prepared'], x['bank'],
                        x['session'], replay_hook=hook, **_arguments(x))
            self.assertEqual(caught.exception.energy_replay_receipt['work']['replay_returns'], 0)
            self.assertEqual(sum(e['phase'] == 'ENERGY_REPLAY_FAILURE'
                for e in x['ledger'].events), 1)
            with self.assertRaises(TimeoutError):
                preflight_energy_resources(x['model'], x['prepared'],
                    **_arguments(x, deadline=time.monotonic()-1.))
        finally:
            x['engine'].close()

    def test_closed_proof_rejects_crossfield_and_type_tampering_without_model_or_io(self):
        x = energy_fixture('ebproof')
        try:
            with x['bank'].lease(x['B']), x['session'].lease(x['B'], include_assays=True):
                _, _, proof = native_backward_replay(x['model'], x['prepared'],
                    x['bank'], x['session'], **_arguments(x))
            _validate(x, proof)
            def change(path, value):
                corrupt = copy.deepcopy(proof); node = corrupt
                for key in path[:-1]:
                    node = node[key]
                node[path[-1]] = value
                with self.subTest(path=path), self.assertRaises((ValueError, TypeError)):
                    _validate(x, corrupt)
            change(('cases', 0, 'denominator'), proof['cases'][0]['denominator']+1)
            change(('cases', 1, 'replayed_energy'), proof['cases'][1]['energy']+.001)
            change(('cases', 0, 'scalar_upstream'), proof['cases'][0]['scalar_upstream']+.01)
            change(('old_state', 'patient_N', 'p0'), 3)
            change(('resources', 'scalar_tape_bytes'), True)
            change(('work', 'native_returns'), 2)
            change(('gradient_records', 'U'), None)
            change(('old_state', 'source_pins', 0, 'bytes'), 2**63)
            change(('nu',), proof['nu']*1.01)
            change(('qualifications',), [])
            change(('complete',), 1)
            corrupt = copy.deepcopy(proof); corrupt['undocumented'] = 1
            with self.assertRaises(ValueError):
                _validate(x, corrupt)
        finally:
            x['engine'].close()
