"""Finite atomic old-state fitting; actual work counters are never rolled back."""
from contextlib import ExitStack
from copy import deepcopy
import random
import time
import torch
import numpy as np
from .model import rows_from_z


def active_parameters(model, frozen_image=False):
    return [(n, p) for n, p in model.named_parameters()
            if p.requires_grad and not (frozen_image and n.startswith('tail.'))]


def fit(system, cases, *, steps, lr, deadline, frozen_image=False, hook=None):
    model = system.model
    if any(m.training for m in model.modules()):
        raise ValueError('Canonical all-eval policy required')
    if type(steps) is not int or steps < 1 or not 0 < lr < float('inf') or not time.monotonic() < deadline < float('inf'):
        raise ValueError('Finite schedule/deadline required')
    if not cases:
        raise ValueError('Empty fit')
    den = {}
    for case in cases:
        case.validate(model.spec)
        den[case.patient_id] = den.get(case.patient_id, 0) + int(case.observed.sum())
    if min(den.values()) <= 0:
        raise ValueError('Empty patient')
    named = active_parameters(model, frozen_image)
    params = [p for _, p in named]
    optimizer = torch.optim.Adam(params, lr=lr)
    receipt = {'attempts': 0, 'commits': 0, 'rollbacks': 0, 'rows': 0,
               'image_replay_rows': 0, 'losses': [], 'status': 'complete',
               'active_names': [n for n, _ in named],
               'active_parameters': sum(p.numel() for p in params),
               'runtime_trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
               'frozen_image': frozen_image}
    excluded = 0
    if model.spec.mode == 'local':
        excluded = 2*model.spec.width*(model.spec.programs+model.spec.rank)
    receipt['structurally_unused_elements'] = excluded
    receipt['effective_active_parameters'] = receipt['active_parameters']-excluded
    receipt['effective_decoder_parameters'] = sum(p.numel() for n, p in named if n.startswith('core.') and not n.startswith('core.encoder.'))-excluded
    def check():
        if time.monotonic() >= deadline:
            raise TimeoutError('Finite fit deadline')
    for step in range(steps):
        if time.monotonic() >= deadline:
            receipt['status'] = 'partial_deadline'
            break
        old = deepcopy(model.state_dict())
        oldopt = deepcopy(optimizer.state_dict())
        rng = (random.getstate(), torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None, np.random.get_state())
        receipt['attempts'] += 1
        system.ledger.add('joint_attempts')
        model.zero_grad(set_to_none=True)
        try:
            with ExitStack() as stack:
                for bank in {id(c.scene.bank): c.scene.bank for c in cases}.values():
                    stack.enter_context(bank.lease())
                versions = tuple((id(p), p._version) for p in model.parameters())
                total = 0.
                block = system.limits.row_block
                for case in cases:
                    check()
                    scene = case.scene
                    f = model.features(scene, block, detach_chunks=True).detach().requires_grad_(True)
                    check()
                    zg = model.core.encoder(f)
                    z = zg.detach().requires_grad_(True)
                    for start in range(0, len(f), block):
                        check()
                        stop = min(start+block, len(f))
                        mu = rows_from_z(model, z, scene.graph, start, stop)
                        mask = case.observed[start:stop]
                        pred, y = mu[mask], case.counts[start:stop][mask]
                        loss = (pred-y*pred.log()).sum()/den[case.patient_id]/len(den)
                        if not bool(torch.isfinite(loss)):
                            raise FloatingPointError('Loss')
                        loss.backward()
                        total += float(loss.detach())
                        receipt['rows'] += stop-start
                    check()
                    zg.backward(z.grad)
                    if not frozen_image:
                        for start in range(0, len(f), block):
                            check()
                            if versions != tuple((id(p), p._version) for p in model.parameters()):
                                raise ValueError('Old state changed')
                            stop = min(start+block, len(f))
                            value = model.tail(scene.bank.rows(scene.case_id, start, stop))
                            if not torch.equal(value.detach(), f.detach()[start:stop]):
                                raise ValueError('Replay changed')
                            value.backward(f.grad[start:stop])
                            receipt['image_replay_rows'] += stop-start
                if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in params):
                    raise FloatingPointError('Gradient')
                if hook:
                    hook('before_step', model, optimizer, receipt)
                check()
                optimizer.step()
                if hook:
                    hook('after_step', model, optimizer, receipt)
                check()
                if any(not bool(torch.isfinite(p).all()) for p in model.parameters()):
                    raise FloatingPointError('Update')
            check()  # Lease-exit authentication is part of this atomic attempt.
            receipt['commits'] += 1
            system.ledger.add('joint_commits')
            receipt['losses'].append(total)
        except Exception as error:
            model.load_state_dict(old)
            optimizer.load_state_dict(oldopt)
            model.zero_grad(set_to_none=True)
            random.setstate(rng[0]); torch.set_rng_state(rng[1])
            np.random.set_state(rng[3])
            if rng[2] is not None:
                torch.cuda.set_rng_state_all(rng[2])
            receipt['rollbacks'] += 1
            system.ledger.add('joint_rollbacks')
            receipt['status'] = 'partial_deadline' if isinstance(error, TimeoutError) else 'partial_error'
            receipt['error'] = type(error).__name__ + ': ' + str(error)
            break
    receipt['optimizer_state'] = deepcopy(optimizer.state_dict())
    return receipt
