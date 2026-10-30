"""Tiny invented CPU construction checks; never a scientific improvement test.

Run as python -m work.research_hub_20261016.d405_joint_controls_v039_check.
Only writes the two owned result JSON/MD files; receipts append every attempt.
"""
import base64
import copy
from dataclasses import replace
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import traceback

import torch
from torch import nn
from work.research_hub_20261016 import d405_joint_teacher_model as M
from work.research_hub_20261016 import d405_joint_teacher_fit as F
from work.research_hub_20261016 import d405_joint_controls_v039 as C

HERE = Path(__file__).resolve().parent
RESULT = HERE / 'd405_joint_controls_v039_result.json'
MD = HERE / 'd405_joint_controls_v039_result.md'
PINS = {'d405_joint_teacher_model.py': 'f947af59a5ab48c4c875a31aa516f285d522a35843e8a31a271b534ef98b3a67',
        'd405_joint_teacher_fit.py': 'f98e948321bd6752a6892228d0f16461445a67044eaa287aee7b3911dd50c57b'}


def hfield(name, n, shift=0):
    x = torch.sin(torch.arange(n*768, dtype=torch.float32).reshape(n, 768)*.013+shift)*.2
    return M.HField(name, tuple(f'i{i}' for i in range(n)), x,
                    torch.arange(n*2, dtype=torch.float64).reshape(n, 2), 'invented-v039', 'a'*64)


def fixture():
    panel = ('invented_g0', 'invented_g1')
    a = M.TrainingField(hfield('invented_a', 3), 'invented_patient_a', panel,
                        torch.tensor([[0., 2.], [3., float('nan')], [float('nan'), float('nan')]], dtype=torch.float64),
                        torch.tensor([[1, 1], [1, 0], [0, 0]], dtype=torch.bool))
    b = M.TrainingField(hfield('invented_b', 2, 1), 'invented_patient_b', panel,
                        torch.tensor([[1., 0.], [2., 4.]], dtype=torch.float64), torch.ones(2, 2, dtype=torch.bool))
    contract = F.PartitionContract(panel, 'invented-v039', (a.source_id, b.source_id),
                                   ('invented_held_patient',), 'invented patient=source IDs; no real patients')
    return [a, b], contract


class Gate(nn.Module):
    """Independent analytic logits fixture; integrated fit below uses actual H."""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.logits = nn.Parameter(torch.tensor([[.4, -.7], [-.1, .6], [.3, -.2]], dtype=torch.float64))
        self.A = nn.Parameter(torch.tensor([[1., 2.], [3., .5]], dtype=torch.float64))
    def gate_logprob(self, h):
        return self.logits[:len(h.support_ids)].log_softmax(-1)


def nb(y, mu, phi):
    # Independent scalar PMF; no call into the implementation's NB expression.
    p = phi/(phi+mu)
    return math.exp(math.lgamma(y+phi)-math.lgamma(phi)-math.lgamma(y+1)+phi*math.log(p)+y*math.log1p(-p))


def main(receipt):
    torch.set_num_threads(1)
    started = time.perf_counter()
    def check(name, condition, detail=None):
        if time.perf_counter()-started > 60:
            raise RuntimeError('60s invented computation cap exceeded')
        if not bool(condition):
            raise AssertionError(name+': '+str(detail))
        receipt['checks'].append({'name': name, 'status': 'PASS', 'detail': detail})
    def close(a, b, atol=1e-10):
        return torch.allclose(torch.as_tensor(a), torch.as_tensor(b), atol=atol, rtol=1e-10)
    def reject(name, fn):
        try:
            fn()
        except (ValueError, TypeError, RuntimeError):
            check(name, True)
        else:
            check(name, False)
    for name, pin in PINS.items():
        check('frozen dependency '+name, hashlib.sha256((HERE/name).read_bytes()).hexdigest() == pin)
    fields, contract = fixture()
    config = M.ModelConfig(K=2, L=2)
    teacher = M.PrivateCountTeacher(config, 2, contract.fitting_sources)
    with torch.no_grad():
        teacher.base_rho.copy_(torch.tensor([[.2, -.1], [-.3, .8]], dtype=torch.float64))
        teacher.base_log_mean.copy_(torch.tensor([[[.5, 2.], [3., .7]], [[4., 5.], [1.5, 1.]]], dtype=torch.float64).log())
        teacher.base_log_shape.copy_(torch.tensor([[[2., 3.], [1.2, 4.]], [[5., 2.], [3., 6.]]], dtype=torch.float64).log())
    predictor = Gate(config)
    spec = F.FitSpec(initializer_steps=1, outer_steps=1, inner_steps=2, backtracks=3, nnls_sweeps=20)
    t = fields[0]
    f = predictor.gate_logprob(t.h).detach().exp()
    rho, mu, phi = (x.detach() for x in teacher.source_parameters(t.source_id))
    joints = C.marginal_logjoint(teacher, predictor.gate_logprob(t.h), t)
    expected_r = torch.zeros_like(joints)
    expected_nll = 0.
    for i in range(3):
        for g in range(2):
            if not bool(t.observed[i, g]):
                continue
            mass = torch.tensor([[float(f[i,k])*math.exp(float(rho[k,l]))*nb(float(t.counts[i,g]), float(mu[k,l,g]), float(phi[k,l,g]))
                                  for l in range(2)] for k in range(2)], dtype=torch.float64)
            expected_nll -= math.log(float(mass.sum()))
            expected_r[i,g] = mass/mass.sum()
    actual_nll = -torch.logsumexp(joints.flatten(2), -1)[t.observed].sum()
    check('independent scalar NB mixture enumeration', abs(float(actual_nll)-expected_nll) < 1e-11)
    r = C.exact_marginal_posteriors(predictor, teacher, [t])[t.h.field_id]
    check('gene-specific enumerated posterior and exact zero missing slots', close(r, expected_r) and bool((r[~t.observed] == 0).all()))
    observed_r = r.sum(-1)
    expected_logit_gradient = torch.zeros_like(predictor.logits)
    expected_mean_gradient = torch.zeros_like(mu)
    for i in range(3):
        for g in range(2):
            if bool(t.observed[i,g]):
                expected_logit_gradient[i] += f[i]-observed_r[i,g]
                expected_mean_gradient[...,g] += r[i,g]*phi[...,g]*(mu[...,g]-t.counts[i,g])/(phi[...,g]+mu[...,g])
    grad_logits, grad_mean = torch.autograd.grad(actual_nll, [predictor.logits, teacher.base_log_mean])
    check('analytic softmax gate derivative', close(grad_logits, expected_logit_gradient))
    check('analytic log-mean derivative', close(grad_mean, expected_mean_gradient))
    epsilon = 1e-5
    old_shape = float(teacher.base_log_shape[0,0,0])
    values = []
    shape_grad = torch.autograd.grad(-torch.logsumexp(C.marginal_logjoint(teacher, predictor.gate_logprob(t.h), t).flatten(2),-1)[t.observed].sum(), teacher.base_log_shape)[0][0,0,0]
    for direction in (-1, 1):
        with torch.no_grad():
            teacher.base_log_shape[0,0,0] = old_shape+direction*epsilon
        values.append(float(-torch.logsumexp(C.marginal_logjoint(teacher, predictor.gate_logprob(t.h), t).flatten(2),-1)[t.observed].sum()))
    with torch.no_grad():
        teacher.base_log_shape[0,0,0] = old_shape
    check('independent shape central difference', abs(float(shape_grad)-(values[1]-values[0])/(2*epsilon)) < 1e-8)
    changed_counts = t.counts.clone(); changed_counts[0,1] = 12.
    changed = replace(t, counts=changed_counts)
    changed_r = C.exact_marginal_posteriors(predictor, teacher, [changed])[t.h.field_id]
    check('other gene count cannot change fixed-parameter gene0 posterior', close(r[:,0], changed_r[:,0]))
    joint_old = teacher.logjoint(predictor.gate_logprob(t.h), t)[0].flatten().softmax(0)
    joint_new = teacher.logjoint(predictor.gate_logprob(t.h), changed)[0].flatten().softmax(0)
    check('joint latent posterior actually distinguishes control', not close(joint_old, joint_new))
    sentinel_counts = t.counts.clone(); sentinel_counts[~t.observed] = float('inf')
    check('unobserved infinite sentinel excluded', close(C.marginal_logjoint(teacher, predictor.gate_logprob(t.h), replace(t, counts=sentinel_counts)), joints))
    check('allmissing row exact observed teacher NLL zero', float(-torch.logsumexp(joints[2].flatten(1),-1)[t.observed[2]].sum()) == 0.)
    allmissing = replace(t, counts=torch.full_like(t.counts, float('nan')), observed=torch.zeros_like(t.observed))
    all_j = C.marginal_logjoint(teacher, predictor.gate_logprob(t.h), allmissing)
    all_loss = -torch.logsumexp(all_j.flatten(2),-1)[allmissing.observed].sum()
    gg = torch.autograd.grad(all_loss, predictor.logits)[0]
    check('allmissing teacher has no latent self-KL gradient anchor', bool((gg == 0).all()))
    frozen = C.exact_marginal_posteriors(predictor, teacher, fields)
    actual = C.marginal_composite(predictor, teacher, fields, spec)
    bound = C.marginal_composite(predictor, teacher, fields, spec, frozen)
    independent_native = 0.
    independent_teacher = 0.
    for field in fields:
        ff = predictor.gate_logprob(field.h).detach().exp()
        rr, mm, pp = (x.detach() for x in teacher.source_parameters(field.source_id))
        for i in range(len(field.counts)):
            for g in range(2):
                if bool(field.observed[i,g]):
                    yy = float(field.counts[i,g])
                    prediction = sum(float(ff[i,k])*float(predictor.A[g,k]) for k in range(2))
                    independent_native += (prediction-yy)**2/(2*int(field.observed.sum()))
                    mass = sum(float(ff[i,k])*math.exp(float(rr[k,l]))*nb(yy,float(mm[k,l,g]),float(pp[k,l,g])) for k in range(2) for l in range(2))
                    independent_teacher -= math.log(mass)/(2*len(field.counts))
    independent_total = independent_native+spec.alpha*independent_teacher+float(F.predictor_penalty(predictor,spec))+float(F.count_penalty(teacher,spec))
    check('independent source-entry native and full-vector teacher normalization', abs(float(actual)-independent_total) < 1e-11)
    check('complete MM value touches full actual objective', close(actual, bound))
    ga = torch.autograd.grad(actual, list(predictor.parameters())+list(teacher.parameters()))
    gb = torch.autograd.grad(bound, list(predictor.parameters())+list(teacher.parameters()))
    check('complete MM gradient touches full actual objective', all(close(x,y) for x,y in zip(ga,gb)))
    with torch.no_grad():
        predictor.logits[0,0] += .3
        teacher.base_log_mean[0,0,0] += .2
    actual2 = C.marginal_composite(predictor, teacher, fields, spec)
    bound2 = C.marginal_composite(predictor, teacher, fields, spec, frozen)
    new_r = C.exact_marginal_posteriors(predictor, teacher, fields)
    kl = 0.
    sources, vectors, _ = F.denominators(fields)
    for field in fields:
        old = frozen[field.h.field_id][field.observed]
        new = new_r[field.h.field_id][field.observed]
        kl += float((torch.special.xlogy(old, old)-torch.special.xlogy(old, new)).sum())/(len(sources)*vectors[field.source_id])
    check('off-point MM gap equals weighted gene-posterior KL', abs(float(bound2-actual2)-spec.alpha*kl) < 1e-11 and float(bound2-actual2) >= -1e-12)
    malformed = {key:value.clone() for key,value in frozen.items()}; malformed[t.h.field_id][2,0,0,0] = 1.
    reject('missing posterior fabrication rejected', lambda: C.marginal_composite(predictor, teacher, fields, spec, malformed))
    reject('unseen source teacher rejected', lambda: C.marginal_logjoint(teacher, predictor.gate_logprob(t.h), replace(t, source_id='held')))
    reject('held patient partition rejected', lambda: contract.validate(fields+[replace(t, source_id='invented_held_patient')]))
    warm = F.make_warm_start(fields, contract, config, spec)
    warm_copy = copy.deepcopy(warm)
    p1, p2 = F._restore_warm(warm,fields,contract), F._restore_warm(warm,fields,contract)
    s1, s2 = F.seed_count_teacher(p1, fields, spec), F.seed_count_teacher(p2, fields, spec)
    check('same actual initializer predictor and exact teacher parameters', all(torch.equal(x,y) for x,y in zip(p1.state_dict().values(),p2.state_dict().values())) and all(torch.equal(x,y) for x,y in zip(s1.state_dict().values(),s2.state_dict().values())))
    check('same parameter names shapes counts and all regularization budgets', list(s1.state_dict()) == list(teacher.state_dict()) and all(s1.state_dict()[k].shape == teacher.state_dict()[k].shape for k in s1.state_dict()) and sum(p.numel() for p in s1.parameters()) == sum(p.numel() for p in teacher.parameters()))
    output = C.fit_marginal_teacher(fields, contract, warm, spec)
    receipt['finite_fit_trace'] = output['training']['trace']
    receipt['fit_spec'] = output['training']['fit_spec']
    check('bounded full-native composite acceptance and budget', len(output['training']['trace']) == 1 and all(row['actual_observed_composite_after'] <= row['actual_observed_composite_before'] for row in output['training']['trace']) and all(len(step['trials']) <= spec.backtracks for row in output['training']['trace'] for step in row['steps']))
    check('shared warm input remains immutable', all(torch.equal(warm['predictor']['predictor_tensors'][k],warm_copy['predictor']['predictor_tensors'][k]) for k in warm['predictor']['predictor_tensors']))
    real_gradient_step, real_head = C.finite_gradient_step, C.update_A_nnls
    def bad_proposal(parameters, objective, project, step_spec):
        with torch.no_grad():
            for parameter in parameters:
                parameter.fill_(100.)
        project()
        return {'accepted':True, 'deliberately_bad_test_proposal':True}
    try:
        C.finite_gradient_step = bad_proposal
        C.update_A_nnls = lambda *args: {'deliberately_skipped_for_rejection_test':True}
        rejected = C.fit_marginal_teacher(fields, contract, warm, replace(spec,inner_steps=1))
    finally:
        C.finite_gradient_step, C.update_A_nnls = real_gradient_step, real_head
    check('outer full objective rejects harmful proposal', not rejected['training']['trace'][0]['outer_accepted'])
    check('outer rejection restores exact predictor and teacher together', all(torch.equal(rejected['predictor']['predictor_tensors'][k],p1.state_dict()[k]) for k in p1.state_dict()) and all(torch.equal(rejected['training']['private_state']['count_teacher_tensors'][k],s1.state_dict()[k]) for k in s1.state_dict()))
    receipt['deliberate_rejection_trace'] = rejected['training']['trace']
    zero_spec = replace(spec, alpha=0.)
    zero = C.fit_marginal_teacher(fields, contract, warm, zero_spec)
    native = F.fit_native_only(fields, contract, warm, zero_spec)
    check('alpha0 exact native-only branch including finite trajectories', zero['training']['trace'] == native['training']['trace'] and all(torch.equal(zero['predictor']['predictor_tensors'][k],native['predictor']['predictor_tensors'][k]) for k in zero['predictor']['predictor_tensors']))
    newh = hfield('invented_unseen_H_only', 2, 2)
    predicted = M.predict_from_state(output['predictor'], newh)
    query = {'state': output['predictor'], 'h': {'field_id': newh.field_id, 'support_ids': list(newh.support_ids), 'features': newh.features, 'positions': newh.positions, 'feature_identity': newh.feature_identity, 'payload_sha256': newh.payload_sha256}}
    buffer = io.BytesIO(); torch.save(query, buffer)
    child = """import base64,io,sys,torch,json
from work.research_hub_20261016.d405_joint_teacher_model import HField,predict_from_state
torch.set_num_threads(1)
q=torch.load(io.BytesIO(base64.b64decode(sys.stdin.read())),weights_only=True,map_location='cpu')
q['h']['support_ids']=tuple(q['h']['support_ids'])
print(json.dumps(predict_from_state(q['state'],HField(**q['h'])).tolist()))
"""
    child_result = subprocess.run([sys.executable, '-c', child], input=base64.b64encode(buffer.getvalue()).decode(), text=True, capture_output=True, cwd=HERE.parents[1], timeout=25)
    check('fresh process save reload newH source-free prediction', child_result.returncode == 0 and close(torch.tensor(json.loads(child_result.stdout),dtype=torch.float64),predicted), child_result.stderr[-1000:] or None)
    check('deployment schema excludes teacher and count/mask/source maps', set(output['predictor']) == set(warm['predictor']) and 'private_state' not in output['predictor'])
    receipt['compute_seconds'] = time.perf_counter()-started


if __name__ == '__main__':
    receipt = {'schema':'d405.marginal_control.source_check.v1', 'checks':[],
               'status':'RUNNING', 'source_pins':{name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in [*PINS,Path(C.__file__).name,Path(__file__).name]},
               'boundary':'invented tiny CPU tensors only; no real arrays, labels, resources, fits, selection or scientific gain',
               'scientific_goal_status':'UNPROVEN; construction passage does not count as 20 percent real gain'}
    try:
        main(receipt)
        receipt['status'] = 'PASS'
    except Exception:
        receipt['status'] = 'FAIL'
        receipt['failure'] = traceback.format_exc()
    previous = json.loads(RESULT.read_text(encoding='utf-8')) if RESULT.exists() else {'attempts':[]}
    previous['attempts'].append(receipt)
    previous['latest_status'] = receipt['status']
    RESULT.write_text(json.dumps(previous,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    MD.write_text('# D405 same-parameter marginal control construction check\n\n'
                  + f"Latest: {receipt['status']}; {len(receipt['checks'])} targeted invented checks passed. Attempts preserved: {len(previous['attempts'])}.\n\n"
                  + 'Per-gene marginal likelihood removes joint latent coupling with unchanged parameter shapes, shared warm initializer, native head, regularization and finite budgets. Gene posterior is proportional to f_k rho_kl NB_g. The tight MM bound includes frozen entropy and skips unobserved genes entirely.\n\n'
                  + 'The original joint frozen Q includes gate/rho self-KL anchoring for all-missing vectors. This control skips them, as its observed-gene objective requires. Finite MM geometry and trajectories therefore differ; same parameters do not imply identical optimization.\n\n'
                  + 'Native-only, identity-PGF and constant controls retain their original names and APIs. Marginal alpha=0 delegates exactly to native-only. No scientific gain, real fit, panel selection or >=20% endpoint has been measured. See JSON for exact pins, finite fit trace and all failure receipts.\n',encoding='utf-8')
    print(json.dumps({'status':receipt['status'],'checks_passed':len(receipt['checks']),'failure':receipt.get('failure'),'result':str(RESULT)},indent=2))
    sys.exit(0 if receipt['status']=='PASS' else 1)
