"""Bounded synthetic interface/oracle checks. No original/model inputs loaded."""
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import time
import torch
from work.research_hub_20261016.d406_adaptive_native_head_v041 import refit_native_head, HeadIncomplete

HERE = Path(__file__).resolve().parent
COMMIT = '1ad65b5d51652b9d38cbeb6e5b4e93ed2165a41d'
FROZEN_PATH = 'work/research_hub_20261016/d405_countfield_whole_v040.py'
OLD_SHA = '0d02c7b18083d45db65a950db4bff28d5f8eba25ad0e6e2609c31be3a18d885a'
CERT_SHA = 'a5bf44d4492332030662c0493dd8115e1918a86cea9b7bde9659fd70a54e3f13'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def oracle(zs, ys, ms, ids, weights, ridge, upper):
    """Independent exhaustive active sets; objective always direct masked SSE."""
    G, K = ys[0].shape[1], zs[0].shape[1]
    out = torch.zeros(K, G, dtype=torch.float64)
    losses = []
    for g in range(G):
        x = torch.cat([z[m[:, g]] * weights[s]**.5 for z, m, s in zip(zs, ms, ids)])
        y = torch.cat([v[m[:, g], g] * weights[s]**.5 for v, m, s in zip(ys, ms, ids)])
        best = float('inf')
        for state in itertools.product((0, 1, 2), repeat=K):
            # 0 lower, 1 free, 2 upper
            a = torch.tensor([upper if t == 2 else 0. for t in state], dtype=torch.float64)
            free = [i for i, t in enumerate(state) if t == 1]
            if free:
                xf = x[:, free]
                a[free] = torch.linalg.lstsq(torch.cat((xf, (ridge/G)**.5*torch.eye(len(free), dtype=torch.float64))),
                    torch.cat((y-x@a, torch.zeros(len(free), dtype=torch.float64)))).solution
            if bool(((a < -1e-10) | (a > upper+1e-10)).any()):
                continue
            a.clamp_(0, upper)
            loss = float((x@a-y).square().sum() + ridge/G*a.square().sum())
            if loss < best:
                best, best_a = loss, a.clone()
        losses.append(best)
        out[:, g] = best_a
    return out, sum(losses)


def loss(zs, ys, ms, ids, weights, a, ridge):
    return sum(weights[s]*float(torch.where(m, z@a-y, 0.).square().sum())
               for z, y, m, s in zip(zs, ys, ms, ids)) + ridge/a.shape[1]*float(a.square().sum())


def run():
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(406)
    assert torch.get_num_threads() == 1
    frozen_before = subprocess.check_output(['git', 'show', COMMIT+':'+FROZEN_PATH], cwd=HERE.parent.parent)
    cert_before = (HERE/'d405_native_certificates_v040.py').read_bytes()
    assert sha(frozen_before) == OLD_SHA and sha(cert_before) == CERT_SHA
    passed = []
    def record(name):
        passed.append(name)
    # Actual supported package entry, fresh interpreter, root-only PYTHONPATH.
    root = HERE.parent.parent
    environment = dict(os.environ, PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE='1')
    subprocess.run([os.sys.executable, '-B', '-c',
        'from work.research_hub_20261016.d406_adaptive_native_head_v041 import refit_native_head; assert callable(refit_native_head)'],
        cwd=root, env=environment, check=True, capture_output=True)
    record('fresh_subprocess_canonical_package_import_ROOT_only_PYTHONPATH')
    def reject(fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError('guard failed')
    for K in (2, 3):
        zs = [torch.softmax(torch.randn(n, K, dtype=torch.float64), 1) for n in (19, 11, 9)]
        ys = [torch.randint(0, 10, (n, 7)).double() for n in (19, 11, 9)]
        ms = [torch.rand(n, 7) > .2 for n in (19, 11, 9)]
        ys[0][0, 0] = 0.; ms[0][0, 0] = True
        for y, m in zip(ys, ms):
            y[~m] = float('nan')
        ids, weights = ['S1', 'S2', 'S1'], {'S1': .017, 'S2': .083}
        kwargs = dict(ridge=.3, upper=3., gene_block=3)
        optimum, best = oracle(zs, ys, ms, ids, weights, .3, 3.)
        a, summary = refit_native_head(zs, ys, ms, ids, weights, **kwargs)
        delta = loss(zs, ys, ms, ids, weights, a, .3)-best
        assert -1e-10 <= delta <= summary['guarded_excess_upper_bound']+1e-10
        assert summary['status'] == 'HEAD_ADEQUATE' and summary['aggregate_normalized'] <= 1e-4
        assert summary['maximum_output_normalized'] <= 1e-3
        assert summary['guarded_excess_upper_bound'] <= .001*summary['raw_risk_scale']
        assert summary['observed_entries'] == sum(int(m.sum()) for m in ms)
        assert a.shape == (K, 7) and a.dtype == torch.float64 and a.device.type == 'cpu'
        assert all(b['certificate_probes'][0] == 0 for b in summary['blocks'])
        record(f'K{K}_exhaustive_active_set_direct_SSE_bound_all_criteria')
        warm_before = optimum.clone()
        warm, ws = refit_native_head(zs, ys, ms, ids, weights, warm=optimum, **kwargs)
        assert ws['total_sweeps'] == 0 and torch.equal(optimum, warm_before)
        assert abs(loss(zs, ys, ms, ids, weights, warm, .3)-best) < 1e-9
        record(f'K{K}_constrained_optimum_warm_immediate_exit_input_unchanged')
        for block in (1, 7):
            b, bs = refit_native_head(zs, ys, ms, ids, weights, warm=optimum, **dict(kwargs, gene_block=block))
            assert torch.allclose(b, warm, atol=1e-10, rtol=0) and bs['total_sweeps'] == 0
            assert abs(bs['raw_risk_scale']-ws['raw_risk_scale']) < 1e-10
        record(f'K{K}_block_partition_same_objective_warm_solution')
        scaled, ss = refit_native_head(zs, ys, ms, ids, {s: 13*w for s, w in weights.items()}, warm=optimum, **dict(kwargs, ridge=13*.3))
        assert torch.allclose(scaled, warm, atol=1e-10, rtol=0)
        assert abs(ss['raw_risk_scale']/ws['raw_risk_scale']-13) < 1e-10
        record(f'K{K}_weights_ridge_common_scaling')
        supplied, rs = refit_native_head(zs, ys, ms, ids, weights, warm=optimum, raw_risk_scale=ws['raw_risk_scale'], **kwargs)
        reject(lambda: refit_native_head(zs, ys, ms, ids, weights, raw_risk_scale=2*ws['raw_risk_scale'], **kwargs))
        record(f'K{K}_raw_scale_checked_no_threshold_inflation')
        # Source splitting preserves original entry weights and the fixed problem.
        split_z = [zs[0][:8], zs[0][8:]] + zs[1:]
        split_y = [ys[0][:8], ys[0][8:]] + ys[1:]
        split_m = [ms[0][:8], ms[0][8:]] + ms[1:]
        split, _ = refit_native_head(split_z, split_y, split_m, ['S1']+ids, weights, warm=optimum, **kwargs)
        assert torch.allclose(split, warm, atol=1e-10, rtol=0)
        record(f'K{K}_shared_source_field_split_preserves_weights')
    z = [torch.eye(2, dtype=torch.float64)]
    y = [torch.tensor([[1., 0.], [2., 1.]], dtype=torch.float64)]
    m = [torch.ones(2, 2, dtype=torch.bool)]
    args = (z, y, m, ['source'], {'source': .5})
    a, s = refit_native_head(*args, ridge=.2, upper=5.)
    assert s['total_sweeps'] == 0 and s['blocks'][0]['direct_candidates_selected'] == 2
    assert torch.allclose(a, y[0]*(.5/.6), atol=1e-14, rtol=0)
    record('feasible_direct_solve_zero_sweeps_exact_ridge_over_G')
    zero, zs = refit_native_head(z, [torch.zeros_like(y[0])], m, ['source'], {'source': .5}, ridge=0., upper=5.)
    assert zero.count_nonzero() == 0 and zs['total_sweeps'] == 0 and zs['raw_risk_scale'] == 1.
    record('all_observed_zero_kept_and_raw_scale_floor')
    singular, sg = refit_native_head([torch.full((2, 2), .5, dtype=torch.float64)], [torch.ones(2, 1, dtype=torch.float64)], [torch.ones(2, 1, dtype=torch.bool)], ['source'], {'source': 1.}, ridge=0., upper=5.)
    assert sg['status'] == 'HEAD_ADEQUATE'
    record('semidefinite_ridge_zero_fallback')
    az = [torch.tensor([[.9, .1], [.8, .2], [.2, .8]], dtype=torch.float64)]
    ay = [torch.tensor([[10.], [0.], [0.]], dtype=torch.float64)]
    am = [torch.ones(3, 1, dtype=torch.bool)]
    adaptive, ads = refit_native_head(az, ay, am, ['s'], {'s': 1.}, ridge=.1, upper=1.)
    assert ads['sweeps'] == [4] and ads['blocks'][0]['certificate_probes'] == [0, 4]
    _, active_best = oracle(az, ay, am, ['s'], {'s': 1.}, .1, 1.)
    assert loss(az, ay, am, ['s'], {'s': 1.}, adaptive, .1)-active_best <= ads['guarded_excess_upper_bound']+1e-10
    record('active_constraint_adaptive_probe_0_then4_no_256_minimum')
    try:
        refit_native_head(az, ay, am, ['s'], {'s': 1.}, ridge=.1, upper=1., max_sweeps=1)
    except HeadIncomplete as exc:
        assert exc.summary['blocks'][0]['certificate_probes'] == [0, 1]
        assert exc.summary['total_sweeps'] == 1
    else:
        raise AssertionError('one sweep unexpectedly certified')
    record('non_power_of_two_cap_checked_exactly_no_extra_sweeps')
    # Strided inputs and arbitrary unobserved finite values have identical meaning.
    original_y = y[0].clone()
    wide = torch.zeros(2, 4, dtype=torch.float64); wide[:, ::2] = original_y
    strided, _ = refit_native_head(z, [wide[:, ::2]], m, args[3], args[4], ridge=.2, upper=5.)
    assert torch.equal(strided, a)
    mz = [torch.eye(2, dtype=torch.bool)]
    missing_y = [original_y.clone()]; missing_y[0][~mz[0]] = float('nan')
    ma, mas = refit_native_head(z, missing_y, mz, args[3], args[4], ridge=.2, upper=5.)
    missing_y[0][~mz[0]] = 1e100
    mb, mbs = refit_native_head(z, missing_y, mz, args[3], args[4], ridge=.2, upper=5.)
    assert torch.equal(ma, mb) and mas['observed_entries'] == mbs['observed_entries'] == 2
    record('noncontiguous_strided_input_and_masked_value_invariance')
    # Forcing an upper-active solution makes direct solve infeasible; zero cap fails.
    class Control:
        def __init__(self): self.stops = []; self.checks = []
        def check(self, phase): self.checks.append(phase)
        def stop(self, *items): self.stops.append(items)
    ctl = Control()
    try:
        refit_native_head(*args, ridge=.2, upper=.1, max_sweeps=0, control=ctl)
    except HeadIncomplete as exc:
        assert exc.summary['status'] == 'HEAD_INCOMPLETE' and ctl.stops[0][:2] == ('HEAD_INCOMPLETE', 'native.head')
        assert exc.summary['total_sweeps'] == 0
    else:
        raise AssertionError('incomplete head returned')
    record('cap_failure_explicit_controller_stop_even_if_callback_returns_no_partial_head')
    class Cancelled(RuntimeError): pass
    class Cancel:
        def check(self, phase):
            if phase == 'native.head.gene.after': raise Cancelled('cancel after completed first block')
    try:
        refit_native_head(*args, ridge=.2, upper=5., gene_block=1, control=Cancel())
    except Cancelled:
        pass
    else:
        raise AssertionError('cancellation suppressed')
    record('controlled_cancel_after_first_gene_block_no_partial_return')
    for replace in (
        dict(ridge=-1.), dict(upper=0.), dict(max_sweeps=4097), dict(max_sweeps=True), dict(gene_block=0),
        dict(warm=torch.full((2, 2), -1., dtype=torch.float64)),
        dict(initial=torch.zeros(2, 2, dtype=torch.float64), warm=torch.zeros(2, 2, dtype=torch.float64)),
    ):
        reject(lambda replace=replace: refit_native_head(*args, **dict(dict(ridge=.2, upper=5.), **replace)))
    reject(lambda: refit_native_head([z[0].float()], *args[1:], ridge=.2, upper=5.))
    reject(lambda: refit_native_head([z[0].to_sparse()], *args[1:], ridge=.2, upper=5.))
    reject(lambda: refit_native_head([z[0]*2], *args[1:], ridge=.2, upper=5.))
    reject(lambda: refit_native_head(z, [y[0].fill_(float('nan'))], m, args[3], args[4], ridge=.2, upper=5.))
    reject(lambda: refit_native_head(z, [torch.ones(2, 2, dtype=torch.float64)], [torch.zeros(2, 2, dtype=torch.bool)], args[3], args[4], ridge=.2, upper=5.))
    reject(lambda: refit_native_head(z, [torch.ones(2, 2, dtype=torch.float64)], m, args[3], {}, ridge=.2, upper=5.))
    record('strict_dtype_sparse_shape_simplex_observation_source_cap_warm_guards')
    frozen_after = subprocess.check_output(['git', 'show', COMMIT+':'+FROZEN_PATH], cwd=HERE.parent.parent)
    assert frozen_before == frozen_after and cert_before == (HERE/'d405_native_certificates_v040.py').read_bytes()
    elapsed = time.monotonic()-start
    assert elapsed < 120
    result = dict(schema='d406.adaptive_native_head.synthetic_contracts.v1', status='PASS',
        checks=passed, checks_passed=len(passed), elapsed_seconds=elapsed, cpu_threads=1,
        module_sha256=sha((HERE/'d406_adaptive_native_head_v041.py').read_bytes()),
        checker_sha256=sha(Path(__file__).read_bytes()),
        frozen_reference=dict(commit=COMMIT, path=FROZEN_PATH, sha256=OLD_SHA),
        certificate_sha256=CERT_SHA, source_unchanged=True,
        source_unchanged_scope='immutable Git Count reference plus existing certificate; live C/G intentionally not read',
        admission_attempt='2c62db2b7400a787d0694c947cdd7baf4c70105178528bb66aa1ce55beb1abc4',
        scope='SOFTWARE_AND_FIXED_H_CONDITIONAL_ONLY', scientific_goals='BOTH_ACTIVE_UNPROVEN',
        real_data_loaded=False, real_fit_calls=0)
    output = HERE/'d406_adaptive_native_head_v041_result.json'
    if output.exists():
        prior = json.loads(output.read_text(encoding='utf-8'))
        result['prior_source_scoped_evidence'] = prior.get('prior_source_scoped_evidence', prior)
    output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    run()
