"""Read ONLY trusted run02 warm/fit report metadata; never fit or predict.

Torch loads deserialize these four trusted phase containers (including their
stored tensors), but no tensor values are inspected or emitted. No raw inputs,
prediction-state file, held/query artifact or scientific score is opened.
"""
import collections
import gc
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'work/research_hub_20261016'
RUN = BASE / 'fit_only_qualification_v039/run02'
OUT = BASE / 'd405_fit_adequacy_v040.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def stats(values):
    values = list(values)
    if not values:
        return {'n': 0}
    if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in values):
        raise ValueError('nonfinite or nonnumeric report diagnostics')
    ordered = sorted(values)
    return dict(n=len(values), minimum=ordered[0], maximum=ordered[-1],
                mean=sum(values)/len(values), median=ordered[len(values)//2],
                p95=ordered[min(len(values)-1, math.ceil(.95*len(values))-1)])


def flags(values):
    values = list(values)
    if not all(type(x) is bool for x in values):
        raise ValueError('report boolean schema mismatch')
    return dict(total=len(values), true=sum(values), false=len(values)-sum(values))


def gradient(e, path):
    trials = e.get('trials', [])
    return dict(path=path, **{k: e[k] for k in
        ('accepted', 'before', 'after', 'gradient_norm', 'gradient_factor', 'reason') if k in e},
        trial_count=len(trials), rejected_trial_count=len(trials)-int(e['accepted']),
        trial_steps=[t['step'] for t in trials],
        accepted_step=trials[-1]['step'] if e['accepted'] else None,
        effective_step=trials[-1]['step']*e['gradient_factor'] if e['accepted'] else None)


def native(e, path, dimension, tolerance):
    blocks = e['blocks']
    if blocks[0]['begin'] != 0 or any(a['stop'] != b['begin'] for a, b in zip(blocks, blocks[1:])):
        raise ValueError('noncontiguous native blocks')
    genes = blocks[-1]['stop']
    for b in blocks:
        for key in ('bound_hits', 'approximate_stationarity', 'observed_entries'):
            if len(b[key]) != b['stop']-b['begin']:
                raise ValueError('native block schema mismatch')
    def flatten(key):
        return [v for b in blocks for v in b[key]]
    key = 'retained_projected_KKT' if 'retained_projected_KKT' in blocks[0] else 'projected_KKT'
    hit = sum(flatten('bound_hits'))
    result = dict(path=path, kind=e['kind'], accepted=e['accepted'],
        before=e['before'], after=e['after'], proposed_after=e['proposed_after'],
        full_guard_tolerance=e['full_guard_tolerance'], genes=genes, dimension=dimension,
        tolerance=tolerance, retained_native_projected_KKT=stats(flatten(key)),
        stationarity_flags=flags(flatten('approximate_stationarity')),
        coefficient_bound_hits=hit, coefficient_bound_denominator=genes*dimension,
        coefficient_bound_fraction=hit/(genes*dimension),
        bound_semantics='lower OR upper within 1e-12; sides not separately stored' if key == 'projected_KKT' else 'absolute coefficient >= coordinate bound minus 1e-12',
        observed_entries_per_gene=stats(flatten('observed_entries')), work=e['work'])
    if 'accepted' in blocks[0]:
        result['per_gene_acceptance'] = flags(flatten('accepted'))
        result['QP_attempts'] = stats(len(b['retries']) for b in blocks)
        result['QP_KKT_all_attempts'] = stats(v for b in blocks for r in b['retries'] for v in r['QP_KKT'])
        result['QP_iterations_all_attempts'] = stats(v for b in blocks for r in b['retries'] for v in r['QP_iterations'])
        result['QP_valid'] = flags(v for b in blocks for r in b['retries'] for v in r['QP_valid'])
        result['projected_gradient_fallback'] = flags(v for b in blocks for r in b['retries'] for v in r['projected_gradient_fallback'])
        result['native_line_search_trials'] = stats(v for b in blocks for r in b['retries'] for v in r['line_search_trials'])
        result['native_accepted_steps'] = stats(v for b in blocks for r in b['retries'] for v in r['accepted_steps'] if v > 0)
    else:
        result['per_gene_valid'] = flags(flatten('valid'))
        result['monotone_iterations_per_gene'] = stats(flatten('iterations'))
        result['genes_reaching_64_iteration_cap'] = sum(v == 64 for v in flatten('iterations'))
    return result


def main():
    import torch
    invocation = json.loads((RUN/'frozen_invocation.json').read_text())
    card = invocation['card']
    assert card['fitting_cases'] == ['A1', 'B1', 'D1']
    relevant = ('d405_fit_only_qualification_v039.py', 'd405_full_h_fit_v039.py',
                'd405_full_native_solver_v039.py', 'd405_conditional_moment_v039.py',
                'd405_overlap_fit_v039.py', 'd405_pgf_gmm_v039.py')
    sources = [p for p in card['source_pins'] if Path(p['path']).name in relevant]
    assert {Path(p['path']).name for p in sources} == set(relevant)
    assert all(sha(ROOT/p['path']) == p['sha256'] for p in sources)
    pins, arms = [], {}
    for arm in ('C', 'R'):
        reports = {}
        arm_result = json.loads((RUN/arm/'result.json').read_text())
        for phase in ('completed_warm', 'completed_fit'):
            path = RUN/arm/(arm+'_'+phase+'.pt')
            before = sha(path)
            declared_pin = next(p for p in arm_result['artifacts'] if p['path'] == path.name)
            assert before == declared_pin['sha256'] and path.stat().st_size == declared_pin['bytes']
            loaded = torch.load(path, map_location='cpu', weights_only=False)
            assert loaded['card_sha256'] == invocation['card_sha256']
            payload = loaded['payload']
            report = payload['initialization_report'] if arm == 'C' and phase == 'completed_warm' else payload['report']
            if arm == 'R' and phase == 'completed_fit':
                precision_reports = []
                for source, blocks in report['private_training_state']['weighting']['source_blocks'].items():
                    for block in blocks:
                        r = block['report']
                        precision_reports.append(dict(source=source, order=block['order'], probes=len(block['indices']),
                            common_eligible_rows=r['common_rows'], available_by_probe=stats(r['available_by_probe']),
                            covariance_origin=r['covariance_origin'], fallback=r['fallback'],
                            estimand=r['estimand']))
            # Copy diagnostic report only; exclude private state before traversal.
            report = {k:v for k,v in report.items() if k != 'private_training_state'}
            reports[phase] = report
            if phase == 'completed_warm':
                config = payload['prediction_state']['model_config'] if 'model_config' in payload['prediction_state'] else payload['prediction_state'].get('config', {})
                spec = payload['initializer_spec']
            del loaded, payload
            gc.collect()
            assert sha(path) == before
            pins.append(dict(path=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size, sha256=before))
        warm, fit = reports['completed_warm'], reports['completed_fit']
        cfg = next(a for a in card['arms'] if a['id'] == arm)
        a = dict(fit_spec=spec, declared_arm=cfg, gradient_updates=[], native_solves=[],
                 continuation_initial_objective=fit['initial_objective'], continuation_final_objective=fit['final_objective'],
                 components=fit['components'], continuation_frontend_work=fit['frontend_work'])
        if arm == 'C':
            a['warm'] = {k:warm[k] for k in ('status','reason','init_policy','actual_h_steps','actual_B_passes','actual_total_steps','moments_metadata')}
            a['warm']['spectral_attempts_by_reason'] = dict(collections.Counter(e['reason'] for e in warm['spectral']['contractions']))
            a['warm']['warm_events_count'] = len(warm['warm_events'])
            a['warm_frontend_work'] = fit['initializer_frontend_work']
            for i,e in enumerate(fit['events']):
                path=f'payload.report.events[{i}]'
                if 'kind' in e:
                    a['native_solves'].append(native(e,path,e['blocks'][0]['dimension'],spec['native_kkt_tolerance']))
                else:
                    a['gradient_updates'].append(gradient(e,path))
        else:
            a['continuation_precision_reports'] = precision_reports
            a['warm'] = {k:warm[k] for k in ('initial_objective','final_objective','initializer_steps','directions','targets')}
            a['warm_frontend_work'] = warm['frontend_work']
            for i,e in enumerate(warm['events']):
                a['gradient_updates'].append(gradient(e,f'warm.payload.report.events[{i}]'))
            a['native_solves'].append(native(warm['native_head'],'warm.payload.report.native_head',32,spec['nnls_kkt_tolerance']))
            a['outer_transactions'] = [{k:e[k] for k in ('outer','before','after','proposed','accepted')} for e in fit['events']]
            for i,e in enumerate(fit['events']):
                for j,g in enumerate(e['joint_steps']):
                    a['gradient_updates'].append(gradient(g,f'fit.payload.report.events[{i}].joint_steps[{j}]'))
                a['native_solves'].append(native(e['native_head'],f'fit.payload.report.events[{i}].native_head',32,spec['nnls_kkt_tolerance']))
        a['total_frontend_work_excluding_common_front_creation'] = {k:a['warm_frontend_work'][k]+a['continuation_frontend_work'][k] for k in a['warm_frontend_work']}
        a['last_native_solve_is_partial_certificate'] = 'Conditional on preceding H/prior; no final whole-model projected gradient or auxiliary/total certificate stored.'
        arms[arm] = a
        del reports
        gc.collect()
    terminal=json.loads((BASE/'d405_fit_only_terminal_v039.json').read_text())
    result=dict(schema='d405.fit_adequacy.v040', status='INADEQUATE_CERTIFICATION_NOT_A_SCIENTIFIC_LOSS',
        scope='Trusted local saved phase reports only; no fitting/inference/raw/count/query/held data loads; no scientific ranking',
        original_phase_pins=pins, original_phase_bytes_unchanged=True,
        inspected_source_pins_match_frozen_invocation=sources,
        arms=arms, resource_evidence=dict(elapsed_serial_seconds=terminal['elapsed_seconds'],
        arm_memory={a:terminal['diagnostics'][a]['memory'] for a in arms}),
        norm_metadata={a:terminal['diagnostics'][a]['method_norms'] for a in arms},
        gaps=['No final joint projected gradient across all learned blocks',
              'Last native conditional KKT does not certify whole-model stationarity',
              'R moment denominator uses ALL H vectors, masked residuals zero: coverage-weighted criterion, not per-probe eligible-row mean',
              'Eligibility counts recovered from saved private precision REPORT metadata only; no C/Omega tensors inspected',
              'C spectral admission fails all8 contractions and executes zero warm updates; configured warm budgets were conditional',
              'Two fixed continuation outer steps are not a stopping rule or adequate matched fitting opportunity',
              'Warm vs continuation objective/acceptance counts must be separated; embedded initializer is duplicate evidence'],
        full_scientific_goals='BOTH ACTIVE/UNPROVEN')
    result['proposed_prospective_adequacy_rule'] = dict(status='PROPOSAL_NOT_EXECUTED_OR_RETROACTIVE',
        objective='Freeze exact loss/denominators/regularization/eligibility/init fallback before any new outcome; distinguish identity warm and full-precision continuation',
        native='Every final native B gene <=1e-6 actual retained projected KKT; every final R A gene <=1e-8; all finite/valid and original-objective guards pass; capped genes are incomplete, not converged',
        joint='At accepted final saved state recompute bounded projected-gradient mapping for every learned block, including full tail/context/projection, prior, auxiliary/total and private teacher; predeclare physical parameter scales and scalar step; proposed dimensionless max residual <=1e-4',
        stability='Two consecutive complete outer sweeps each relative actual objective decrease <=1e-5, denominator max(1,abs(before)), AND final native/joint certificates; small decrease alone cannot certify stall',
        budget='Freeze total wall/forward/backward/native inner work caps and same-information/control-specific fitting opportunity; budget exhaustion with unmet certificates = OPTIMIZATION_INCOMPLETE; no held ranking from incomplete fit',
        transactions='Separate proposed/returned/accepted outer, gradient, native global and per-gene updates; reject/trial counts and cap causes remain explicit; preserve final accepted checkpoint',
        constraints='Report lower/upper occupancy per block with denominator; high boundary occupancy alone is not failure; check stationarity and bound sensitivity only if active upper cap or physical truncation affects accepted fit',
        fairness='Use complete controls and charge actual initialization/restarts/precision construction/full-H work, including C failed spectral contractions and R successful warm; equal outer count is not equal fitting opportunity')
    OUT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(output=OUT.relative_to(ROOT).as_posix(), phases=len(pins),
        final_native={a:arms[a]['native_solves'][-1] for a in arms}),indent=2))


if __name__ == '__main__':
    main()
