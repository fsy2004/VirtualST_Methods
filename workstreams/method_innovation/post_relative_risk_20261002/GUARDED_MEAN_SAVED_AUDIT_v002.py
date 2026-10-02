"""Independent bounded saved-only guarded-mean audit; text draft until released.

Only standard-library imports occur before entry_guard(). No project scientific
module, fitting routine, optimizer, old card validator or old audit is imported.
The v001 preparation pair is immutable. This program owns only its v002 pair.
"""
from pathlib import Path
from collections import deque
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import sys
import time
import traceback

ROOT = Path('C:/Users/fsy/Desktop/VirtualST_Methods')
POST = ROOT/'workstreams/method_innovation/post_relative_risk_20261002'
CARD = ROOT/'experiments/M1_GUARDED_MEAN_CORRECTION_REAL_V1/card_v001.json'
OUT = ROOT/'experiments/M1_GUARDED_MEAN_CORRECTION_REAL_V1/run01'
CARD_SHA = '1a888ded9a56202294074322f6265bcdb39facf2e63a7418a2c1c84b368de285'
V1_SHA = 'a5783f1d9cbac756b3f4ee2af274fafc6181a45e95d39b84424150e5715937b4'
JP, MP = POST/'GUARDED_MEAN_SAVED_AUDIT_v002.json', POST/'GUARDED_MEAN_SAVED_AUDIT_v002.md'
PATIENTS = ('A1', 'B1', 'C1', 'D1', 'E1', 'F1', 'G2', 'H1')
VALID = ('A1', 'B1', 'D1', 'E1', 'F1', 'G2')
CANDIDATE = 'GUARDED_MEAN_REPORT_CORRECTION'
MEAN, SHRUNK = 'MEAN_TRUST_CORRECTION', 'CONTINUOUS_SHRUNK_MEAN'
HARD, ROW = 'DIRECT_HARD_MAX_RELATIVE_CORRECTION', 'AUDITED_TUNED_ROW'
RIVALS = (ROW, MEAN, SHRUNK, HARD)
MENU = (.001, .01, .1, 1.)
COUNTER_CAPS = {
    'selected_candidate_forwards': ('selected_candidate_forwards_max', 8),
    'selected_fixed_certificates': ('selected_fixed_certificates_max', 8),
    'fixed_certificate_linear_solves': ('selected_fixed_certificates_max', 8),
    'selected_arithmetic_rechecks': ('selected_arithmetic_rechecks_max', 8),
    'selected_saved_H_eigendecompositions': ('selected_saved_H_eigendecompositions_max', 8),
    'selected_saved_NPZ': ('selected_saved_NPZ_max', 32),
    'image_encoder_NPZ': ('image_encoder_NPZ_max', 8),
    'geometry_JSON': ('geometry_JSON_max', 8),
    'spectral_dense_products': ('spectral_dense_products_max', 32),
    'certificate_report_gram_products': ('certificate_report_gram_products_max', 16),
    'arithmetic_absolute_H_matvecs': ('arithmetic_absolute_H_matvecs_max', 8),
    'arithmetic_absolute_T_matvecs': ('arithmetic_absolute_T_matvecs_max', 8),
    'positive_dot_rechecks': ('positive_dot_rechecks_max', 24),
    'selected_null_support_SVD': ('selected_null_support_SVD_max', 24)}
ZERO_ONLY = ('fit_or_mock_callbacks', 'optimizer_calls', 'RNA_or_count_reads',
             'PCA_or_nuisance_refits', 'coefficient_edits_or_restorations',
             'original_statistic_or_target_regeneration', 'project_scientific_imports',
             'old_validator_or_resource_or_suite_replays', 'Git_mutations')


def contained(value):
    p = Path(value)
    p = (ROOT/p).resolve() if not p.is_absolute() else p.resolve()
    if not p.is_relative_to(ROOT.resolve()):
        raise ValueError('Path escapes the sole repository: '+str(value))
    return p


def identity(path):
    path = contained(path)
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return {'sha256': h.hexdigest(), 'bytes': path.stat().st_size}


def metadata(path):
    return json.loads(contained(path).read_text(encoding='utf-8-sig'))


def pinned_metadata(pin):
    path = contained(pin['path'])
    actual = identity(path)
    if actual['sha256'] != pin['sha256']:
        raise ValueError('Metadata pin mismatch: '+pin['path'])
    return metadata(path), {'path': path.relative_to(ROOT).as_posix(), **actual}


def entry_guard(release_arg):
    """All required release/actual-EXIT/card/private checks precede science imports."""
    release = metadata(release_arg)
    if release.get('status') != 'SAVED_AUDIT_RELEASED_AFTER_ACTUAL_EXIT':
        raise ValueError('Explicit root saved-audit release absent')
    if release.get('script_sha256') != identity(Path(__file__))['sha256']:
        raise ValueError('Released exact audit script identity mismatch')
    card, cardpin = pinned_metadata(release['card'])
    if contained(release['card']['path']) != CARD or cardpin['sha256'] != CARD_SHA:
        raise ValueError('Only the exact new frozen card is accepted')
    if identity(POST/'GUARDED_MEAN_SAVED_AUDIT_v001.json')['sha256'] != V1_SHA:
        raise ValueError('Immutable v001 audit preparation changed')
    if (card['kind'] != 'M1_GUARDED_MEAN_CORRECTION_REAL_V1'
            or tuple(card['patients']) != PATIENTS or tuple(card['primary_patients']) != VALID
            or tuple(card['lambda_menu']) != MENU or card['candidate_alpha'] != 1
            or tuple(card['required_rivals']) != RIVALS
            or card['gate'] != {'relative_mse_reduction': .1, 'strict_wins': 4, 'patients': 6}
            or card['invocations_max'] != 1 or card['scientific_retries'] != 0
            or len(card['source_locks']) != 23 or len(card['input_locks']) != 84
            or len(card['numerical_call_caps']) != 77):
        raise ValueError('Frozen source/role/menu/gate/cap contract changed')
    budget = release['budget']
    card_budget = card['saved_audit_prospective_budget']
    adjustable = {key for key, _ in COUNTER_CAPS.values()}
    if set(budget) != set(card_budget) or any(budget[k] != card_budget[k] for k in card_budget if k not in adjustable):
        raise ValueError('Actual release must retain card budget schema and may only narrow selected maxima')
    if any(type(budget[k]) is not int or not 0 <= budget[k] <= card_budget[k] for k in adjustable):
        raise ValueError('Actual selected budget cannot exceed the frozen prospective maximum')
    for key, expected in (('processes', 1), ('native_threads', 1), ('invocations_max', 1),
                          ('retries', 0), ('wall_cap_seconds', 600), ('cpu_cap_seconds', 300),
                          ('memory_cap_bytes', 2147483648), ('report_output_cap_bytes', 4194304)):
        if budget[key] != expected:
            raise ValueError('Unexpected registered stopping ceiling: '+key)
    for key, maximum in COUNTER_CAPS.values():
        if budget[key] > maximum or budget[key] < 0:
            raise ValueError('Selected audit allowance changed: '+key)
    command, commandpin = pinned_metadata(release['science_command_receipt'])
    if (command.get('fully_polled_closed') is not True or command.get('invocations') != 1
            or type(command.get('exit_code')) is not int or command['exit_code'] not in (0, 1)
            or command.get('card_sha256') != CARD_SHA):
        raise ValueError('Actual scientific EXIT/CLOSED receipt is required')
    private, privatepin = pinned_metadata(release['private_card_freeze_receipt'])
    if (private.get('private') is not True or private.get('actual_helper_exit') != 0
            or private.get('force') is not False or len(private.get('commit', '')) != 40
            or len(private.get('tree', '')) != 40):
        raise ValueError('Actual private card freeze receipt must retain successful non-force native commit/tree')
    review, reviewpin = pinned_metadata(release['card_metadata_review'])
    result, resultpin = pinned_metadata(release['root_result'])
    result_card = result.get('card', {})
    if (result_card.get('sha256') != CARD_SHA or contained(result_card.get('path', '')) != CARD):
        raise ValueError('Root scientific result must bind the actual frozen card')
    if not str(review.get('status', '')).startswith('ACCEPTED'):
        raise ValueError('Actual final card metadata review must be accepted')
    summary, invocation = metadata(OUT/'summary.json'), metadata(OUT/'invocation.json')
    if (contained(result['summary']['path']) != OUT/'summary.json'
            or identity(OUT/'summary.json')['sha256'] != result['summary']['sha256']
            or result['summary']['contents'] != summary
            or contained(result['output_manifest']['path']) != OUT/'output_manifest.json'
            or identity(OUT/'output_manifest.json')['sha256'] != result['output_manifest']['sha256']):
        raise ValueError('Root actual summary/manifest pins or exact saved summary contents changed')
    if (result['command_receipt']['sha256'] != commandpin['sha256']
            or contained(result['command_receipt']['path']) != contained(commandpin['path'])):
        raise ValueError('Root result and release command receipt differ')
    if (summary.get('status') not in ('CLOSED', 'FAILED_COMPUTATION_UNCERTAIN')
            or summary.get('card_sha256') != CARD_SHA or invocation.get('card_sha256') != CARD_SHA
            or (command['exit_code'] == 0) != (summary['status'] == 'CLOSED')):
        raise ValueError('Exited command and genuinely saved summary disagree')
    selected_release = any(budget[k] for k in adjustable)
    if not selected_release and (summary['status'] != 'FAILED_COMPUTATION_UNCERTAIN'
            or summary['counts'].get('outer_selections', 0) != 0
            or summary['counts'].get('correction_predictions', 0) != 0):
        raise ValueError('Zero-selected branch is restricted to actual failure before any outer selection/prediction')
    if not JP.exists() or not MP.exists():
        raise ValueError('Own v002 pre-execution preparation pair must exist before execution')
    prepared = metadata(JP)
    if prepared.get('execution_started') is not None:
        raise ValueError('No second audit invocation or automatic replay')
    for table in ('source_locks', 'input_locks'):
        for name, expected in card[table].items():
            if name.endswith(('.gz', '.h5ad')) or '/ST-cnts/' in name:
                raise ValueError('Original molecular object forbidden even as opaque input: '+name)
            if identity(name) != expected:
                raise ValueError('Exact frozen byte lock mismatch before science imports: '+name)
    private_source = card['exact_private_source_commit']
    source_receipt = metadata(private_source['receipt'])
    if identity(private_source['receipt'])['sha256'] != private_source['receipt_sha256']:
        raise ValueError('Exact private source receipt changed')
    return {'release': release, 'card': card, 'budget': budget, 'summary': summary,
            'invocation': invocation, 'prepared': prepared, 'private_card_receipt': private,
            'private_source_receipt': source_receipt, 'card_metadata': review, 'root_result': result,
            'release_pins': {'card': cardpin, 'command': commandpin, 'private_card': privatepin,
                             'card_metadata': reviewpin, 'root_result': resultpin,
                             'release': {'path': str(contained(release_arg)), **identity(release_arg)}}}


class Audit:
    def __init__(self, entry, np, scipy_linalg, psutil):
        self.entry, self.np, self.linalg = entry, np, scipy_linalg
        self.start, self.cpu = entry['audit_clock_start'], entry['audit_cpu_start']
        self.proc, self.sampled = psutil.Process(), 0
        self.record = dict(entry['prepared'])
        self.record['preexecution_frozen_JSON_exact'] = JP.read_text(encoding='utf-8')
        self.record['preexecution_frozen_MD_exact'] = MP.read_text(encoding='utf-8')
        self.record['release_entry'] = entry['release_pins']
        self.record['execution_started'] = datetime.now(timezone.utc).isoformat()
        self.counts = {k: 0 for k in COUNTER_CAPS}
        self.counts.update({k: 0 for k in ZERO_ONLY})
        self.checks, self.payloads, self.fields, self.certificates, self.arithmetic = [], [], [], [], []
        self.missing, self.meta_journal, self.cache, self.byte_checks = [], [], {}, []
        self.record['scientific_audit_acceptance'] = None
        self.checkpoint('RUNNING_SINGLE_SAVED_AUDIT')

    def plain(self, obj):
        np = self.np
        if np is not None and isinstance(obj, np.ndarray):
            return obj.tolist()
        if np is not None and isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, Path):
            return obj.as_posix()
        if isinstance(obj, dict):
            return {str(k): self.plain(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self.plain(v) for v in obj]
        return obj

    def checkpoint(self, status):
        self.record.update(status=status, actual_audit_counts=self.counts, checks=self.checks,
            payload_open_journal=self.payloads, selected_field_journal=self.fields,
            selected_fixed_certificate_journal=self.certificates,
            selected_arithmetic_journal=self.arithmetic, missing_items=self.missing,
            metadata_open_journal=self.meta_journal, opaque_byte_checks=self.byte_checks)
        JP.write_text(json.dumps(self.plain(self.record), indent=2, allow_nan=False)+'\n', encoding='utf-8')

    def guard(self):
        b = self.entry['budget']
        mem = self.proc.memory_info()
        self.sampled = max(self.sampled, mem.rss)
        peak = max(self.sampled, getattr(mem, 'peak_wset', self.sampled))
        if (time.monotonic()-self.start > b['wall_cap_seconds']
                or time.process_time()-self.cpu > b['cpu_cap_seconds'] or peak > b['memory_cap_bytes']):
            raise RuntimeError('Registered audit resource allowance exhausted')
        if sum(p.stat().st_size for p in (JP, MP)) > b['report_output_cap_bytes']:
            raise RuntimeError('Registered owned report output allowance exhausted')
        for key, (capkey, _) in COUNTER_CAPS.items():
            if self.counts[key] > b[capkey]:
                raise RuntimeError('Registered audit action allowance exhausted: '+key)

    def charge(self, key, amount=1):
        capkey, _ = COUNTER_CAPS[key]
        if self.counts[key]+amount > self.entry['budget'][capkey]:
            raise RuntimeError('No remaining registered operation: '+key)
        self.counts[key] += amount
        self.checkpoint('RUNNING_SINGLE_SAVED_AUDIT')
        self.guard()

    def ck(self, name, passed, detail=None):
        item = {'check': name, 'passed': bool(passed)}
        if detail is not None:
            item['detail'] = self.plain(detail)
        self.checks.append(item)

    def close(self, a, b, tolerance=5e-12):
        return math.isfinite(float(a)) and math.isfinite(float(b)) and abs(float(a)-float(b)) <= tolerance*(1+abs(float(b)))

    def jload(self, path, purpose='Saved scalar/identity metadata only'):
        path = contained(path)
        self.meta_journal.append({'path': path.relative_to(ROOT).as_posix(), **identity(path), 'purpose': purpose})
        return metadata(path)

    def payload(self, path, keys, image=False):
        path = contained(path)
        if path in self.cache:
            return self.cache[path]
        self.charge('image_encoder_NPZ' if image else 'selected_saved_NPZ')
        row = {'path': path.relative_to(ROOT).as_posix(), 'keys': list(keys),
               'image_only': image, 'status': 'STARTED'}
        self.payloads.append(row)
        self.checkpoint('RUNNING_SINGLE_SAVED_AUDIT')
        with self.np.load(path, allow_pickle=False) as source:
            values = {k: source[k].copy() for k in keys}
        if any(v.dtype.hasobject for v in values.values()):
            raise ValueError('Object array forbidden')
        row.update(status='OPENED_ONCE_CACHED', shapes={k: list(v.shape) for k, v in values.items()},
                   dtypes={k: str(v.dtype) for k, v in values.items()})
        self.cache[path] = values
        self.guard()
        return values

    def geometry(self, path, image):
        self.charge('geometry_JSON')
        g, np = self.jload(path, 'Frozen image/pathology/ID geometry; no original RNA/count object'), self.np
        n = len(image['embeddings'])
        if (list(image['spot_ids']) != g['spot_ids'] or len(g['compartments']) != n
                or len(g['count_row_present']) != n or len(set(g['spot_ids'])) != n
                or not np.array_equal(image['grid_xy'], g['grid_xy'])
                or not np.allclose(image['pixel_xy'], g['pixel_xy'], rtol=0, atol=1e-12)):
            raise ValueError('Native image/geometry ID-order join changed')
        tumor = np.asarray(g['compartments']) == 'invasive cancer'
        stroma = np.asarray(g['compartments']) == 'connective tissue'
        present = np.asarray(g['count_row_present'], bool)
        neighbors, seeds = [[] for _ in range(n)], set()
        for i, j in g['cardinal_edges']:
            if tumor[i] and tumor[j]:
                neighbors[i].append(j)
                neighbors[j].append(i)
            if tumor[i] and stroma[j]:
                seeds.add(i)
            if tumor[j] and stroma[i]:
                seeds.add(j)
        depth = np.full(n, -1, dtype=np.int64)
        queue = deque(sorted(seeds))
        for i in seeds:
            depth[i] = 0
        while queue:
            i = queue.popleft()
            for j in neighbors[i]:
                if depth[j] < 0:
                    depth[j] = depth[i]+1
                    queue.append(j)
        anchored, relative = tumor & (depth >= 0), np.full(n, np.nan)
        dmax = int(depth[anchored].max()) if np.any(anchored) else 0
        if dmax > 0:
            relative[anchored] = depth[anchored]/dmax
        elif np.any(anchored):
            relative[anchored] = 0.
        measured, operator = anchored & present, None
        if seeds and np.any((depth == 0) & measured) and np.any((depth > 0) & measured):
            centered = relative[measured]-relative[measured].mean()
            ss = float(centered @ centered)
            if ss > 0:
                operator = np.zeros(n)
                operator[measured] = centered/ss
        return relative, anchored, tumor, stroma, operator

    def fixed_certificate(self, stats, smeta, w, saved, lambda_):
        """Independent fixed-w/multiplier weak bound; never a coefficient fit."""
        self.charge('selected_fixed_certificates')
        np = self.np
        H, h, T, r = (stats[k] for k in ('H', 'h', 'T', 'r'))
        d, m, N0 = len(w), len(r), float(smeta['N0'])
        if d != 773 or not np.array_equal(H, H.T):
            raise ValueError('Original full773 symmetric H required')
        self.charge('selected_saved_H_eigendecompositions')
        eigenvalues, V = self.linalg.eigh(H, check_finite=True, driver='evd')
        if saved['certificate_type'] == 'EXACT_ZERO_H_NULLSPACE':
            if not np.all(h == 0) or not np.all(w == 0):
                raise ValueError('Genuine exact-h0/saved-w0 required for null branch')
            eig_tol = 128.*np.finfo(float).eps*d*max(1., float(np.max(np.abs(eigenvalues))))
            null = V[:, eigenvalues <= eig_tol]
            support_norms = []
            for value in (H @ null, T @ null) if null.shape[1] else ():
                self.charge('selected_null_support_SVD')
                support_norms.append(float(self.linalg.svdvals(value, check_finite=True)[0]))
            self.charge('selected_null_support_SVD')
            Tnorm = float(self.linalg.svdvals(T, check_finite=True)[0])
            native_null, report_null = support_norms if support_norms else (0., 0.)
            report_tol = 1e-10*(1+Tnorm)
            accepted = bool(eigenvalues[0] >= -eig_tol and native_null <= eig_tol*(1+1e-8)
                            and report_null <= report_tol)
            return {'accepted': accepted, 'certificate_type': 'EXACT_ZERO_H_NULLSPACE',
                    'h_exactly_zero': True, 'native_eigenvalue_tolerance': eig_tol,
                    'minimum_native_eigenvalue': float(eigenvalues[0]), 'null_dimension': int(null.shape[1]),
                    'native_null_error': native_null, 'report_null_error': report_null,
                    'report_null_tolerance': report_tol, 'primal': 0., 'native_q': 0.,
                    'N0': N0, 'patient_weights': np.full(m, 1/m), 'report_losses': np.zeros(m),
                    'coefficient_norm': 0., 'native_multiplier': None, 'dual_lower_bound': None,
                    'gap': None, 'linear_residual': None, 'band_checked': True,
                    'band_upper_violation': 0., 'band_lower_violation': 0.,
                    'band_feasibility_tolerance': 1e-9*(1+2*float(np.max(np.abs(r))))}
        if saved['certificate_type'] != 'FRESH_ORIGINAL_WEAK_DUAL':
            raise ValueError('Unknown selected certificate branch')
        pi = np.full(m, 1/m)
        alpha, beta = (np.asarray(saved[k], float) for k in ('upper_multipliers', 'lower_multipliers'))
        eq = np.flatnonzero(r == 0)
        eta = alpha-beta
        eta[eq] = np.asarray(saved['free_equality_multipliers'], float)
        mu = float(saved['native_multiplier'])
        lower, upper = np.minimum(0., 2*r), np.maximum(0., 2*r)
        z, Hw = T @ w, H @ w
        losses = z*z-2*r*z
        primal = float(np.mean(losses)+lambda_*float(w @ w))
        q = float(w @ Hw-2*h @ w)
        upper_error = float(max(0., np.max(z-upper)))
        lower_error = float(max(0., np.max(lower-z)))
        band_tol = 1e-9*(1+float(max(np.max(np.abs(lower)), np.max(np.abs(upper)))))
        self.charge('certificate_report_gram_products', 2)
        K = lambda_*np.eye(d)+(T.T*pi) @ T+mu*H
        K = (K+K.T)/2
        b = T.T @ (pi*r-.5*eta)+mu*h
        self.charge('fixed_certificate_linear_solves')
        factor = self.linalg.cho_factor(K, lower=True, check_finite=True)
        solved = self.linalg.cho_solve(factor, b, check_finite=True)
        Ksolved = K @ solved
        residual = Ksolved-b
        linear = float(np.linalg.norm(residual)/(1+np.linalg.norm(b)))
        eps = np.finfo(float).eps
        gamma = (8*d*eps)/(1-8*d*eps)
        self.charge('spectral_dense_products', 4)
        reconstruction = (V*eigenvalues) @ V.T
        orthogonal = V @ V.T
        absolute_reconstruction = (np.abs(V)*np.abs(eigenvalues)) @ np.abs(V).T
        absolute_orthogonal = np.abs(V) @ np.abs(V).T
        recon_error = float(np.max(np.sum(np.abs(H-reconstruction)
            +gamma*(np.abs(H)+absolute_reconstruction), axis=1)))
        orth_error = float(np.max(np.sum(np.abs(orthogonal-np.eye(d))
            +gamma*(np.eye(d)+absolute_orthogonal), axis=1)))
        recon_error = float(np.nextafter(recon_error*(1+gamma), np.inf))
        orth_error = float(np.nextafter(orth_error*(1+gamma), np.inf))
        hfloor = float(np.nextafter(min(0., float(np.min(eigenvalues)))*(1+orth_error)-recon_error, -np.inf))
        absolute_gram = (np.abs(T.T)*np.abs(pi)) @ np.abs(T)
        assembly = gamma*(lambda_+float(np.linalg.norm(absolute_gram, ord=np.inf))
                          +abs(mu)*float(np.linalg.norm(H, ord=np.inf)))
        assembly = float(np.nextafter(assembly*(1+gamma), np.inf))
        floor = float(np.nextafter(lambda_+mu*hfloor-assembly, -np.inf))
        if not np.isfinite(floor) or floor <= 0:
            raise ValueError('Independent positive spectral floor rejected')
        absolute_Kx = np.abs(K) @ np.abs(solved)
        absolute_b = np.abs(T.T) @ (np.abs(pi*r)+.5*np.abs(eta))+abs(mu)*np.abs(h)
        b_error = gamma*float(np.linalg.norm(absolute_b))*(1+gamma)
        xnorm = float(np.linalg.norm(solved))
        residual_error = gamma*float(np.linalg.norm(absolute_Kx+np.abs(b)))+b_error+assembly*xnorm
        residual_bound = float(np.linalg.norm(residual))+residual_error
        quadratic_upper = float(2*b @ solved-solved @ Ksolved+residual_bound**2/floor)
        offset = -float(alpha @ upper)+float(beta @ lower)
        absolute_quadratic = float(np.abs(solved) @ absolute_Kx)
        allowance = gamma*(1+abs(primal)+abs(offset)+2*float(np.abs(b) @ np.abs(solved))
                           +absolute_quadratic+residual_bound**2/floor)
        allowance += 2*b_error*xnorm+assembly*xnorm**2
        unrounded, bound = offset-quadratic_upper, offset-quadratic_upper-allowance
        gap, gap_tol, native_tol = primal-bound, 1e-7*(1+abs(primal)+N0), 1e-9*(1+N0)
        dual_ok = bool(mu >= 0 and np.all(alpha >= 0) and np.all(beta >= 0)
                       and np.isfinite(alpha).all() and np.isfinite(beta).all()
                       and np.isfinite(eta).all() and np.isfinite(mu))
        stationarity = 2*(lambda_*w+T.T @ (pi*(z-r))+mu*(Hw-h))+T.T @ eta
        finite = bool(np.isfinite([primal, q, gap, bound, allowance, linear]).all() and np.isfinite(w).all())
        accepted = bool(finite and dual_ok and q <= native_tol
            and max(upper_error, lower_error) <= band_tol and linear <= 1e-9 and -gap_tol <= gap <= gap_tol)
        return {'accepted': accepted, 'certificate_type': 'FRESH_ORIGINAL_WEAK_DUAL',
            'primal': primal, 'dual_lower_bound': bound, 'dual_unrounded': unrounded,
            'gap': gap, 'gap_tolerance': gap_tol, 'roundoff_allowance': allowance,
            'native_q': q, 'N0': N0, 'native_multiplier': mu, 'native_feasibility_tolerance': native_tol,
            'band_checked': True, 'band_lower': lower, 'band_upper': upper, 'band_predictions': z,
            'band_upper_violation': upper_error, 'band_lower_violation': lower_error,
            'band_feasibility_tolerance': band_tol, 'upper_multipliers': alpha,
            'lower_multipliers': beta, 'equality_indices': eq, 'free_equality_multipliers': eta[eq],
            'dual_feasible': dual_ok, 'patient_weights': pi, 'report_losses': losses,
            'stationarity_norm': float(np.linalg.norm(stationarity)), 'linear_residual': linear,
            'linear_residual_tolerance': 1e-9, 'native_spectral_lower_floor': hfloor,
            'native_eigen_reconstruction_error_bound': recon_error,
            'native_eigen_orthogonality_error_bound': orth_error,
            'K_assembly_error_bound': assembly, 'b_assembly_error_bound': b_error,
            'spectral_lower_floor': floor, 'residual_norm_bound': residual_bound,
            'coefficient_norm': float(np.linalg.norm(w)), 'hard_max_duality_slack': None}

    def arithmetic_check(self, stats, smeta, w, cert):
        self.charge('selected_arithmetic_rechecks')
        np = self.np
        d, r, eps = len(w), stats['r'], np.finfo(float).eps
        tiny = float(np.nextafter(0., 1.))
        def gamma(k):
            return k*eps/(1-k*eps)
        def upper(value, k):
            value = np.asarray(value, float)
            if not np.isfinite(value).all() or np.any(value < 0):
                raise ValueError('Invalid positive arithmetic bound')
            result = np.nextafter((value+k*tiny)/(1-gamma(k)), np.inf)
            if not np.isfinite(result).all():
                raise ValueError('Nonfinite outward arithmetic bound')
            return result
        aw = np.abs(w)
        self.charge('arithmetic_absolute_H_matvecs')
        absHw = upper(np.abs(stats['H']) @ aw, d)
        self.charge('arithmetic_absolute_T_matvecs')
        absz = upper(np.abs(stats['T']) @ aw, d)
        self.charge('positive_dot_rechecks', 3)
        native_size = float(upper(aw @ absHw+2*(np.abs(stats['h']) @ aw), 2*d+4))
        underflow = tiny*(d*float(upper(np.sum(aw), d))+3*d+8)
        dq = float(upper(gamma(2*d+4)*native_size+underflow, 5))
        dz = upper(gamma(d)*absz+d*tiny, 3)
        null = cert['certificate_type'] == 'EXACT_ZERO_H_NULLSPACE'
        if null and not np.all(w == 0):
            raise ValueError('Null arithmetic requires genuine exact-zero coefficient')
        z = np.zeros(len(r)) if null else np.asarray(cert['band_predictions'], float)
        losses = np.asarray(cert['report_losses'], float)
        if z.shape != r.shape or losses.shape != r.shape:
            raise ValueError('Saved certificate report order changed')
        product_size = upper(z*z+2*np.abs(r)*np.abs(z), 5)
        dloss = upper(2*(np.abs(z)+np.abs(r))*dz+dz*dz+gamma(3)*product_size, 9)
        m = len(losses)
        risk_size = float(upper(np.mean(np.abs(losses)), m+2))
        risk_error = float(upper(np.mean(dloss), m+2))+gamma(m+2)*risk_size
        norm_squared = float(upper(w @ w, d))
        ridge_size = float(upper(self.current_lambda*norm_squared, 2))
        ridge_error = (gamma(d)+gamma(1))*ridge_size
        dprimal = float(upper(risk_error+ridge_error+gamma(3)*(risk_size+ridge_size), 6))
        q_upper = float(np.nextafter(float(cert['native_q'])+dq, np.inf))
        native_tol = float(cert.get('native_feasibility_tolerance', 1e-9*(1+smeta['N0'])))
        low, high = np.minimum(0., 2*r), np.maximum(0., 2*r)
        band_upper = float(max(0., np.max(np.nextafter(np.nextafter(z+dz, np.inf)-high, np.inf))))
        band_lower = float(max(0., np.max(np.nextafter(np.nextafter(low-z, np.inf)+dz, np.inf))))
        band_tol = float(cert.get('band_feasibility_tolerance', 1e-9*(1+2*float(np.max(np.abs(r))))))
        gap_upper = None if null else float(np.nextafter(np.nextafter(float(cert['primal'])+dprimal, np.inf)
                                                      -float(cert['dual_lower_bound']), np.inf))
        accepted = bool(q_upper <= native_tol and max(band_upper, band_lower) <= band_tol
                        and (null or gap_upper <= float(cert['gap_tolerance'])))
        return {'accepted': accepted, 'native_evaluation_error_bound': dq, 'native_upper': q_upper,
            'native_tolerance': native_tol, 'report_dot_error_bounds': dz,
            'band_upper_worst_violation': band_upper, 'band_lower_worst_violation': band_lower,
            'band_tolerance': band_tol, 'band_checked': True, 'primal_evaluation_error_bound': dprimal,
            'gap_upper': gap_upper, 'gap_tolerance': None if null else cert['gap_tolerance'],
            'distinct_null_certificate': null, 'cost': {'absolute_H_matvecs': 1, 'absolute_T_matvecs': 1,
                                                       'positive_dot_evaluations': 3}}

    def scalar_audit(self, rows, cj, cache, summary):
        np, card = self.np, self.entry['card']
        complete_rows = tuple(rows) == PATIENTS and tuple(p for p in rows if rows[p]['data_available']) == VALID
        self.ck('Fixed_patient_or_preserved_partial_availability_order', complete_rows
                or (summary['status'] == 'FAILED_COMPUTATION_UNCERTAIN' and not rows))
        if not rows:
            self.missing.append({'kind': 'patient_rows', 'status': 'NOT_SAVED_UNCOVERED',
                                 'reason': 'Provider load did not reach patient-row initialization'})
        for p, row in rows.items():
            for arm, score in row['arms'].items():
                if score.get('available'):
                    self.ck('Saved_patient_score:'+p+':'+arm,
                        score['observed_gradient'] == card['observations'][p]
                        and (score['predicted_gradient']-score['observed_gradient'])**2 == score['squared_error'])
                elif p in ('C1', 'H1') and arm in (ROW, CANDIDATE):
                    self.ck('Unavailable_primary_preserved:'+p+':'+arm, not row['data_available'])
        for sel in cj['selections']:
            p, arm, opts = sel['held'], sel['arm'], sel['options']
            tuner = 'B1' if p == 'A1' else 'A1'
            self.ck('Selection_roles_menu_tie:'+p+':'+arm,
                sel['tuner'] == tuner and sel['inner'] == [x for x in PATIENTS if x not in (p, tuner)]
                and sel['outer'] == [x for x in PATIENTS if x != p]
                and [x['lambda'] for x in opts] == list(MENU) and all(x['tau'] is None for x in opts)
                and sel['selected_index'] == min(range(4), key=lambda j: (opts[j]['score']['squared_error'], j))
                and sel['selected'] == opts[sel['selected_index']]
                and (arm == SHRUNK or all(x['alpha'] == 1 for x in opts)))
            for j, option in enumerate(opts):
                s = option['score']
                self.ck('Tuner_scalar_score:'+p+':'+arm+':'+str(j),
                    s['observed_gradient'] == card['observations'][tuner]
                    and (s['predicted_gradient']-s['observed_gradient'])**2 == s['squared_error'])
        for fit in cj['fits']:
            tag, diag = fit['key'], fit.get('diagnostics', {})
            if fit['status'] == 'FAILED':
                absent = not (OUT/('model_'+tag+'.npz')).exists()
                self.ck('Failed_unsaved_coefficient_remains_absent:'+tag, absent)
                if absent:
                    self.missing.append({'kind': 'failed_coefficient', 'model': tag,
                        'status': 'NOT_SAVED_UNCOVERED', 'reason': 'No accepted model snapshot; no vector recovery or replacement'})
            cert = diag.get('certificate')
            self.ck('Fit_role_menu_identity:'+tag, fit['fitting'] == sorted(fit['fitting'])
                and fit['arm'] in (CANDIDATE, MEAN, HARD) and fit['lambda'] in MENU and fit['tau'] is None)
            if cert is None:
                self.missing.append({'kind': 'scalar_certificate', 'model': tag, 'status': 'NOT_SAVED_UNCOVERED',
                                     'fit_status': fit['status']})
                continue
            if cert['certificate_type'] == 'EXACT_ZERO_H_NULLSPACE':
                accepted = bool(cert.get('h_exactly_zero') and cert['minimum_native_eigenvalue'] >= -cert['native_eigenvalue_tolerance']
                    and cert['native_null_error'] <= cert['native_eigenvalue_tolerance']*(1+1e-8)
                    and cert['report_null_error'] <= cert['report_null_tolerance'])
            else:
                required = ('primal', 'native_q', 'gap', 'dual_lower_bound', 'roundoff_allowance', 'linear_residual')
                finite = all(math.isfinite(cert[k]) for k in required)
                nt, gt = 1e-9*(1+cert['N0']), 1e-7*(1+abs(cert['primal'])+cert['N0'])
                bands = fit['arm'] != CANDIDATE or max(cert['band_upper_violation'], cert['band_lower_violation']) <= cert['band_feasibility_tolerance']
                accepted = bool(finite and cert['dual_feasible'] and cert['native_q'] <= nt and bands
                    and cert['linear_residual'] <= 1e-9 and -gt <= cert['gap'] <= gt)
                self.ck('Saved_original_tolerances:'+tag, cert['native_feasibility_tolerance'] == nt
                    and cert['gap_tolerance'] == gt and cert['linear_residual_tolerance'] == 1e-9)
                self.ck('Saved_gap_lowerbound_arithmetic:'+tag,
                    self.close(cert['gap'], cert['primal']-cert['dual_lower_bound'])
                    and self.close(cert['dual_lower_bound'], cert['dual_unrounded']-cert['roundoff_allowance']))
                pi = cert['patient_weights']
                self.ck('Saved_multiplier_weights:'+tag, cert['native_multiplier'] >= 0
                    and all(math.isfinite(x) and x >= 0 for x in pi)
                    and abs(math.fsum(pi)-1.) <= 1e-12
                    and (fit['arm'] == HARD or all(self.close(x, 1/len(pi), 2e-14) for x in pi)))
                if fit['arm'] == CANDIDATE:
                    self.ck('Saved_guard_multiplier_signs:'+tag,
                        all(math.isfinite(x) and x >= 0 for x in cert['upper_multipliers']+cert['lower_multipliers'])
                        and all(math.isfinite(x) for x in cert['free_equality_multipliers']))
            self.ck('Saved_certificate_acceptance_predicate:'+tag, accepted == cert['accepted'])
            if fit['status'] == 'CONVERGED':
                self.ck('Accepted_fit_has_original_certificate:'+tag, accepted)
                counter = diag['counters']
                self.ck('Combined_iteration_kernel_caps:'+tag, counter['optimizer_iterations'] <= 300 and counter['joint_evaluations'] <= 800)
                if fit['arm'] == HARD and cert['certificate_type'] != 'EXACT_ZERO_H_NULLSPACE':
                    self.ck('Every_ordinary_hardmax_has_fixed_primal_stage:'+tag,
                        diag['primal_epigraph_stage']['fixed_every_ordinary_hardmax'] is True
                        and diag['primal_epigraph_stage']['state'] == 'RETURNED_BEFORE_ORIGINAL_CERTIFICATE')
            restoration = diag.get('native_restoration')
            if restoration and restoration.get('pre_q') is not None:
                expected_theta = math.nextafter(restoration['pre_a']/restoration['pre_s'], 0.) if restoration['pre_q'] > 0 else 1.
                self.ck('Saved_radial_scalar_provenance:'+tag,
                    restoration['pre_q'] == restoration['pre_s']-restoration['pre_a']
                    and restoration.get('theta') == expected_theta
                    and (fit['status'] != 'CONVERGED' or restoration.get('post_q') == cert['native_q']))
        arith = {r['model']: r for r in cj.get('arithmetic_audits', [])}
        for key, audit in arith.items():
            if audit['status'] != 'RETURNED':
                self.missing.append({'kind': 'arithmetic', 'model': key, 'status': 'PARTIAL_SAVED_SCALAR_ONLY'})
                continue
            accepted = audit['native_upper'] <= audit['native_tolerance']
            if audit['band_checked']:
                accepted = accepted and max(audit['band_upper_worst_violation'], audit['band_lower_worst_violation']) <= audit['band_tolerance']
            if not audit['distinct_null_certificate']:
                accepted = accepted and audit['gap_upper'] <= audit['gap_tolerance']
            self.ck('Saved_arithmetic_predicate:'+key, bool(accepted) == audit['accepted'])
        for name, maximum in card['numerical_call_caps'].items():
            value = summary['counts'].get(name, 0)
            within = isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= maximum
            self.ck('Registered_science_cap_semantics:'+name, within or summary['status'] == 'FAILED_COMPUTATION_UNCERTAIN',
                    {'actual': value, 'cap': maximum, 'within_cap': within,
                     'overrun_preserved_as_uncertainty': not within and summary['status'] == 'FAILED_COMPUTATION_UNCERTAIN'})
        for name, journal in (('correction_preparations', 'preparations'), ('correction_fits', 'fits'),
                              ('correction_predictions', 'predictions'), ('outer_selections', 'selections'), ('scalar_optimizations', 'shrink'),
                              ('arithmetic_audits', 'arithmetic_audits')):
            self.ck('Journal_counter:'+name, summary['counts'].get(name, 0) == len(cj.get(journal, [])))
        for name in ('wall_seconds', 'cpu_seconds', 'peak_memory_bytes'):
            capkey = {'wall_seconds': 'wall_cap_seconds', 'cpu_seconds': 'cpu_cap_seconds', 'peak_memory_bytes': 'memory_cap_bytes'}[name]
            within = 0 <= summary[name] <= card[capkey]
            self.ck('Science_resource_cap_semantics:'+name, within or summary['status'] == 'FAILED_COMPUTATION_UNCERTAIN',
                    {'actual': summary[name], 'cap': card[capkey], 'within_cap': within})
        self.ck('Zero_baseline_RNA_science', summary['counts'].get('baseline_fit_attempts') == 0 and summary['counts'].get('RNA_reads') == 0)
        self.ck('Cache_no_newfit_RNA', all(cache['stats'].get(k) == 0 for k in ('supervised_fits', 'baseline_refits', 'PCA_fits', 'feature_map_fits', 'RNA_reads', 'fit_callbacks')))
        for fitkey in {k for f in cj['fits'] for k in f.get('diagnostics', {}).get('counters', {})}:
            aggregate = sum(f.get('diagnostics', {}).get('counters', {}).get(fitkey, 0) for f in cj['fits'])
            self.ck('Correction_counter_aggregation:'+fitkey, summary['counts'].get('correction_'+fitkey, 0) == aggregate)
        for row in cj['predictions']:
            self.ck('Prediction_alpha_status:'+row['model']+':'+row['recipient'], row['recipient'] in PATIENTS and 0 <= row['alpha'] <= 1)
        gate = summary['gate']
        if summary['status'] == 'CLOSED':
            considered = RIVALS if summary['full_four_control_comparison'] else (ROW,)
            recomputed = {}
            for arm in considered:
                c = np.asarray([rows[p]['arms'][CANDIDATE]['squared_error'] for p in VALID], float)
                rival = np.asarray([rows[p]['arms'][arm]['squared_error'] for p in VALID], float)
                cm, rm, wins = float(c.mean()), float(rival.mean()), int(np.sum(c < rival))
                passed = bool(rm > 0 and cm < rm and cm <= .9*rm and wins >= 4)
                saved = gate['comparisons'][arm]
                self.ck('Fixed_gate_arithmetic:'+arm, cm == saved['candidate_mse'] and rm == saved['rival_mse']
                    and wins == saved['strict_wins'] and passed == saved['passed']
                    and (c-rival).tolist() == saved['candidate_minus_rival_patient_losses']
                    and cm-rm == saved['mean_difference'] and ((rm-cm)/rm if rm > 0 else None) == saved['relative_mse_gain'])
                recomputed[arm] = {'candidate_mse': cm, 'rival_mse': rm, 'wins': wins, 'passed': passed}
            if not summary['full_four_control_comparison']:
                self.ck('Necessary_gate_stop_controls_UNKNOWN', not recomputed[ROW]['passed']
                    and gate['decision'] == 'STOP_NECESSARY_GATE_FUTILITY_ADAPTIVE'
                    and all(rows[p]['arms'][a].get('status') == 'NOT_COMPUTED_UNKNOWN' and rows[p]['arms'][a].get('available') is False
                            for p in PATIENTS for a in (MEAN, SHRUNK, HARD)))
            self.record['patient_gate_reconstruction'] = recomputed
        else:
            self.ck('Failure_remains_computational_uncertainty', gate['decision'] == 'UNCERTAIN_COMPUTATION_NOT_EFFICACY' and gate['passed'] is False)
            self.record['patient_gate_reconstruction'] = {'status': 'NOT_COMPLETE_COMPUTATION_UNCERTAINTY', 'saved_gate': gate}
        self.record['unused_science_fit_allowance'] = {
            'number': card['fit_attempt_cap']-summary['counts']['total_supervised_fit_attempts'],
            'status': 'CLOSED_NO_SCIENTIFIC_RETRY', 'fits_reopened_by_audit': 0}
        return arith

    def cache_scalar_audit(self, cache, contract, summary):
        """Declared/cache receipt joins only; no geometry or NPZ payload parsing."""
        canon = lambda obj: json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)
        canonical_hash = hashlib.sha256(canon(contract).encode()).hexdigest()
        self.ck('Saved_cache_canonical_contract_hash', cache['contract_canonical_sha256'] == canonical_hash)
        self.ck('Saved_cache_observation_nativeN_identity', cache['observations'] == contract['observations']
                and cache['native_N'] == contract['native_N'])
        statF = {tuple(x['fitting']) for x in contract['statistics_catalog']}
        self.ck('Saved_cache_statistic_role_declarations', cache['statistics_roles'] == [list(F) for F in sorted(statF)])
        basepairs = {(tuple(x['fitting']), x['recipient']) for x in contract['required_baseline_catalog']}
        self.ck('Saved_cache_baseline_role_declarations', cache['baseline_roles'] ==
                [{'fitting': list(F), 'recipient': p} for F, p in sorted(basepairs)])
        joins = cache['source_joins']
        key = contract['baseline_source_config']['key']
        policy = contract['baseline_source_config']['policy']
        self.ck('Saved_cache_strict_source_config', joins['source_config_key'] == key and all(
            self.entry['card']['source_locks'][p]['sha256'] == sha for p, sha in joins['sources'].items()))
        nativeF = statF | {tuple(x for x in F if x != p) for F in statF for p in F}
        strictpairs = {(tuple(x for x in F if x != p), p) for F in statF for p in F}
        outerpairs = {(tuple(row['outer']), row['held']) for row in contract['roles']}
        declared = {'fitting': len(nativeF), 'crossfit_pairs': len(strictpairs),
                    'all_prediction_pairs': len(strictpairs | outerpairs), 'preparation_requests': 57,
                    'fit_requests': 57, 'prediction_requests': 114, 'prediction_cache_hits': 8}
        self.ck('Saved_historical_nuisance_counts', joins['strict_nuisance_counts'] == declared)
        for kind, expected, unique_status in (('preparations', nativeF, 'RETURNED'),
                ('fits', nativeF, 'ACCEPTED'), ('predictions', strictpairs | outerpairs, 'ACCEPTED')):
            receipts = joins['strict_nuisance_requests'][kind]
            seen, hits = set(), 0
            for index, row in enumerate(receipts):
                F = tuple(row['fitting'])
                item = (F, row['recipient']) if kind == 'predictions' else F
                fitting_hash = hashlib.sha256(canon(list(F)).encode()).hexdigest()
                common = (row['index'] == index and F == tuple(sorted(set(F))) and item in expected
                    and row['source_config_key'] == key and row['policy'] == policy
                    and row['fitting_sha256'] == fitting_hash)
                if kind == 'predictions' and row['status'] == 'CACHE_HIT':
                    good = common and item in seen and row['called'] is False
                    good = good and row['validation'] == 'ACCEPTED_CACHE_HIT_AFTER_PRIOR_PACKET'
                    hits += 1
                else:
                    good = common and item not in seen and row['called'] is True and row['status'] == unique_status
                    good = good and row['validation'] == 'ACCEPTED_UNIQUE'
                    if kind == 'predictions':
                        good = good and row['prediction_status'] == 'CONVERGED' and row['recipient'] not in F
                    seen.add(item)
                self.ck('Historical_nuisance_receipt:'+kind+':'+str(index), good)
            self.ck('Historical_nuisance_exact_coverage:'+kind, seen == expected
                and len(receipts) == (114 if kind == 'predictions' else 57) and hits == (8 if kind == 'predictions' else 0))
        journals, stats = cache['journals'], cache['stats']
        for kind, attempt, success in (('bytes', 'byte_read_attempts', 'byte_read_successes'),
                ('JSON', 'JSON_read_attempts', 'JSON_read_successes'), ('NPZ', 'NPZ_open_attempts', 'NPZ_open_successes'),
                ('images', 'image_attempts', 'images_loaded'), ('preparations', 'prepare_attempts', 'preparations_loaded'),
                ('baselines', 'baseline_attempts', 'baselines_loaded')):
            self.ck('Provider_scalar_journal_counts:'+kind, len(journals[kind]) == stats[attempt]
                and sum(x['status'] == 'ACCEPTED' for x in journals[kind]) == stats[success])
        self.ck('Provider_scalar_key_counts', stats['array_key_read_attempts'] == sum(len(x['keys']) for x in journals['NPZ'])
            and stats['array_key_read_successes'] == sum(k['status'] == 'ACCEPTED' for x in journals['NPZ'] for k in x['keys']))
        self.ck('Provider_scalar_byte_and_geometry_counts', stats['bytes_read'] == sum(x.get('actual', {}).get('bytes', 0) for x in journals['bytes'])
            and stats['geometry_JSON_reads'] == sum(bool(x['geometry']) for x in journals['JSON']))
        for name, value in stats.items():
            if isinstance(value, int):
                self.ck('Provider_final_snapshot_summary_join:'+name, summary['counts'].get('cache_'+name) == value)
        for row in journals['images']:
            if row['status'] == 'ACCEPTED':
                self.ck('Provider_image_metadata_identity:'+row['patient'], row['rows'] == contract['native_N'][row['patient']]
                    and row['operator_sha256'] == self.entry['card']['operator_sha256'][row['patient']])
        for row in journals['preparations']:
            self.ck('Provider_preparation_metadata_role', tuple(row['fitting']) in statF)
        for row in journals['baselines']:
            self.ck('Provider_baseline_metadata_role', (tuple(row['fitting']), row['recipient']) in basepairs)

    def execute(self):
        card, summary, np = self.entry['card'], self.entry['summary'], self.np
        manifest = self.jload(OUT/'output_manifest.json')
        expected = manifest['files']
        actual_set = {p.relative_to(ROOT).as_posix() for p in OUT.rglob('*') if p.is_file() and p.name != 'output_manifest.json'}
        self.ck('Output_manifest_exact_file_set', actual_set == set(expected))
        for rel, pin in expected.items():
            self.guard()
            p = contained(rel)
            actual_pin = identity(p)
            good = p.is_relative_to(OUT.resolve()) and actual_pin == pin
            self.ck('Opaque_output:'+rel, good)
            self.byte_checks.append({'path': rel, **actual_pin, 'verified': good, 'coverage': 'OPAQUE_BYTES_ONLY'})
        total = sum(x['bytes'] for x in self.byte_checks)
        full_total = total+(OUT/'output_manifest.json').stat().st_size
        self.ck('Exact_output_total_and_cap', total == manifest['total_bytes_without_manifest'] and full_total <= card['output_cap_bytes'])
        self.record['output_opaque_coverage'] = {'listed_files': len(expected), 'bytes_without_manifest': total,
            'files_including_manifest': len(expected)+1, 'bytes_including_manifest': full_total,
            'manifest_identity': identity(OUT/'output_manifest.json')}
        self.record['all_card_source_input_byte_pins'] = {
            table: [{'path': k, **identity(k), 'matches': identity(k) == v} for k, v in card[table].items()]
            for table in ('source_locks', 'input_locks')}
        contract = self.jload(card['cache_contract'])
        cj, rows = self.jload(OUT/'correction_journal.json'), self.jload(OUT/'patient_losses.json')
        cache = self.jload(OUT/'cache_journal.json')
        self.ck('Cache_contract_SHA_and_role_map', identity(card['cache_contract'])['sha256'] == card['cache_contract_sha256']
                and contract['roles'] == card['roles'] and contract['observations'] == card['observations'])
        arith = self.scalar_audit(rows, cj, cache, summary)
        self.cache_scalar_audit(cache, contract, summary)
        root_result = self.entry['root_result']
        self.ck('Root_failure_ledger_matches_actual_saved_journal',
            root_result['new_scientific_fit_attempts'] == summary['counts']['total_supervised_fit_attempts']
            and root_result['accepted_fits'] == sum(f['status'] == 'CONVERGED' for f in cj['fits'])
            and root_result['failed_fits'] == sum(f['status'] == 'FAILED' for f in cj['fits'])
            and root_result['predictions'] == len(cj['predictions'])
            and root_result['outer_selections'] == len(cj['selections'])
            and root_result['arithmetic_audits'] == len(cj['arithmetic_audits'])
            and root_result['unused_fit_slots'] == self.record['unused_science_fit_allowance']['number']
            and root_result['unused_slots_status'] == 'CLOSED_NO_REAL_RETRY_OR_NEW_SOLVER_REPAIR'
            and root_result['new_scientific_invocations'] == 1 and root_result['scientific_retries'] == 0)
        self.ck('Root_output_ledger_matches_exact_opaque_set', root_result['output_files'] == len(expected)+1
                and root_result['output_bytes'] == full_total
                and {x['path'] for x in root_result['outputs']} == actual_set | {(OUT/'output_manifest.json').relative_to(ROOT).as_posix()}
                and all(identity(x['path']) == {'sha256': x['sha256'], 'bytes': x['bytes']} for x in root_result['outputs']))
        if summary['status'] == 'FAILED_COMPUTATION_UNCERTAIN':
            self.ck('Root_preserves_unknown_utility_and_controls', root_result['candidate_MSE'] is None
                and root_result['patient_wins'] is None and root_result['full_four_control_comparison'] is False
                and root_result['controls_status'] == {arm: 'NOT_COMPUTED_UNKNOWN' for arm in (MEAN, SHRUNK, HARD)})
        if any(not c['passed'] for c in self.checks):
            raise ValueError('Metadata/scalar mismatch; selected payload actions withheld')
        models = {f['key']: f for f in cj['fits']}
        statistics = {tuple(x['fitting']): x for x in contract['statistics_catalog']}
        baselines = {(tuple(x['fitting']), x['recipient']): x for x in contract['required_baseline_catalog']}
        images = {x['patient']: x for x in contract['image_only_sources']}
        for sel in cj['selections']:
            if sel['arm'] != CANDIDATE:
                continue
            p, F, chosen = sel['held'], tuple(sel['outer']), sel['selected']
            signature = {'fitting': sorted(F), 'arm': CANDIDATE, 'lambda': float(chosen['lambda']), 'tau': None}
            key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:24]
            suffix = hashlib.sha256(repr((key, p, float(chosen['alpha']))).encode()).hexdigest()[:20]
            modelpath, predpath = OUT/('model_'+key+'.npz'), OUT/('prediction_'+suffix+'.npz')
            if (key not in models or models[key]['status'] != 'CONVERGED' or not modelpath.exists() or not predpath.exists()
                    or not modelpath.with_suffix('.json').exists() or not predpath.with_suffix('.json').exists()):
                self.missing.append({'patient': p, 'model': key, 'selected_prediction': suffix,
                    'status': 'NOT_SAVED_UNCOVERED', 'reason': 'Genuine complete saved selected model/field not present; no recovery'})
                continue
            modelmeta = self.jload(modelpath.with_suffix('.json'))
            model = self.payload(modelpath, ('coef', 'feature_mean', 'feature_sd'))
            statentry, baseentry, imageentry = statistics[F], baselines[(F, p)], images[p]
            smeta = self.jload(statentry['json'])
            stats = self.payload(statentry['npz'], ('H', 'h', 'T', 'r', 'feature_mean', 'feature_sd'))
            baseline = self.payload(baseentry['npz'], ('field',))['field']
            packet = self.payload(predpath, ('baseline', 'correction', 'applied_correction', 'raw', 'deployed', 'field', 'unclipped_field', 'raw_field'))
            image = self.payload(imageentry['encoder']['path'], ('embeddings', 'spot_ids', 'grid_xy', 'pixel_xy'), image=True)
            relative, anchored, tumor, stroma, operator = self.geometry(imageentry['geometry_ID_JSON']['path'], image)
            ophash = None if operator is None else hashlib.sha256(operator.astype('<f8').tobytes()).hexdigest()
            self.ck('Selected_original_operator:'+p, ophash == card['operator_sha256'][p])
            self.ck('Selected_outer_model_map_roles:'+p,
                modelmeta['patients'] == list(F) == smeta['patients'] and modelmeta['arm'] == CANDIDATE
                and modelmeta['feature_dimension'] == 773 and modelmeta['status'] in ('CONVERGED', 'ZERO_CORRECTION')
                and modelmeta['lambda'] == chosen['lambda'] and modelmeta['tau'] is None and chosen['alpha'] == 1
                and modelmeta['sigma'] == smeta['sigma'] and modelmeta['c_F'] == smeta['c_F']
                and np.array_equal(model['feature_mean'], stats['feature_mean'])
                and np.array_equal(model['feature_sd'], stats['feature_sd']))
            self.charge('selected_candidate_forwards')
            rawfeatures = np.column_stack((np.ones(len(image['embeddings'])), image['embeddings'].astype(float),
                                          np.nan_to_num(relative, nan=0.), anchored, tumor, stroma))
            phi = (rawfeatures-model['feature_mean'])/model['feature_sd']
            correction = modelmeta['sigma']*(phi @ model['coef'])
            applied, raw = chosen['alpha']*correction, baseline+chosen['alpha']*correction
            deployed = np.clip(raw, 0., 1.)
            values = {'baseline': baseline, 'correction': correction, 'applied_correction': applied,
                      'raw': raw, 'deployed': deployed, 'field': deployed, 'unclipped_field': raw, 'raw_field': raw}
            errors = {name: float(np.max(np.abs(packet[name]-value))) for name, value in values.items()}
            self.ck('Selected_once_full_field:'+p, all(v <= 2e-14 for v in errors.values())
                and len(deployed) == contract['native_N'][p] and np.isfinite(deployed).all()
                and np.all((baseline >= 0) & (baseline <= 1))
                and np.array_equal(packet['field'], np.clip(packet['unclipped_field'], 0, 1)))
            score = rows[p]['arms'].get(CANDIDATE)
            if score and score.get('available'):
                beta, rawbeta = 5000*float(operator @ deployed), 5000*float(operator @ raw)
                self.ck('Selected_common_report:'+p, self.close(beta, score['predicted_gradient'], 2e-12)
                    and self.close(rawbeta, score['raw_fitting_field_diagnostic']['predicted_gradient'], 2e-12)
                    and self.close((beta-score['observed_gradient'])**2, score['squared_error'], 2e-12)
                    and int(np.sum((raw < 0) | (raw > 1))) == score['raw_fitting_field_diagnostic']['outside_fraction_rows'])
            self.fields.append({'patient': p, 'model': key, 'prediction': suffix,
                                'status': 'RECONSTRUCTED_ONCE', 'rows': len(deployed), 'max_absolute_errors': errors})
            saved = models[key]['diagnostics']['certificate']
            computed = self.fixed_certificate(stats, smeta, model['coef'], saved, chosen['lambda'])
            self.ck('Selected_fixed_certificate_acceptance:'+p, computed['accepted'] is True and saved['accepted'] is True)
            differences = {}
            for name, value in computed.items():
                if name not in saved or value is None or isinstance(value, (str, bool)):
                    continue
                if isinstance(value, np.ndarray):
                    self.ck('Selected_certificate_array:'+p+':'+name, np.allclose(value, saved[name], rtol=0, atol=5e-12))
                elif isinstance(value, (int, float)) and saved[name] is not None:
                    differences[name] = abs(float(value)-float(saved[name]))
                    self.ck('Selected_certificate_scalar:'+p+':'+name, self.close(value, saved[name]))
            self.certificates.append({'patient': p, 'model': key, 'computed': computed,
                'fixed_saved_coefficient_and_multipliers': True, 'scalar_absolute_differences': differences,
                'eigen_support': 'Independent eigh of immutable selected outer H, original773 signed coordinates; no statistic regeneration'})
            self.current_lambda = float(chosen['lambda'])
            recomputed_arithmetic = self.arithmetic_check(stats, smeta, model['coef'], saved)
            source_arithmetic = arith[key]
            self.ck('Selected_arithmetic_acceptance:'+p, recomputed_arithmetic['accepted'] and source_arithmetic['accepted'])
            for name, value in recomputed_arithmetic.items():
                if isinstance(value, np.ndarray):
                    self.ck('Selected_arithmetic_array:'+p+':'+name, np.allclose(value, source_arithmetic[name], rtol=0, atol=5e-12))
                elif isinstance(value, (float, int)) and not isinstance(value, bool):
                    self.ck('Selected_arithmetic_scalar:'+p+':'+name, self.close(value, source_arithmetic[name]))
                elif value is None or isinstance(value, bool):
                    self.ck('Selected_arithmetic_branch:'+p+':'+name, value == source_arithmetic[name])
            self.arithmetic.append({'patient': p, 'model': key, 'computed': recomputed_arithmetic,
                'scope': 'Unchanged original numerical tolerances only; no exact feasibility/minimizer or transfer claim'})
            self.checkpoint('RUNNING_SINGLE_SAVED_AUDIT')
            self.guard()
        self.ck('Complete_closed_candidate_requires_all8_saved_fields',
                summary['status'] != 'CLOSED' or len(self.fields) == 8)
        self.record['coverage_matrix'] = {
            'all_run_output_and_card_source_input_pins': 'OPAQUE_BYTES_ONLY',
            'all_saved_fit_selection_tuner_controls_patient_gate_cap_journals': 'SAVED_SCALAR_ONLY',
            'selected_candidate_field_patients': [r['patient'] for r in self.fields],
            'selected_fixed_certificate_patients': [r['patient'] for r in self.certificates],
            'selected_arithmetic_patients': [r['patient'] for r in self.arithmetic],
            'unselected_and_strong_control_matrices_fields': 'UNKNOWN_SCALAR_OPAQUE_ONLY',
            'failed_unsaved_vectors': 'NOT_SAVED_UNCOVERED',
            'original_H_h_T_r_targets': 'FROZEN_INPUTS_NOT_REGENERATED',
            'pre_restoration_vectors': 'NOT_RECONSTRUCTED_IF_ABSENT'}

    def finish(self, error=None):
        try:
            self.guard()
        except Exception as resource_error:
            if error is None:
                error = resource_error
        failed = [x for x in self.checks if not x['passed']]
        status = ('AUDIT_ATTEMPT_FAILED_PRESERVED_NO_AUTOMATIC_REPLAY' if error else
                  'HOLD_SAVED_AUDIT_MISMATCH' if failed else
                  'ACCEPTED_SAVED_OUTPUTS_WITH_EXPLICIT_SELECTED_AND_SCALAR_LIMITS')
        self.record['scientific_audit_acceptance'] = None if error or failed else {
            'decision': status, 'scientific_result_status': self.entry['summary']['status'],
            'scope': 'Saved byte/scalar semantics plus genuinelysaved selected candidate reconstruction/certificates/arithmetic only'}
        self.record['check_summary'] = {'total': len(self.checks), 'passed': len(self.checks)-len(failed), 'failed': failed}
        self.record['completed_utc'] = datetime.now(timezone.utc).isoformat()
        self.record['resources'] = {'wall_seconds': time.monotonic()-self.start,
            'cpu_seconds': time.process_time()-self.cpu,
            'peak_memory_bytes': max(self.sampled, getattr(self.proc.memory_info(), 'peak_wset', self.sampled))}
        if error:
            self.record['failure'] = {'error': repr(error), 'traceback': traceback.format_exc(),
                                     'retry_permission': 'None; no automatic payload/solve/forward replay'}
        self.record['limits'] = ['Original H/h/T/r/targets not regenerated from molecular input or nuisance refits.',
            'Unselected and all strong controls have scalar/opaque coverage only; selected candidate matrix coverage listed explicitly.',
            'Failed unsaved vectors remain absent; pre-restoration vector motion is not recreated.',
            'Numerical tolerance acceptance is not exact feasibility, exact minimization, held safety or isolated guard causality.',
            'One repeatedly adaptive HER2ST source, unknown patient independence/pretraining overlap, ncal0, no confirmation/physical cost/fullN3.']
        self.checkpoint(status)
        original = self.record['preexecution_frozen_MD_exact']
        tail = '\n## Actual saved-only audit\n\n'+status+'. '+str(len(self.checks)-len(failed))+'/'+str(len(self.checks))+' checks.\n\n'
        tail += 'Actual action counts: '+json.dumps(self.counts, sort_keys=True)+'.\n\n'
        tail += 'Science remains '+self.entry['summary']['status']+'; only genuinelysaved selected items were audited.\n\n'
        tail += '\n'.join('- '+x for x in self.record['limits'])+'\n'
        if error:
            tail += '\nAudit failure: '+repr(error)+'. No replay is authorized.\n'
        MP.write_text(original+tail, encoding='utf-8')
        return {'status': status, 'check_summary': self.record['check_summary'], 'counts': self.counts,
                'owned_files': [{'path': str(p), **identity(p)} for p in (JP, MP)]}


def main():
    if len(sys.argv) != 2:
        raise SystemExit('Require one explicit root saved-audit release JSON path; no default execution')
    clock_start, cpu_start = time.monotonic(), time.process_time()
    entry = entry_guard(sys.argv[1])
    entry.update(audit_clock_start=clock_start, audit_cpu_start=cpu_start)
    # Permission and actual science EXIT have already been checked above.
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    import psutil
    selected = any(entry['budget'][key] for key in ('selected_candidate_forwards_max',
                   'selected_fixed_certificates_max', 'selected_arithmetic_rechecks_max',
                   'selected_saved_H_eigendecompositions_max', 'selected_saved_NPZ_max',
                   'image_encoder_NPZ_max', 'geometry_JSON_max', 'selected_null_support_SVD_max'))
    np = scipy_linalg = None
    if selected:
        import numpy as np
        import scipy.linalg as scipy_linalg
        from threadpoolctl import threadpool_limits
    audit = Audit(entry, np, scipy_linalg, psutil)
    error = None
    try:
        if selected:
            with threadpool_limits(limits=1):
                audit.execute()
        else:
            audit.execute()
    except Exception as exc:
        error = exc
    answer = audit.finish(error=error)
    print(json.dumps(answer, indent=2, allow_nan=False))
    return 0 if answer['status'].startswith('ACCEPTED') else 1


if __name__ == '__main__':
    sys.exit(main())
