"""T10 distribution response; CPU float64, source-only transformations.

Source construction only until separately admitted. No fit, data read, or numeric
work occurs on import. Public fit/predict and saved-state/new-H seams are explicit.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import time
import uuid
import zipfile

import numpy as np
import psutil
from scipy.linalg import solve_triangular
from threadpoolctl import threadpool_limits
from work.research_hub_20261016 import d407_encoded_Hfield_v045 as E

H = E.H
HField = E.HField
make_Hfield = E.make_Hfield
SCHEMA = 'd407.distribution_response.v045.T10'
MODES = ('paired_fe', 'paired_pooled', 'additive_fe', 'gpoly_fe')
FEATURE_DIMS = dict(paired_fe=1088, paired_pooled=1088, additive_fe=64, gpoly_fe=2144)
CONTRACT_SHA256 = 'efc3a95a8649f0dbd1e089af4f05a00e551adb38999bbb015aa48f317e7cbac1'
GENES = 256
LAMBDA = .01


class Incomplete(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise ValueError(message)


def array_sha(value):
    return E.array_sha(value)


class Budget:
    """Entry-origin limits, including loading, transforms, qualification and save."""
    def __init__(self, config):
        self.start = time.monotonic()
        self.seconds = float(config.get('solver_seconds', 240.))
        require(30. < self.seconds <= 240., 'total time <=240 and >30 seconds')
        require(config.get('probe_reserve_seconds', 30.) == 30., 'fixed30 probe reserve')
        require(config.get('max_steps', 100) == 100, '100MAX unchanged')
        self.deadline = self.start + self.seconds
        self.learning_deadline = self.deadline - 30.
        self.process = psutil.Process()
        self.peak_private = 0
        self.minimum_available = None

    def check(self, qualification=False, allocate=0):
        require(allocate >= 0, 'allocation reservation')
        if time.monotonic() >= (self.deadline if qualification else self.learning_deadline):
            raise Incomplete('TOTAL_TIME' if qualification else 'LEARNING_TIME_PROBE_RESERVE')
        info = self.process.memory_info()
        private = int(getattr(info, 'private', info.rss))
        available = int(psutil.virtual_memory().available)
        self.peak_private = max(self.peak_private, private)
        self.minimum_available = available if self.minimum_available is None else min(self.minimum_available, available)
        if private + allocate > 3*1024**3 or available - allocate < 2*1024**3:
            raise Incomplete('PRIVATE3GiB_OR_OSAVAILABLE2GiB')


def _raw(bank, row, budget=None, qualification=False):
    if budget:
        budget.check(qualification, allocate=8*2*197*768*4)
    t = np.asarray(bank.data['tokens'][row], dtype=np.float64)
    w = np.asarray(bank.data['weights'][row], dtype=np.float64)
    require(t.shape == (2,197,768) and np.isfinite(t).all(), 'full197x768 local/context input')
    require(w.shape == (196,) and np.isfinite(w).all() and (w >= 0).all() and np.isfinite(w.sum()) and w.sum() > 0, 'local196 nonnegative positive-sum weights')
    # CLS has no patch mass; complete input identity retains it but model excludes it.
    return t[:,1:], np.stack((w/w.sum(), np.full(196,1/196)))


def _universe(bank):
    result = {}
    for case, sid in zip(bank.meta['cases'], bank.meta['ids']):
        result.setdefault(case, []).append(sid)
    return result


def _fields(bank, fields, panel):
    require(len(fields) == 2 and len({f['case'] for f in fields}) == 2, 'frozen two-source patient contract')
    universe = _universe(bank)
    for f in fields:
        require(list(f['ids']) == universe.get(f['case']) and len(f['ids']) == 36, 'complete frozen ROI36 in bank order')
        require(isinstance(f['case'],str) and all(isinstance(s,str) for s in f['ids']), 'stable string patient/spot identities')
        require(len(set(f['ids'])) == 36 and len(f['rows']) == 36, 'unique complete source IDs/rows')
        y = np.asarray(f['y']); m = np.asarray(f['mask'])
        require(m.dtype == np.bool_ and y.shape == m.shape == (36,len(panel)) and m.any(), 'native fixedpanel masks/shape/support')
        v = y[m]
        require(np.isfinite(v).all() and (v >= 0).all() and np.equal(v,np.floor(v)).all(), 'observed native integer counts including zeros')
    return universe


def fit_transform(bank, fields, budget):
    """Every fitted statistic includes all source H spots; never gene masks."""
    budget.check(allocate=8*72*2144*4)
    rows = [r for f in fields for r in f['rows']]
    mass = np.concatenate([np.full(len(f['rows']),1/(len(fields)*len(f['rows']))) for f in fields])
    mean = np.zeros((2,768))
    for row, q in zip(rows,mass):
        t,w = _raw(bank,row,budget)
        mean += q*np.einsum('rt,rtd->rd',w,t)
    variance = np.zeros_like(mean)
    for row,q in zip(rows,mass):
        t,w = _raw(bank,row,budget)
        variance += q*np.einsum('rt,rtd->rd',w,(t-mean[:,None,:])**2)
    require(np.isfinite(variance).all(), 'finite source token variance')
    active = variance >= 1e-12
    scale = np.sqrt(np.where(active,variance,1.))
    rng = np.random.Generator(np.random.PCG64(405))
    omega=[];phase=[]
    for role in range(2):
        omega.append(rng.standard_normal((32,768))/math.sqrt(768))
        phase.append(rng.uniform(0.,2*math.pi,32))
    arrays = dict(token_mean=mean, token_scale=scale, token_active=active,
                  omega=np.asarray(omega), phase=np.asarray(phase))
    embedding = np.stack([_embedding(bank,r,arrays,budget) for r in rows])
    emean = np.einsum('n,nrd->rd',mass,embedding)
    erms = np.sqrt(np.einsum('n,nrd->rd',mass,(embedding-emean)**2))
    arrays.update(embedding_mean=emean,embedding_scale=np.maximum(erms,1e-6))
    return arrays, (embedding-emean)/arrays['embedding_scale']


def _embedding(bank,row,a,budget=None,qualification=False):
    t,w = _raw(bank,row,budget,qualification)
    z = ((t-a['token_mean'][:,None,:])/a['token_scale'][:,None,:])*a['token_active'][:,None,:]
    return np.stack([w[r] @ (math.sqrt(2/32)*np.cos(z[r]@a['omega'][r].T+a['phase'][r])) for r in range(2)])


def features(embedding, mode):
    require(mode in MODES, 'fixed control identity')
    a,b = embedding[:,0],embedding[:,1]
    blocks = [a/math.sqrt(32), b/math.sqrt(32)]
    if mode != 'additive_fe':
        blocks.append((a[:,:,None]*b[:,None,:]).reshape(len(a),1024)/32)
    if mode == 'gpoly_fe':
        for role in (a,b):
            blocks.append(role**2/32)
            blocks.append(np.stack([math.sqrt(2)*role[:,j]*role[:,k]/32 for j in range(32) for k in range(j+1,32)],axis=1))
    z = np.concatenate(blocks,axis=1)
    require(z.shape[1] == FEATURE_DIMS[mode] and np.isfinite(z).all(), 'finite exact feature schema')
    return z


def prepare_problem(z,fields,mode):
    y = np.concatenate([np.where(f['mask'],f['y'],0.) for f in fields]).astype(np.float64)
    mask = np.concatenate([f['mask'] for f in fields])
    weights = np.concatenate([np.full(len(f['rows']),1/(len(fields)*np.asarray(f['mask']).sum())) for f in fields])
    patient = np.concatenate([np.full(len(f['rows']),p,dtype=int) for p,f in enumerate(fields)])
    return dict(z=z,y=y,mask=mask,weights=weights,patient=patient,mode=mode,patients=len(fields),penalty=LAMBDA/GENES)


def gene_design(problem,g):
    ix = np.flatnonzero(problem['mask'][:,g])
    require(0 < len(ix) <= 72, 'supported gene <=72 source rows')
    x = problem['z'][ix].copy(); t = problem['y'][ix,g].copy(); d = problem['weights'][ix]
    patients = problem['patient'][ix]; means=[]
    if problem['mode'] == 'paired_pooled':
        xm = np.average(x,axis=0,weights=d); ym = float(np.average(t,weights=d))
        x -= xm; t -= ym; means.append((xm,ym))
    else:
        for p in range(problem['patients']):
            take = patients == p
            if not take.any():
                continue
            xm = x[take].mean(0); ym = float(t[take].mean())
            means.append((xm,ym));x[take] -= xm;t[take] -= ym
    return x,t,d,means


def evaluate(problem,coefficients,budget,qualification=False,gradient=True):
    budget.check(qualification,allocate=coefficients.nbytes*3)
    out = np.zeros_like(coefficients) if gradient else None
    alpha = np.zeros(GENES); residual=[]; support=[]; losses=[]
    for g in range(GENES):
        budget.check(qualification)
        x,t,d,means = gene_design(problem,g)
        beta = coefficients[:,g]; error = x@beta-t
        losses.append(float(d@(error*error)))
        alpha[g] = np.mean([ym-xm@beta for xm,ym in means])
        support.append(len(means) if problem['mode'] != 'paired_pooled' else len(np.unique(problem['patient'][problem['mask'][:,g]])))
        if gradient:
            normal = x.T@(d*error)+problem['penalty']*beta
            out[:,g] = 2*normal
            rhs = x.T@(d*t)
            residual.append(float(np.max(np.abs(normal))/max(1.,float(np.max(np.abs(rhs))))))
    J = math.fsum(losses)+problem['penalty']*float(np.sum(coefficients**2))
    require(np.isfinite(J) and np.isfinite(alpha).all() and (out is None or np.isfinite(out).all()), 'finite unbounded objective/full gradient')
    raw = problem['z']@coefficients+alpha
    native_risk = float(np.sum(problem['weights'][:,None]*np.where(problem['mask'],(np.maximum(0.,raw)-problem['y'])**2,0.)))
    require(np.isfinite(native_risk), 'finite native clipped source risk')
    return dict(J=J,R=native_risk,gradient=out,alpha=alpha,residual=residual,support=support)


def _fit(fields,config,budget,report):
    mode = config.get('mode','paired_fe'); panel = list(config['panel'])
    require(mode in MODES and config.get('seed',405) == 405, 'fixedmode seed405')
    require(len(panel) == GENES and len(set(panel)) == GENES and all(isinstance(g,str) for g in panel), 'unique fixed256 string genes')
    budget.check()
    bank,_ = H.rows(fields)
    universe = _fields(bank,fields,panel)
    arrays, embedding = fit_transform(bank,fields,budget)
    z = features(embedding,mode); problem = prepare_problem(z,fields,mode)
    coefficients = np.zeros((FEATURE_DIMS[mode],GENES))
    initial = evaluate(problem,coefficients,budget)
    report.update(initial_J=initial['J'],accepted_steps=0,numerical_trials=1,completed_gene_solves=0)
    # One prospective transaction; partial genes never become a saved predictor.
    for g in range(GENES):
        budget.check(allocate=8*(72*FEATURE_DIMS[mode]*4+72*72*4))
        x,t,d,_ = gene_design(problem,g)
        root = np.sqrt(d); a = root[:,None]*x; v = root*t
        kernel = a@a.T
        kernel.flat[::len(kernel)+1] += problem['penalty']
        chol = np.linalg.cholesky(kernel)
        q = solve_triangular(chol.T,solve_triangular(chol,v,lower=True,check_finite=True),lower=False,check_finite=True)
        coefficients[:,g] = a.T@q
        report['completed_gene_solves'] += 1
        budget.check()
    final = evaluate(problem,coefficients,budget)
    require(final['J'] <= initial['J'] and max(final['residual']) <= 1e-10, 'finite descent and infinity normal-equation residual<=1e-10')
    budget.check()
    report['transaction_candidate_complete'] = True
    norm = float(np.linalg.norm(final['gradient'].ravel(order='C')))
    direction = -final['gradient']  # ORIGINAL full, unnormalized gJ in unbounded B coordinates
    panel_scale = max(1.,float(problem['y'][problem['mask']].max()))
    probes=[]
    for k in range(12):
        step = GENES*2.**(-k)
        probe = evaluate(problem,coefficients+step*direction,budget,qualification=True,gradient=False)
        probes.append(dict(k=k,step=step,J=probe['J'],R=probe['R'],drop=final['J']-probe['J'],relative_drop=(final['J']-probe['J'])/max(1.,abs(final['J'])),alpha_sha256=array_sha(probe['alpha'])))
    drop = max(0.,max(p['drop'] for p in probes))/max(1.,abs(final['J']))
    require(drop <= 1e-4, 'all12 panel-scaled unnormalized gJ relative-J probes threshold1e-4')
    raw = z@coefficients+final['alpha']
    native_risk = float(np.sum(problem['weights'][:,None]*np.where(problem['mask'],(raw-problem['y'])**2,0.)))
    changed = bool(np.any(coefficients != 0.))
    require(not changed or final['J'] < initial['J'], 'changed minimizer requires actual strict descent')
    accepted = int(changed)
    report.update(status='QUALIFIED',accepted_steps=accepted,J=final['J'],R=final['R'],native_unclipped_source_risk=native_risk,
                  relative_normal_residuals=final['residual'],full_gradient_norm=norm,full_gradient_infinity=float(np.max(np.abs(final['gradient']))),
                  source_native_panel_scale=panel_scale,probe_step_panel_size=GENES,probe_direction_norm=float(np.linalg.norm(direction)),probes=probes,
                  maximum_positive_relative_J_drop=drop,finite_trace=[dict(accepted=0,J=initial['J']),dict(accepted=accepted,J=final['J'])])
    arrays.update(B=coefficients,alpha=final['alpha'],supported_patient_counts=np.asarray(final['support'],dtype=np.int64),
                  full_gradient=final['gradient'],relative_normal_residuals=np.asarray(final['residual']))
    budget.check(True)
    meta = dict(schema=SCHEMA,contract_sha256=CONTRACT_SHA256,mode=mode,panel=panel,seed=405,lambda_value=LAMBDA,lambda_effective=LAMBDA/GENES,
                objective='sum_observed 1/(P*Np) centered_error^2 + (.01/256)sum_B_squared; pooled weighted-global centering',
                feature_order='a/sqrt32,b/sqrt32,outer(a,b).C/32; gpoly append roleL diag then lexoffdiag, roleC diag then lexoffdiag',
                input_measure='197x768 input; CLS excluded;196 localweighted/contextuniform patches; no token-index pairing',
                bank=str(bank.path),bank_sha256=H.sha(bank.path),whole_H_universe=universe,
                source_cases=[f['case'] for f in fields],source_ids=[list(f['ids']) for f in fields],
                source_mask_sha256=[array_sha(np.asarray(f['mask'])) for f in fields],source_target_sha256=[array_sha(np.asarray(f['y'])) for f in fields],
                encoding_contract=E.encoding_contract(bank),source_panel_scale=panel_scale,
                implementation_sha256=H.sha(__file__),loader_sha256=H.sha(H.__file__),Hfield_source_sha256=H.sha(E.__file__),
                arrays_sha256={key:array_sha(v) for key,v in arrays.items()},fitting=report.copy(),scientific_evidence=False)
    budget.check(True)
    return dict(arrays=arrays,meta=meta)


def fit(fields,config):
    """Return (state,receipt); failed/partial transactions return no predictor."""
    report = dict(status='RUNNING',accepted_steps=0,completed_gene_solves=0,scientific_evidence=False)
    budget = Budget(config)
    try:
        with threadpool_limits(limits=1):
            state = _fit(fields,config,budget,report)
        budget.check(True)
        report.update(seconds=time.monotonic()-budget.start,peak_private_bytes=budget.peak_private,minimum_OS_available_bytes=budget.minimum_available)
        state['meta']['fitting'] = report.copy()
        if config.get('state_path') is not None:
            report['publication_evidence'] = save_state(state,config['state_path'],budget=budget)
        else:
            budget.check(True)
        report['seconds'] = time.monotonic()-budget.start
        return state,report
    except (ValueError,RuntimeError,np.linalg.LinAlgError,MemoryError,OSError) as error:
        report.update(status='NUMERICAL_INCOMPLETE',proposed_accepted_steps=report.get('accepted_steps',0),accepted_steps=0,reason=type(error).__name__+': '+str(error),seconds=time.monotonic()-budget.start,
                      peak_private_bytes=budget.peak_private,minimum_OS_available_bytes=budget.minimum_available)
        report['publication_evidence'] = getattr(error,'publication_evidence',None)
        return None,report


def _validate_state(state):
    meta=state['meta'];a=state['arrays']
    require(meta['schema'] == SCHEMA and meta['mode'] in MODES and meta['contract_sha256'] == CONTRACT_SHA256, 'saved schema/control/contract identity')
    encoding=meta['encoding_contract']
    require(encoding['schema'] == 'd407.program.complete_Hfield.v1' and encoding['roles'] == ['local','context'] and encoding['tokens_per_role'] == 197 and encoding['channels'] == 768, 'saved encoded role/grid schema')
    require(np.dtype(encoding['token_dtype']).kind == 'f' and np.dtype(encoding['weight_dtype']).kind == 'f', 'encoded float dtype')
    require(meta['lambda_value'] == LAMBDA and meta['lambda_effective'] == LAMBDA/GENES, 'fixed penalty identity')
    require(len(meta['panel']) == GENES and len(set(meta['panel'])) == GENES and all(isinstance(g,str) for g in meta['panel']), 'saved gene identity')
    specs=_array_specs(meta['mode'])
    require(set(a) == set(specs), 'exact saved array inventory')
    for key,(shape,dtype) in specs.items():
        require(a[key].shape == shape and a[key].dtype == np.dtype(dtype) and np.isfinite(a[key]).all(), 'finite exact saved shape/dtype: '+key)
    require((a['token_scale'] > 0).all() and (a['embedding_scale'] >= 1e-6).all(), 'positive frozen scales')
    require(((a['supported_patient_counts'] >= 1)&(a['supported_patient_counts'] <= 2)).all(), 'source patient support')
    require(set(a) == set(meta['arrays_sha256']) and all(array_sha(v) == meta['arrays_sha256'][k] for k,v in a.items()), 'saved complete array identity')
    return meta,a


def _array_specs(mode):
    return dict(token_mean=((2,768),'float64'),token_scale=((2,768),'float64'),token_active=((2,768),'bool'),
                omega=((2,32,768),'float64'),phase=((2,32),'float64'),embedding_mean=((2,32),'float64'),embedding_scale=((2,32),'float64'),
                B=((FEATURE_DIMS[mode],GENES),'float64'),alpha=((GENES,),'float64'),supported_patient_counts=((GENES,),'int64'),
                full_gradient=((FEATURE_DIMS[mode],GENES),'float64'),relative_normal_residuals=((GENES,),'float64'))


def predict_Hfield(state,field,requested_ids=None):
    """New lawful H only; no bank, source RNA, query calibration or fit access."""
    meta,a = _validate_state(state)
    require(isinstance(field,HField) and field.encoding == meta['encoding_contract'], 'typed compatible encoded Hfield')
    require(field.roi_id and field.ids == field.complete_ids and field.ids and len(set(field.ids)) == len(field.ids), 'wholeROI unique IDs')
    contract=meta['encoding_contract'];n=len(field.ids)
    require(field.tokens.shape == (n,2,197,768) and field.weights.shape == (n,196), 'complete encoded field shape')
    require(field.tokens.dtype.str == contract['token_dtype'] and field.weights.dtype.str == contract['weight_dtype'], 'encoded dtype compatibility')
    require(array_sha(field.tokens) == field.tokens_sha256 and array_sha(field.weights) == field.weights_sha256, 'sealed H payload identity')
    bank = type('ProvidedH',(),{'data':dict(tokens=field.tokens,weights=field.weights)})()
    with threadpool_limits(limits=1):
        emb = np.stack([_embedding(bank,r,a) for r in range(n)])
        emb = (emb-a['embedding_mean'])/a['embedding_scale']
        raw = features(emb,meta['mode'])@a['B']+a['alpha']
    require(np.isfinite(raw).all(), 'finite native H-only response')
    result = np.maximum(0.,raw)
    if requested_ids is not None:
        require(len(set(requested_ids)) == len(requested_ids) and set(requested_ids) <= set(field.ids), 'unique requested slices of wholeROI')
        index={sid:i for i,sid in enumerate(field.ids)};result=result[[index[s] for s in requested_ids]]
    require(array_sha(field.tokens) == field.tokens_sha256 and array_sha(field.weights) == field.weights_sha256, 'H payload unchanged')
    return result


def predict(state,h,config):
    meta,_ = _validate_state(state)
    require(not ({'y','mask'} & set(h)) and h['case'] not in meta['source_cases'], 'independent H-only query')
    require(h['bank'] == meta['bank'] and H.sha(h['bank']) == meta['bank_sha256'], 'immutable admitted bank')
    require(list(h['ids']) == meta['whole_H_universe'].get(h['case']), 'full declared heldROI')
    bank,_ = H.rows([h])
    # Preserve actual dtype for encoding compatibility; only bounded H payload copied.
    field = make_Hfield(roi_id=h['case'],ids=h['ids'],complete_ids=h['ids'],
                        tokens=np.asarray(bank.data['tokens'][h['rows']]),weights=np.asarray(bank.data['weights'][h['rows']]),encoding=E.encoding_contract(bank))
    return predict_Hfield(state,field,h.get('requested_ids',config.get('requested_ids')))


def save_state(state,path,budget=None):
    """Exclusive archive publication; failed bytes and an explicit receipt survive.

    Archive numerical qualification alone is not publication qualification. A
    matching QUALIFIED sidecar is mandatory at reload. No existing path is replaced.
    """
    _validate_state(state)
    if budget:
        budget.check(True)
    path=Path(path);require(not path.exists(), 'new private saved-state path required')
    path.parent.mkdir(parents=True,exist_ok=True)
    transaction=uuid.uuid4().hex
    temporary=path.with_name(path.name+'.'+transaction+'.partial')
    receipt_path=path.with_name(path.name+'.'+transaction+'.publication.json')
    meta=dict(state['meta'],publication=dict(transaction=transaction,receipt_file=receipt_path.name,readiness='REQUIRES_QUALIFIED_PUBLICATION_RECEIPT'))
    encoded=json.dumps(meta,sort_keys=True,allow_nan=False)
    require(len(encoded.encode('utf-8')) <= 2*1024**2, 'metadata2MiB unchanged')
    evidence=dict(transaction=transaction,archive=str(path),partial=str(temporary),receipt=str(receipt_path),status='INCOMPLETE',published=False)
    # Hold an exclusively created own receipt descriptor so later failure updates
    # cannot overwrite a raced third-party path. It remains INCOMPLETE until final.
    receipt=receipt_path.open('x',encoding='utf-8')
    def record():
        receipt.seek(0);receipt.truncate();json.dump(evidence,receipt,sort_keys=True,allow_nan=False)
        receipt.flush();os.fsync(receipt.fileno())
    try:
        record()
        with temporary.open('xb') as stream:
            np.savez_compressed(stream,__meta__=np.asarray(encoded),**state['arrays'])
            stream.flush();os.fsync(stream.fileno())
        if budget:
            budget.check(True)
        # link() atomically refuses an existing destination on Windows and POSIX.
        # Keep the partial hard link as recoverable evidence; never delete bytes.
        os.link(temporary,path)
        evidence.update(published=True,archive_sha256=H.sha(path))
        if budget:
            budget.check(True)
        evidence['status']='QUALIFIED'
        record()
        if budget:
            budget.check(True)
        return evidence.copy()
    except Exception as error:
        evidence.update(status='INCOMPLETE',reason=type(error).__name__+': '+str(error))
        record()
        error.publication_evidence=evidence.copy()
        raise
    finally:
        receipt.close()


def load_state(path):
    """Bound ZIP members AND NPY headers before allocating any archive array."""
    path=Path(path)
    require(path.stat().st_size <= 32*1024**2, 'archive32MiB compressed cap')
    with zipfile.ZipFile(path) as zipped:
        members=zipped.infolist();names=[item.filename for item in members]
        require(len(names) == len(set(names)) == 13 and all('/' not in name and '\\' not in name and name.endswith('.npy') for name in names), 'exact flat unique archive members')
        require(sum(item.file_size for item in members) <= 32*1024**2 and all(item.file_size <= 10*1024**2 for item in members), 'archive expanded/member bounds')
        headers={}
        for item in members:
            require(not item.flag_bits&1, 'unencrypted primitive archive')
            with zipped.open(item) as stream:
                version=np.lib.format.read_magic(stream)
                require(version in ((1,0),(2,0)), 'bounded known NPY format')
                reader=np.lib.format.read_array_header_1_0 if version == (1,0) else np.lib.format.read_array_header_2_0
                shape,fortran,dtype=reader(stream,max_header_size=16384)
                require(not fortran and dtype.kind in 'bifuU' and len(shape) <= 3 and not dtype.hasobject, 'bounded primitive C-order NPY')
                size=math.prod(shape)*dtype.itemsize
                require(0 <= size <= 10*1024**2 and stream.tell()+size == item.file_size, 'NPY payload byte identity')
                headers[item.filename[:-4]]=(shape,dtype)
        shape,dtype=headers.get('__meta__',(None,None))
        require(shape == () and dtype.kind == 'U' and dtype.itemsize <= 8*1024**2, 'bounded scalar metadata')
        with zipped.open('__meta__.npy') as stream:
            metadata=np.lib.format.read_array(stream,allow_pickle=False,max_header_size=16384)
        text=str(metadata.item());require(len(text.encode('utf-8')) <= 2*1024**2, 'metadata2MiB')
        meta=json.loads(text)
        require(meta.get('mode') in MODES, 'known mode before array allocation')
        specs=_array_specs(meta['mode'])
        require(set(headers) == set(specs)|{'__meta__'}, 'exact expected array members')
        require(all(headers[k] == (shape,np.dtype(dtype)) for k,(shape,dtype) in specs.items()), 'exact NPY shapes/dtypes before allocation')
        publication=meta.get('publication',{})
        receipt_name=publication.get('receipt_file','')
        require(receipt_name and Path(receipt_name).name == receipt_name, 'local publication receipt required')
        receipt_path=path.parent/receipt_name
        require(receipt_path.stat().st_size <= 16384, 'small publication receipt')
        receipt=json.loads(receipt_path.read_text(encoding='utf-8'))
        require(receipt['status'] == 'QUALIFIED' and receipt['published'] is True and receipt['transaction'] == publication['transaction'] and receipt['archive_sha256'] == H.sha(path), 'qualified matching immutable archive publication')
        arrays={}
        for key in specs:
            with zipped.open(key+'.npy') as stream:
                arrays[key]=np.lib.format.read_array(stream,allow_pickle=False,max_header_size=16384)
    state=dict(meta=meta,arrays=arrays);_validate_state(state)
    return state



