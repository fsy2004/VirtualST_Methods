"""Source-donor calibrated mask-group reduced-rank ridge, final frozen contract.

Source-only until independently admitted. No data/model IO or fitting on import.
Old unexecuted V2.3 remains immutable; its exact primitive kernel is reused.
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
from scipy.linalg import solve_triangular
from threadpoolctl import threadpool_limits
from work.research_hub_20261016 import d407_kernel_response_v045 as K
from work.research_hub_20261016 import d407_rank_kernel_v045 as TK

SCHEMA='d407.rank_response.v045.closedRRR'
CONTRACT_SHA256='bd943b4673f88e93ce0e6d3b610e580d2f10a4c8b540381c0bd4fd14d5fee700'
MODES=('C','G','P','C0')
RANK_LABELS=(0,1,2,4,8,12,16,24,'FULL')
RIDGE_LABELS=(.0001,.0003,.001,.003,.01,.03,.1,.3,1.)
require=K.require
array_sha=K.array_sha
HField=K.HField
make_Hfield=K.make_Hfield
Budget=K.Budget


def prepare_fold(bank, fields, budget):
    """Training-only representation and exact ordered observation-mask groups."""
    require(len(fields) in (1,2) and len({f['case'] for f in fields}) == len(fields),'one/two distinct fitting patients')
    for f in fields:
        y,m=np.asarray(f['y']),np.asarray(f['mask'])
        require(y.shape == m.shape == (36,256) and m.dtype == np.bool_ and m.any(),'fixed native256 panel and ROI36')
        v=y[m]
        require(np.isfinite(v).all() and (v >= 0).all() and (v == np.floor(v)).all(),'native integer counts including zeros')
    y=np.concatenate([np.where(f['mask'],f['y'],0.) for f in fields]).astype(np.float64)
    mask=np.concatenate([f['mask'] for f in fields])
    require(mask.any(0).all(),'UNSUPPORTED_TRAINING_GENE_WHOLE_PANEL')
    arrays,z,diagnostic=TK.preprocess(bank,fields,budget)
    patient=np.concatenate([np.full(36,p,dtype=np.int64) for p in range(len(fields))])
    denominators=[int(np.asarray(f['mask']).sum()) for f in fields]
    weights=np.concatenate([np.full(36,1/(len(fields)*N)) for N in denominators])
    mapping={}
    for g in range(256):
        mapping.setdefault(mask[:,g].tobytes(),[]).append(g)
    groups=[np.asarray(v,dtype=np.int64) for v in mapping.values()]
    return dict(arrays=arrays,z=z,y=y,mask=mask,patient=patient,weights=weights,groups=groups,patients=len(fields),
                source_cases=[f['case'] for f in fields],source_ids=[list(f['ids']) for f in fields],denominators=denominators,
                preprocessing=diagnostic)


def build_group_system(prepared, mode, lambda_value, budget):
    require(mode in ('FE','pooled') and lambda_value > 0,'declared loss/ridge')
    result=[];rho=prepared['z'].shape[1]
    for genes in prepared['groups']:
        budget.check();mask=prepared['mask'][:,genes[0]];ix=np.flatnonzero(mask)
        X=prepared['z'][ix].copy();Y=prepared['y'][ix][:,genes].copy();d=prepared['weights'][ix];pp=prepared['patient'][ix]
        means=[]
        # ONE donor FE and pooled are the identical arithmetic branch, not an
        # independently estimated FE effect. Original d_i stays unnormalized.
        if mode == 'pooled' and prepared['patients'] > 1:
            xm=np.average(X,axis=0,weights=d);ym=np.average(Y,axis=0,weights=d)
            X-=xm;Y-=ym;means.append((xm,ym))
        else:
            for p in range(prepared['patients']):
                take=pp == p
                if take.any():
                    xm=X[take].mean(0);ym=Y[take].mean(0)
                    X[take]-=xm;Y[take]-=ym;means.append((xm,ym))
        A=X.T@(d[:,None]*X)+(lambda_value/256)*np.eye(rho);T=X.T@(d[:,None]*Y)
        result.append(dict(genes=genes,mask=mask,X=X,Y=Y,d=d,A=A,T=T,J0=float(np.sum(d[:,None]*Y*Y)),
                           means=means,penalty=lambda_value/256,lambda_value=lambda_value))
    return result


def _relative(a,b):
    return float(np.linalg.norm(a-b)/max(1.,np.linalg.norm(a),np.linalg.norm(b)))


def decompose_group(system,budget):
    budget.check();start=time.monotonic();A,T=system['A'],system['T'];rho=A.shape[0]
    if rho:
        L=np.linalg.cholesky(A);M=solve_triangular(L,T,lower=True)
        U,s,Vt=np.linalg.svd(M,full_matrices=False)
    else:
        L=np.empty((0,0));M=np.empty_like(T);U=np.empty((0,0));s=np.empty(0);Vt=np.empty((0,T.shape[1]))
    cert=dict(cholesky_relative=_relative(A,L@L.T),triangular_relative=_relative(T,L@M),
              singular_reconstruction_relative=_relative(M,(U*s)@Vt),
              left_orthogonality=float(np.linalg.norm(U.T@U-np.eye(len(s)))/max(1.,math.sqrt(len(s)))),
              right_orthogonality=float(np.linalg.norm(Vt@Vt.T-np.eye(len(s)))/max(1.,math.sqrt(len(s)))),
              seconds=time.monotonic()-start)
    require(all(cert[k] <= 1e-10 for k in cert if k != 'seconds'),'CHOLESKY_TRIANGULAR_SVD_CERTIFICATE')
    require(np.isfinite(s).all() and (s >= 0).all(),'finite singular spectrum')
    budget.check()
    return dict(L=L,M=M,U=U,s=s,Vt=Vt,certificate=cert)


def operator_from_decompositions(systems, decompositions, label, full=False):
    rho=systems[0]['A'].shape[0];B=np.zeros((rho,256));alpha=np.zeros(256);groups=[];saturated=True;full_operator=True;signature=[]
    for system,dc in zip(systems,decompositions):
        genes=system['genes'];s=dc['s'];bound=len(s) if label == 'FULL' else min(int(label),len(s))
        keep=np.flatnonzero(s[:bound] > 0);signature.append(tuple(keep.tolist()));saturated &= bound == len(s)
        full_operator &= bool(np.all(s[bound:] == 0.))
        sr=s[keep];Ur=dc['U'][:,keep];Vr=dc['Vt'][keep].T
        if rho:
            F=solve_triangular(dc['L'].T,Ur*np.sqrt(sr),lower=False)
            block=solve_triangular(dc['L'].T,(Ur*sr)@Vr.T,lower=False)
        else:
            F=np.empty((0,len(sr)));block=np.empty((0,len(genes)))
        Q=Vr*np.sqrt(sr)
        require(_relative(block,F@Q.T) <= 1e-10,'canonical factor reconstruction')
        triangle_error=_relative(dc['L'].T@block,(Ur*sr)@Vr.T)
        factor_solve_error=_relative(dc['L'].T@F,Ur*np.sqrt(sr))
        require(triangle_error <= 1e-10 and factor_solve_error <= 1e-10,'reverse triangular solve certificates')
        B[:,genes]=block
        alpha[genes]=np.mean([ym-xm@block for xm,ym in system['means']],axis=0)
        gap=float(s[bound-1]-s[bound]) if 0 < bound < len(s) else None
        groups.append(dict(genes=genes,mask=system['mask'],F=F,Q=Q,bound=bound,active_rank=len(sr),spectrum=s.copy(),
                           gap=gap,retained_energy=float(sr@sr),total_energy=float(s@s),
                           decomposition=dict(dc['certificate'],reverse_triangular_relative=triangle_error,factor_triangular_relative=factor_solve_error)))
    return dict(B=B,alpha=alpha,groups=groups,label=label,full=bool(full or full_operator),saturated=bool(saturated),
                signature=tuple(signature),lambda_value=systems[0]['lambda_value'])


def closed_rank_path(systems,budget):
    decompositions=[decompose_group(s,budget) for s in systems];path=[];cache={}
    for label in RANK_LABELS:
        budget.check()
        op=operator_from_decompositions(systems,decompositions,label)
        signature=op['signature']
        if signature in cache:
            entry=dict(label=label,operator=cache[signature]['operator'],duplicate_of=cache[signature]['label'])
        else:
            entry=dict(label=label,operator=op,duplicate_of=None);cache[signature]=entry
        path.append(entry)
    return path,decompositions


def closed_ridge_path(prepared,mode,budget):
    path=[]
    for lam in RIDGE_LABELS:
        systems=build_group_system(prepared,mode,lam,budget)
        decompositions=[decompose_group(s,budget) for s in systems]
        op=operator_from_decompositions(systems,decompositions,'FULL',full=True)
        op['label']=lam
        path.append(dict(label=lam,operator=op,duplicate_of=None,systems=systems))
    return path


def _evaluate(systems,B):
    J=0.;D=np.zeros_like(B)
    for system in systems:
        genes=system['genes'];block=B[:,genes];error=system['X']@block-system['Y']
        J+=float(np.sum(system['d'][:,None]*error*error)+system['penalty']*np.sum(block*block))
        D[:,genes]=2*(system['A']@block-system['T'])
    require(np.isfinite(J) and np.isfinite(D).all(),'finite full native ridge objective')
    return J,D


def qualify_operator(operator,systems,budget,qualification=False):
    """Closed global certificate plus JOINT all-group canonical-coordinate probes."""
    budget.check(qualification);B=operator['B'];J,D=_evaluate(systems,B);certificates=[]
    theta2=0.;gradient2=0.;directions=[];normal=[]
    for system,group in zip(systems,operator['groups']):
        genes=group['genes'];block=B[:,genes];F,Q=group['F'],group['Q']
        spectrum=group['spectrum'];kept=spectrum[:group['bound']];kept=kept[kept > 0]
        require(F.shape == (B.shape[0],len(kept)) and Q.shape == (len(genes),len(kept)),'actual canonical active factor shapes')
        require(_relative(block,F@Q.T) <= 1e-10,'qualification factors reconstruct ACTUAL fixed B')
        require(_relative(F.T@system['A']@F,np.diag(kept)) <= 1e-10
                and _relative(Q.T@Q,np.diag(kept)) <= 1e-10,'canonical balanced factor scale; no reciprocal rescaling')
        require(not len(kept) or ((np.linalg.norm(F,axis=0) > 0).all() and (np.linalg.norm(Q,axis=0) > 0).all()),'positive active factors cannot be erased')
        direct,_=_evaluate([dict(system,genes=np.arange(len(genes)))],block)
        energy=group['retained_energy'];certificate=system['J0']-energy
        discrepancy=abs(direct-certificate);relative=discrepancy/max(1.,abs(direct),abs(certificate))
        require(relative <= 1e-10,'GLOBAL_RANK_OPTIMUM_CERTIFICATE')
        residual=float(np.max(np.abs(system['A']@block-system['T']),initial=0.)/max(1.,np.max(np.abs(system['T']),initial=0.)))
        normal.append(residual)
        dF=D[:,genes]@Q;dQ=D[:,genes].T@F
        directions.append((dF,dQ));theta2+=float(np.sum(F*F)+np.sum(Q*Q));gradient2+=float(np.sum(dF*dF)+np.sum(dQ*dQ))
        certificates.append(dict(Jdirect=direct,Jcertificate=certificate,absolute_discrepancy=discrepancy,relative_discrepancy=relative,
                                 J0=system['J0'],M_squared=group['total_energy'],retained_energy=energy,
                                 tail_energy=group['total_energy']-energy,rank_bound=group['bound'],active_rank=group['active_rank'],
                                 singular_boundary_gap=group['gap'],decomposition=group['decomposition']))
    global_certificate=math.fsum(c['Jcertificate'] for c in certificates)
    global_discrepancy=abs(J-global_certificate)
    require(global_discrepancy/max(1.,abs(J),abs(global_certificate)) <= 1e-10,'SUMMED_GLOBAL_CERTIFICATE')
    full=operator['full']
    ratio=float(np.linalg.norm(D)/max(1.,np.linalg.norm(B))) if full else math.sqrt(gradient2)/max(1.,math.sqrt(theta2))
    require(ratio <= 1e-4,'JOINT_FEASIBLE_GRADIENT_RESIDUAL')
    require(not full or max(normal) <= 1e-10,'FULL_SPD_RESIDUAL')
    probes=[]
    for k in range(12):
        budget.check(qualification);step=256*2.**(-k)
        if full:
            trial=B-step*D
        else:
            trial=np.zeros_like(B)
            for group,(dF,dQ) in zip(operator['groups'],directions):
                trial[:,group['genes']]=(group['F']-step*dF)@(group['Q']-step*dQ).T
        probeJ,_=_evaluate(systems,trial)
        probes.append(dict(k=k,step=step,J=probeJ,relative_drop=(J-probeJ)/max(1.,abs(J))))
    drop=max(0.,max(p['relative_drop'] for p in probes));require(drop <= 1e-4,'ALL12_JOINT_UNNORMALIZED_PROBES')
    return dict(status='QUALIFIED',J=J,global_certificate=global_certificate,global_absolute_discrepancy=global_discrepancy,
                group_certificates=certificates,gradient_coordinate='B' if full else 'JOINT_CANONICAL_ALL_GROUP_F_Q',
                relative_gradient_norm=ratio,normal_residuals=normal,probes=probes,maximum_positive_relative_J_drop=drop,
                B_sha256=array_sha(B),alpha_sha256=array_sha(operator['alpha']))


def _field(bank,f,budget=None,qualification=False):
    if budget is not None:
        budget.check(qualification,allocate=2*36*2*197*768*8)
    return make_Hfield(roi_id=f['case'],ids=f['ids'],complete_ids=f['ids'],
        tokens=np.asarray(bank.data['tokens'][f['rows']]),weights=np.asarray(bank.data['weights'][f['rows']]),encoding=K.E.encoding_contract(bank))


def validate_path(prepared,path,held_Hfield,held_counts,held_masks,budget):
    require(held_Hfield.roi_id not in prepared['source_cases'],'source-donor heldout boundary')
    z,diag=TK.cross_features(prepared['arrays'],held_Hfield,budget)
    y,m=np.asarray(held_counts),np.asarray(held_masks)
    require(y.shape == m.shape == (36,256) and m.dtype == np.bool_ and m.any(),'held native mask')
    receipts=[];predictions=[]
    for entry in path:
        budget.check();op=entry['operator'];prediction=np.maximum(0.,z@op['B']+op['alpha'])
        require(np.isfinite(prediction).all(),'finite source validation predictions')
        duplicate=None
        for old,p in zip(receipts,predictions):
            if np.array_equal(prediction,p):
                duplicate=old;break
        risk=float(np.sum((prediction[m]-y[m])**2)/m.sum()) if duplicate is None else duplicate['risk']
        receipts.append(dict(label=entry['label'],risk=risk,denominator=int(m.sum()),prediction_sha256=array_sha(prediction),
            duplicate_operator_label=entry['duplicate_of'],duplicate_prediction_label=duplicate['label'] if duplicate else None,
            qualification=entry['qualification'],held_case=held_Hfield.roi_id,cross_kernel=diag))
        predictions.append(prediction)
    return receipts


def select_label(two_fold_receipts,family):
    labels=RANK_LABELS if family == 'rank' else RIDGE_LABELS
    require(len(two_fold_receipts) == 2 and all(tuple(r['label'] for r in fold) == labels for fold in two_fold_receipts),'complete18 nominal risks')
    means=[.5*(two_fold_receipts[0][i]['risk']+two_fold_receipts[1][i]['risk']) for i in range(9)]
    require(np.isfinite(means).all(),'finite two-donor risks')
    best=min(means);eligible=[i for i,r in enumerate(means) if r-best <= 1e-12*max(1.,abs(best))]
    index=min(eligible) if family == 'rank' else max(eligible)
    return labels[index],dict(labels=list(labels),mean_donor_risks=means,selected_label=labels[index],tie_eligible_indices=eligible,
                              rule='smallest nominal rank' if family == 'rank' else 'largest ridge lambda')


def _publish_ledger(report,entry,phase):
    report['accepted_publications']+=1
    require(report['accepted_publications'] <= 100,'GLOBAL100MAX_PUBLICATIONS')
    report['operator_ledger'].append(dict(publication=report['accepted_publications'],phase=phase,label=entry['label'],
        B_sha256=entry['qualification']['B_sha256'],J=entry['qualification']['J']))


def _qualify_path(path,systems,budget,report,phase):
    cache={}
    for entry in path:
        op=entry['operator'];key=id(op)
        if key in cache:
            entry['qualification']=cache[key]
        else:
            entry['qualification']=qualify_operator(op,entry.get('systems',systems),budget)
            cache[key]=entry['qualification'];_publish_ledger(report,entry,phase)


def final_fit(bank,fields,label,mode,budget,report):
    prepared=prepare_fold(bank,fields,budget);family='rank' if mode in ('C','P') else 'ridge'
    loss='FE' if mode in ('C','G') else 'pooled';lam=.01 if family == 'rank' else float(label)
    systems=build_group_system(prepared,loss,lam,budget)
    decomps=[decompose_group(s,budget) for s in systems]
    operator=operator_from_decompositions(systems,decomps,label if family == 'rank' else 'FULL',full=family == 'ridge')
    operator['label']=label
    operators={mode:operator}
    if mode == 'C':
        g0=operator_from_decompositions(systems,decomps,'FULL',full=True)
        if operator['signature'] == g0['signature']:
            # Exact same dense state and query result, not an allclose substitute.
            operator['B']=g0['B'];operator['alpha']=g0['alpha']
        operators['G0']=g0
    budget.check()
    report['work_ledger'].append(dict(phase='final',source_spots=72,source_kernel_builds=1,validation_cross_kernels=0,
        group_cholesky=len(systems),group_thin_svd=len(systems),source_pairs=72*73//2))
    certificates={}
    for model,op in operators.items():
        certificates[model]=qualify_operator(op,systems,budget,qualification=True)
        _publish_ledger(report,dict(label=op['label'],qualification=certificates[model]),'final_'+model)
    require(report['accepted_publications'] <= (20 if mode == 'C' else 19),'CLOSED_OPERATOR_PUBLICATION_LIMIT')
    return prepared,operators,certificates


def fit(fields,config):
    """Full two-source LODO selector -> fresh final fit -> exclusive bundle save.

    Exactly18 nominal risks, <=19 distinct closed publications (C inclG0<=20).
    All kernels, inner checks/query, selection and final publication share240s.
    """
    budget=Budget();report=dict(status='RUNNING',accepted_publications=0,operator_ledger=[],work_ledger=[],folds=[],scientific_evidence=False,
        maximum_trials_between_commits=0,numerical_trials=0,optimizer='CLOSED_NO_ITERATIVE_TRIALS')
    evidence=None
    try:
        require(config.get('solver_seconds',240.) == 240. and config.get('probe_reserve_seconds',30.) == 30.
                and config.get('max_steps',100) == 100 and config.get('seed',405) == 405,'fixed resource contract')
        mode=config['mode'];panel=list(config['panel'])
        require(mode in MODES and len(panel) == len(set(panel)) == 256 and all(isinstance(g,str) for g in panel),'mode and fixed panel')
        require(config.get('state_path') is not None,'private complete state publication required')
        bank,_=K.H.rows(fields);universe=K.source_contract(bank,fields,panel)
        require(all(np.asarray(f['mask']).any(0).all() for f in fields),'UNSUPPORTED_INNER_GENE_WHOLE_PANEL')
        loss='FE' if mode in ('C','G') else 'pooled';family='rank' if mode in ('C','P') else 'ridge'
        fold_receipts=[]
        with threadpool_limits(limits=1):
            for fold in range(2):
                budget.check();start=time.monotonic();train=[fields[fold]];held=fields[1-fold]
                prepared=prepare_fold(bank,train,budget)
                if family == 'rank':
                    systems=build_group_system(prepared,loss,.01,budget)
                    path,_=closed_rank_path(systems,budget)
                else:
                    systems=None;path=closed_ridge_path(prepared,loss,budget)
                report['work_ledger'].append(dict(phase='inner_'+str(fold),source_spots=36,source_kernel_builds=1,
                    validation_cross_kernels=1,source_pairs=36*37//2,validation_pairs=36*36,
                    group_cholesky=len(prepared['groups'])*(1 if family == 'rank' else 9),
                    group_thin_svd=len(prepared['groups'])*(1 if family == 'rank' else 9)))
                _qualify_path(path,systems,budget,report,'inner_'+str(fold))
                risks=validate_path(prepared,path,_field(bank,held,budget),held['y'],held['mask'],budget)
                budget.check(allocate=max(a.nbytes for a in prepared['arrays'].values()))
                provenance={k:array_sha(v) for k,v in prepared['arrays'].items()}
                record=dict(train_cases=prepared['source_cases'],train_ids=prepared['source_ids'],held_case=held['case'],
                    denominators=prepared['denominators'],preprocessing_sha256=provenance,preprocessing=prepared['preprocessing'],
                    mask_groups=[g.tolist() for g in prepared['groups']],risks=risks,seconds=time.monotonic()-start,
                    one_patient_FE_pooled_equivalence='IDENTICAL_ARITHMETIC_BRANCH; cannot identify FE superiority')
                report['folds'].append(record);fold_receipts.append(risks)
                del prepared,path,systems
            label,selection=select_label(fold_receipts,family);report['selection']=selection
            budget.check()
            prepared,operators,certificates=final_fit(bank,fields,label,mode,budget,report)
            report.update(status='NUMERICALLY_QUALIFIED_PENDING_PUBLICATION',final_preprocessing=prepared['preprocessing'],
                          final_mask_groups=[g.tolist() for g in prepared['groups']],final_certificates=certificates)
            state=pack_state(prepared,operators,certificates,dict(schema=SCHEMA,contract_sha256=CONTRACT_SHA256,mode=mode,panel=panel,
                selected_label=label,source_cases=[f['case'] for f in fields],source_ids=[list(f['ids']) for f in fields],
                whole_H_universe=universe,encoding_contract=K.E.encoding_contract(bank),bank=str(bank.path),bank_sha256=K.H.sha(bank.path),
                source_mask_sha256=[array_sha(np.asarray(f['mask'])) for f in fields],source_target_sha256=[array_sha(np.asarray(f['y'])) for f in fields],
                implementation_sha256=K.H.sha(__file__),kernel_implementation_sha256=K.H.sha(TK.__file__),legacy_geometry_sha256=K.H.sha(K.__file__),
                fitting=report.copy(),scientific_evidence=False),budget)
            evidence=save_state(state,config['state_path'],budget)
        budget.check(True);report.update(status='QUALIFIED',publication=evidence,**budget.summary())
        return state,report
    except Exception as error:
        if evidence is not None:
            revoke_bundle(evidence,error)
        report.update(status='INCOMPLETE',reason=type(error).__name__+': '+str(error),**budget.summary())
        report['publication']=getattr(error,'publication_evidence',evidence)
        return None,report


def _json_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def pack_state(prepared,operators,certificates,meta,budget):
    arrays=dict(prepared['arrays']);models={}
    for model,op in operators.items():
        arrays[model+'_B']=op['B'];arrays[model+'_alpha']=op['alpha'];groups=[]
        for index,g in enumerate(op['groups']):
            prefix=model+'_group'+str(index)+'_'
            for key in ('F','Q','spectrum','mask'):
                arrays[prefix+key]=np.ascontiguousarray(g[key])
            groups.append(dict(genes=g['genes'].tolist(),active_rank=g['active_rank'],bound=g['bound'],gap=g['gap'],
                retained_energy=g['retained_energy'],total_energy=g['total_energy'],decomposition=g['decomposition']))
        models[model]=dict(label=op['label'],full=op['full'],saturated=op['saturated'],lambda_value=op['lambda_value'],
            groups=groups,qualification=certificates[model],qualification_sha256=_json_sha(certificates[model]),
            B_sha256=array_sha(op['B']),alpha_sha256=array_sha(op['alpha']))
    meta=dict(meta,models=models,rho=prepared['z'].shape[1],source_count=len(prepared['z']))
    budget.check(True,allocate=max(a.nbytes for a in arrays.values()))
    meta['arrays_sha256']={k:array_sha(v) for k,v in arrays.items()}
    return dict(meta=meta,arrays=arrays)


def _specs(meta):
    require(meta['schema'] == SCHEMA and meta['contract_sha256'] == CONTRACT_SHA256 and meta['mode'] in MODES,'saved schema/math')
    n=meta['source_count'];rho=meta['rho'];require(n == 72 and isinstance(rho,int) and 0 <= rho <= 72,'final full-source span')
    require(set(meta['models']) == ({'C','G0'} if meta['mode'] == 'C' else {meta['mode']}),'exact final model inventory')
    specs=dict(role_mean=((2,768),'float64'),role_scale=((2,),'float64'),bandwidth_squared=((2,),'float64'),
        source_local=((72,196,768),'float64'),source_context=((72,768),'float64'),source_weights=((72,196),'float64'),
        source_norms=((72,196),'float64'),kernel_eigenvalues=((72,),'float64'),kernel_Q=((72,rho),'float64'),kernel_lambda=((rho,),'float64'))
    for model,record in meta['models'].items():
        require(1 <= len(record['groups']) <= 256,'bounded saved groups');seen=[]
        specs[model+'_B']=((rho,256),'float64');specs[model+'_alpha']=((256,),'float64')
        for index,g in enumerate(record['groups']):
            genes=g['genes'];r=g['active_rank'];d=min(rho,len(genes))
            require(genes and all(isinstance(x,int) and 0 <= x < 256 for x in genes) and len(set(genes)) == len(genes),'saved gene group')
            require(isinstance(r,int) and isinstance(g['bound'],int) and 0 <= r <= g['bound'] <= d,'saved rank bounds')
            seen.extend(genes);prefix=model+'_group'+str(index)+'_'
            specs.update({prefix+'F':((rho,r),'float64'),prefix+'Q':((len(genes),r),'float64'),
                prefix+'spectrum':((d,),'float64'),prefix+'mask':((72,),'bool')})
        require(sorted(seen) == list(range(256)),'all panel genes exactly once')
    return specs


def validate_state(state,budget=None):
    meta,a=state['meta'],state['arrays'];specs=_specs(meta)
    require(set(a) == set(specs) == set(meta['arrays_sha256']),'exact saved primitive inventory')
    require(len(meta['panel']) == len(set(meta['panel'])) == 256 and all(isinstance(g,str) for g in meta['panel']),'saved gene panel')
    for k,(shape,dtype) in specs.items():
        if budget is not None:
            budget.check(True,allocate=a[k].nbytes)
        require(a[k].shape == shape and a[k].dtype == np.dtype(dtype) and np.isfinite(a[k]).all()
            and array_sha(a[k]) == meta['arrays_sha256'][k],'saved shape/dtype/identity '+k)
    require((a['role_scale'] > 0).all() and (a['bandwidth_squared'] >= 1e-8).all() and (a['kernel_lambda'] > 0).all(),'saved scalar scales/span')
    require((a['source_weights'] >= 0).all() and np.allclose(a['source_weights'].sum(1),1,rtol=0,atol=1e-12),'source weight mass')
    for model,record in meta['models'].items():
        B,alpha=a[model+'_B'],a[model+'_alpha'];q=record['qualification']
        require(array_sha(B) == record['B_sha256'] == q['B_sha256'] and array_sha(alpha) == record['alpha_sha256'] == q['alpha_sha256'],'own saved operator identity')
        require(q['status'] == 'QUALIFIED' and len(q['probes']) == 12 and q['relative_gradient_norm'] <= 1e-4
            and q['maximum_positive_relative_J_drop'] <= 1e-4 and _json_sha(q) == record['qualification_sha256'],'own complete qualification')
        if model in ('G','G0','C0'):
            require(q['gradient_coordinate'] == 'B' and max(q['normal_residuals']) <= 1e-10,'own full-rank SPD certificate')
        for index,g in enumerate(record['groups']):
            prefix=model+'_group'+str(index)+'_';F,Q=a[prefix+'F'],a[prefix+'Q'];s=a[prefix+'spectrum']
            require((s >= 0).all() and np.all(s[:-1] >= s[1:]) and a[prefix+'mask'].any(),'saved spectrum/support')
            require(_relative(B[:,g['genes']],F@Q.T) <= 1e-10,'saved canonical factors reconstruct fixed B')
    return meta,a


def revoke_bundle(evidence,error):
    """Revoke ALL this transaction's model identities, retaining every byte."""
    for model,pointer in evidence['models'].items():
        path=Path(pointer)
        with path.open('r+',encoding='utf-8') as stream:
            record=json.load(stream);require(record['transaction'] == evidence['transaction'] and record['model_id'] == model,'own pointer on rollback')
            record.update(status='INCOMPLETE',reason=type(error).__name__+': '+str(error))
            stream.seek(0);stream.truncate();json.dump(record,stream,sort_keys=True,allow_nan=False);stream.flush();os.fsync(stream.fileno())
    evidence.update(status='INCOMPLETE',reason=type(error).__name__+': '+str(error))


def save_state(state,path,budget=None):
    """One private H cache; independent qualified C/G0 pointers and model hashes."""
    budget=budget or Budget(30.,0.);validate_state(state,budget)
    path=Path(path);require(not path.exists(),'new exclusive bundle path');path.parent.mkdir(parents=True,exist_ok=True)
    tx=uuid.uuid4().hex;partial=path.with_name(path.name+'.'+tx+'.partial')
    pointers={m:path.with_name(path.name+'.'+tx+'.'+m+'.model.json') for m in state['meta']['models']}
    meta=dict(state['meta'],publication=dict(transaction=tx,pointers={m:p.name for m,p in pointers.items()}))
    encoded=json.dumps(meta,sort_keys=True,allow_nan=False);require(len(encoded.encode()) <= 8*1024**2,'bounded metadata8MiB')
    evidence=dict(status='INCOMPLETE',transaction=tx,archive=str(path),partial=str(partial),models={m:str(p) for m,p in pointers.items()})
    handles={};records={}
    def write(model):
        stream=handles[model];stream.seek(0);stream.truncate();json.dump(records[model],stream,sort_keys=True,allow_nan=False)
        stream.flush();os.fsync(stream.fileno())
    try:
        for model,pointer in pointers.items():
            handles[model]=pointer.open('x',encoding='utf-8');own=meta['models'][model]
            records[model]=dict(schema=SCHEMA,transaction=tx,model_id=model,status='INCOMPLETE',published=False,archive_file=path.name,
                operator_sha256=own['B_sha256'],anchor_sha256=own['alpha_sha256'],qualification_sha256=own['qualification_sha256'])
            write(model)
        with partial.open('xb') as stream:
            np.savez_compressed(stream,__meta__=np.asarray(encoded),**state['arrays']);stream.flush();os.fsync(stream.fileno())
        budget.check(True);os.link(partial,path);archive_sha=K.H.sha(path);budget.check(True)
        for model in pointers:
            records[model].update(status='QUALIFIED',published=True,archive_sha256=archive_sha);write(model)
        budget.check(True);evidence.update(status='QUALIFIED',archive_sha256=archive_sha)
        return evidence
    except Exception as error:
        for model in handles:
            records[model].update(status='INCOMPLETE',reason=type(error).__name__+': '+str(error));write(model)
        evidence.update(status='INCOMPLETE',reason=type(error).__name__+': '+str(error));error.publication_evidence=evidence
        raise
    finally:
        for stream in handles.values():
            stream.close()


def _read_json(path,limit):
    require(path.stat().st_size <= limit,'bounded JSON bytes')
    return json.loads(path.read_text(encoding='utf-8'))


def load_state(path,model_id=None,_budget=None):
    """Archive or own small pointer; verify own receipt+archiveSHA+operator hash."""
    budget=_budget or Budget(30.,0.);budget.check(True);path=Path(path);provided_pointer=None
    if path.suffix == '.json':
        provided_pointer=_read_json(path,16384);model_id=provided_pointer['model_id']
        name=provided_pointer['archive_file'];require(name and Path(name).name == name and '/' not in name and '\\' not in name,'local shared archive')
        path=path.parent/name
    require(path.stat().st_size <= 192*1024**2,'compressed192MiB bound')
    with zipfile.ZipFile(path) as zipped:
        members=zipped.infolist();names=[m.filename for m in members]
        require(1 <= len(names) <= 4096 and len(set(names)) == len(names) and all('/' not in n and '\\' not in n and n.endswith('.npy') for n in names),'flat unique bounded members')
        require(sum(m.file_size for m in members) <= 192*1024**2 and all(m.file_size <= 96*1024**2 and not m.flag_bits&1 for m in members),'expanded/member bounds')
        headers={}
        for member in members:
            budget.check(True)
            with zipped.open(member) as stream:
                version=np.lib.format.read_magic(stream);require(version in ((1,0),(2,0)),'known NPY format')
                reader=np.lib.format.read_array_header_1_0 if version == (1,0) else np.lib.format.read_array_header_2_0
                shape,fortran,dtype=reader(stream,max_header_size=16384)
                size=math.prod(shape)*dtype.itemsize
                require(not fortran and not dtype.hasobject and dtype.kind in 'bfiU' and len(shape) <= 3
                    and 0 <= size <= 96*1024**2 and stream.tell()+size == member.file_size,'bounded primitive exact NPY bytes')
                headers[member.filename[:-4]]=(shape,dtype)
        shape,dtype=headers.get('__meta__',(None,None));require(shape == () and dtype.kind == 'U' and dtype.itemsize <= 32*1024**2,'scalar metadata8MiB')
        with zipped.open('__meta__.npy') as stream:
            text=str(np.lib.format.read_array(stream,allow_pickle=False,max_header_size=16384).item())
        require(len(text.encode()) <= 8*1024**2,'metadata8MiB');meta=json.loads(text);specs=_specs(meta)
        require(set(headers) == set(specs)|{'__meta__'} and all(headers[k] == (shape,np.dtype(dtype)) for k,(shape,dtype) in specs.items()),'exact typed inventory before allocation')
        requested=model_id or meta['mode'];require(requested in meta['models'],'requested saved model')
        archive_sha=K.H.sha(path);pub=meta['publication']
        require(set(pub['pointers']) == set(meta['models']),'every model has own publication pointer')
        for model,name in pub['pointers'].items():
            require(name and Path(name).name == name and '/' not in name and '\\' not in name,'local independent pointer')
            receipt=_read_json(path.parent/name,16384);record=meta['models'][model]
            require(receipt['status'] == 'QUALIFIED' and receipt['published'] is True and receipt['transaction'] == pub['transaction']
                and receipt['model_id'] == model and receipt['archive_sha256'] == archive_sha and receipt['operator_sha256'] == record['B_sha256']
                and receipt['anchor_sha256'] == record['alpha_sha256'] and receipt['qualification_sha256'] == record['qualification_sha256'],'independent qualified model identity')
            if provided_pointer is not None and model == requested:
                require(receipt == provided_pointer,'own pointer equals archived transaction pointer')
        budget.check(True,allocate=sum(math.prod(s)*np.dtype(d).itemsize for s,d in specs.values()));arrays={}
        for key in specs:
            budget.check(True)
            with zipped.open(key+'.npy') as stream:
                arrays[key]=np.lib.format.read_array(stream,allow_pickle=False,max_header_size=16384)
    state=dict(meta=meta,arrays=arrays,model_id=requested);validate_state(state,budget);budget.check(True)
    return state


def query_bundle(state,field,output_paths=None,requested_ids=None,_budget=None):
    """One30s reload+H+K+all products/hashes/independent model publications.

    A C archive always evaluates C and G0 together. Exact duplicate operators use
    the same prediction array, with two independently named sealed identities.
    """
    budget=_budget or Budget(30.,0.);evidence={}
    try:
        if isinstance(state,(str,Path)):
            state=load_state(state,_budget=budget)
        meta,a=validate_state(state,budget)
        require(field.encoding == meta['encoding_contract'] and field.roi_id not in meta['source_cases'],'independent compatible H only')
        require(field.tokens.dtype.str == field.encoding['token_dtype'] and field.weights.dtype.str == field.encoding['weight_dtype'],'query encoded dtype identity')
        if output_paths is not None:
            require(set(output_paths) == set(meta['models']),'one independent output path per bundled model')
        with threadpool_limits(limits=1):
            z,diagnostic=TK.cross_features(a,field,budget,qualification=True)
            predictions={};hashes={}
            for model in meta['models']:
                budget.check(True);B,alpha=a[model+'_B'],a[model+'_alpha'];duplicate=None
                for old in predictions:
                    if np.array_equal(B,a[old+'_B']) and np.array_equal(alpha,a[old+'_alpha']):
                        duplicate=old;break
                if duplicate is not None:
                    prediction=predictions[duplicate]
                else:
                    prediction=np.maximum(0.,z@B+alpha)
                    require(np.isfinite(prediction).all(),'finite native saved prediction')
                    if requested_ids is not None:
                        require(len(set(requested_ids)) == len(requested_ids) and set(requested_ids) <= set(field.ids),'unique requested subset')
                        index={s:i for i,s in enumerate(field.ids)};prediction=prediction[[index[s] for s in requested_ids]]
                predictions[model]=prediction;hashes[model]=array_sha(prediction)
            budget.check(True,allocate=field.tokens.nbytes+field.weights.nbytes)
            require(array_sha(field.tokens) == field.tokens_sha256 and array_sha(field.weights) == field.weights_sha256,'query H unchanged')
            for model,prediction in predictions.items():
                if output_paths is not None:
                    evidence[model]=K.publish_prediction(prediction,output_paths[model],budget)
        budget.check(True)
        return dict(predictions=predictions,hashes=hashes,publication=evidence,cross_kernel=diagnostic,**budget.summary())
    except Exception as error:
        for receipt in evidence.values():
            K.invalidate_publication(receipt,error)
        raise


def saved_query(sealed_state,target_H,output_paths=None,requested_ids=None):
    return query_bundle(sealed_state,target_H,output_paths,requested_ids)


def predict_Hfield(state,field,requested_ids=None,output_paths=None,_budget=None):
    return query_bundle(state,field,output_paths,requested_ids,_budget)


def predict(state,h,config):
    """Admitted bank wrapper: loading source state and target H counts in30s."""
    budget=Budget(30.,0.)
    if isinstance(state,(str,Path)):
        state=load_state(state,_budget=budget)
    meta,_=validate_state(state,budget)
    require(not ({'y','mask'}&set(h)) and h['case'] not in meta['source_cases'],'independent H-only query')
    require(h['bank'] == meta['bank'] and K.H.sha(h['bank']) == meta['bank_sha256'],'immutable admitted bank')
    require(list(h['ids']) == meta['whole_H_universe'].get(h['case']) and len(h['rows']) == 36,'complete held ROI36')
    bank,_=K.H.rows([h])
    for row,sid in zip(h['rows'],h['ids']):
        require(bank.meta['cases'][row] == h['case'] and bank.meta['ids'][row] == sid,'query row inventory')
    field=_field(bank,h,budget,True)
    return query_bundle(state,field,config.get('output_paths'),h.get('requested_ids',config.get('requested_ids')),budget)
