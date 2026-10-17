"""Independent saved-only fusion-native consistency checker; never loads a model.

Original input/source/weight paths are metadata, never opened. Relocation maps
absolute prediction-seal paths into the supplied saved output without touching
the original directory. PASS certifies saved consistency, not unrecorded conduct.
"""
from pathlib import Path, PurePosixPath, PureWindowsPath
from hashlib import sha256
import argparse
import json
import math
import statistics
import zipfile

import numpy as np

ARMS = ('direct_mean', 'reference_mean', 'fused_joint')
FIT = ('A1', 'B1', 'C1', 'D1')
HELD = ('E1', 'F1', 'G2', 'H1')


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return sha256(canonical(value)).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _pairs(items):
    result = {}
    for key, value in items:
        require(key not in result, 'Duplicate JSON key: '+key)
        result[key] = value
    return result


def _json(path):
    require(path.is_file() and path.stat().st_size <= 32*1024**2, 'Missing/oversized JSON: '+str(path))
    with path.open(encoding='utf-8-sig') as stream:
        return json.load(stream, object_pairs_hook=_pairs,
                         parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Nonfinite JSON '+x)))


def _path(root, relative, original=None):
    require(isinstance(relative, str) and bool(relative), 'Artifact path must be text')
    windows = PureWindowsPath(relative)
    if Path(relative).is_absolute() or windows.is_absolute():
        base = str(original or root)
        # PureWindowsPath permits a Windows original-root mapping on a POSIX mirror.
        kind = PureWindowsPath if windows.is_absolute() else Path
        try:
            relative = kind(relative).relative_to(kind(base)).as_posix()
        except ValueError as exc:
            raise ValueError('Absolute artifact escapes original output') from exc
    require('\\' not in relative, 'Portable output-relative path required')
    parts = PurePosixPath(relative)
    require(not parts.is_absolute() and parts.parts and all(p not in ('.', '..') for p in parts.parts), 'Artifact traversal')
    candidate = root.joinpath(*parts.parts)
    require(candidate.resolve().is_relative_to(root) and not any(p.is_symlink() for p in [candidate, *candidate.parents] if p != root.parent), 'Artifact link/escape')
    return candidate


def file_pin(path, root):
    value = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            value.update(block)
    return dict(path=Path(path).relative_to(root).as_posix(), bytes=Path(path).stat().st_size, sha256=value.hexdigest())


def _pin(root, pin, original=None):
    require(isinstance(pin, dict) and set(pin) == {'path','bytes','sha256'}, 'Exact file pin required')
    require(type(pin['bytes']) is int and pin['bytes'] >= 0 and isinstance(pin['sha256'],str)
            and len(pin['sha256']) == 64 and all(c in '0123456789abcdef' for c in pin['sha256']), 'Malformed file pin')
    path = _path(root,pin['path'],original)
    require(path.is_file() and path.stat().st_size == pin['bytes'], 'Artifact size differs: '+pin['path'])
    actual = file_pin(path,root)
    require(actual['sha256'] == pin['sha256'], 'Artifact SHA differs: '+pin['path'])
    return path


def _identity(obj, field='identity'):
    require(isinstance(obj,dict) and obj.get(field) == digest({k:v for k,v in obj.items() if k != field}), 'Object identity differs: '+field)


def _equal_numbers(actual, expected, name):
    if expected is None:
        require(actual is None,name+' must be null')
    else:
        require(type(actual) in (int,float) and math.isfinite(actual)
                and math.isclose(actual,expected,rel_tol=1e-10,abs_tol=1e-12),name+' differs')


def contrast(per_case, candidate, reference, *, primary=False):
    reductions = {}
    for row in per_case:
        a,b = row['mse'][candidate],row['mse'][reference]
        reductions[row['case_id']] = 100*(b-a)/b if b > 0 else None
    values = list(reductions.values())
    known = [value for value in values if value is not None]
    finite = all(x is not None for x in values)
    result = dict(reference_arm=reference,candidate_arm=candidate,
                  case_relative_reduction_percent=reductions,
                  mean_case_relative_reduction_percent=statistics.mean(values) if finite else None,
                  median_case_relative_reduction_percent=statistics.median(known) if known else None,
                  wins=sum(row['mse'][candidate]<row['mse'][reference] for row in per_case))
    if primary:
        mean=result['mean_case_relative_reduction_percent']
        result.update(minimum_percent=20.,target_percent=30.,
                      status='UNKNOWN' if mean is None else 'TARGET_MET' if mean >= 30 else 'ABOVE_MINIMUM' if mean > 20 else 'BELOW_MINIMUM')
    return result


def _check_contrast(actual,expected):
    require(isinstance(actual,dict),'Missing contrast')
    for key,value in expected.items():
        if key == 'case_relative_reduction_percent':
            require(set(actual.get(key,{}))==set(value),'Contrast case set')
            for c,num in value.items():_equal_numbers(actual[key][c],num,'Case reduction')
        elif isinstance(value,(int,float)) and not isinstance(value,bool) or value is None:
            _equal_numbers(actual.get(key),value,'Contrast '+key)
        else:require(actual.get(key)==value,'Contrast '+key+' differs')


def _npz(path,fields):
    try:
        # Only small32-support prediction/truth arrays are decoded here. The
        # potentially large feature caches are hashed without loading tensors.
        with zipfile.ZipFile(path) as archive:
            members=archive.infolist()
            require(len(members)==len(fields) and {m.filename for m in members}=={name+'.npy' for name in fields}
                    and sum(m.file_size for m in members)<=16*1024**2,'Saved prediction/truth member cap')
        with np.load(path,allow_pickle=False) as saved:
            require(set(saved.files)==set(fields),'Unexpected NPZ members: '+str(path))
            arrays={k:saved[k] for k in saved.files}
    except (OSError,KeyError,TypeError,zipfile.BadZipFile) as exc:
        raise ValueError('Unreadable saved array') from exc
    meta=arrays.pop('metadata_json')
    require(meta.shape==() and meta.dtype.kind=='U','Scalar unicode metadata required')
    obj=json.loads(str(meta.item()),object_pairs_hook=_pairs)
    require(isinstance(obj,dict),'Metadata object required')
    arrays['metadata']=obj
    for key in ('support_ids','gene_ids'):
        a=arrays[key]
        require(a.ndim==1 and a.dtype.kind=='U' and len(a)>0 and len(set(a.tolist()))==len(a)
                and all(x and not any(c in x for c in '\t\r\n') for x in a.tolist()),'Ordered distinct unicode '+key)
    return arrays


def verify(output, *, mode='actual', original_output_root=None):
    require(mode in ('actual','constructed'),'Unknown verification mode')
    root=Path(output).resolve(strict=True)
    require(root.is_dir(),'Saved output directory required')
    read=lambda name:_json(_path(root,name))
    card=read('card.json');_identity(card,'card_id');cid=card['card_id']
    require(card.get('schema')=='virtualst.fusion.native_card.v001','Card schema')
    require(card.get('arm_ids')==list(ARMS) and card.get('fit_case_ids')==list(FIT) and card.get('held_case_ids')==list(HELD),'Exact arm/case partition')
    require(card.get('support_policy')=={'fit':16,'held':32},'Prospective support counts')
    require(type(card.get('seed')) is int and card['seed']==20261017,'Prospective seed')
    sources=card.get('source_pins')
    require(isinstance(sources,list) and sources and all(isinstance(p,dict) for p in sources),'Source pins missing')
    require(len({p.get('path') for p in sources})==len(sources),'Repeated source pins')
    require(card.get('source_digest')==digest(sorted(sources,key=lambda p:p['path'])),'Source digest differs')
    for p in sources:
        require(set(p)=={'path','bytes','sha256'} and type(p['bytes']) is int and p['bytes']>0
                and isinstance(p['sha256'],str) and len(p['sha256'])==64
                and all(c in '0123456789abcdef' for c in p['sha256']),'Invalid historical source pin')
    cases=card.get('cases',[])
    require([c.get('case_id') for c in cases]==list(FIT+HELD),'Ordered eight cases required')
    bycase={c['case_id']:c for c in cases}
    require(len({c.get('patient_id') for c in cases})==8 and all(c.get('patient_id') and c.get('source_key') for c in cases),'Independent declared patient/source boundaries')
    for c in cases:
        require(c.get('role')==('fit' if c['case_id'] in FIT else 'held'),'Case role differs')
    release,lease=read('owner_release.json'),read('lease.json')
    require(release.get('card_id')==cid and release.get('source_digest')==card['source_digest'],'Release ancestry')
    require(release.get('authority')=='D234' and type(release.get('invocations')) is int
            and release['invocations']==1,'One D234 finite invocation required')
    require(release.get('schema')=='virtualst.fusion.owner_release.v001'
            and release.get('allowed_stage')=='one_finite_actual_micro','NEW release stage/schema')
    require(lease.get('card_id')==cid and type(lease.get('pid')) is int and lease['pid']>0
            and lease.get('started_utc') and lease.get('reservation'),'Exclusive lease missing')
    final=read('finalresult.json')
    require(final.get('schema')=='virtualst.fusion.native_result.v001' and final.get('status')=='COMPLETE'
            and final.get('mode')==mode and final.get('card_id')==cid
            and final.get('source_digest')==card['source_digest'],'Result mode/card/completion mismatch')
    plans=read('support_plan.json');plans=plans.get('cases') if isinstance(plans,dict) else plans
    require(isinstance(plans,list) and [p.get('case_id') for p in plans]==list(FIT+HELD),'Support plan cases')
    plans={p['case_id']:p for p in plans}
    for c,p in plans.items():
        n=16 if c in FIT else 32;ids=p.get('support_ids');indices=p.get('indices')
        require(isinstance(ids,list) and len(ids)==n and len(set(ids))==n and all(isinstance(x,str) and x for x in ids),'Support IDs')
        require(isinstance(indices,list) and len(indices)==n and indices==sorted(set(indices)) and all(type(i) is int and 0<=i<p.get('original_rows',0) for i in indices),'Source-order support indices')
        xy=np.asarray(p.get('centers_xy'))
        require(xy.shape==(n,2) and np.isfinite(xy).all() and np.all(xy>=0)
                and np.all(xy[:,0]<bycase[c]['width']) and np.all(xy[:,1]<bycase[c]['height']),'Support center bounds')
        require(p.get('selection_pin')==bycase[c].get('selection'),'Selection pin differs')
    panel=read('panel.json')
    def check_panel(p,train):
        _identity(p)
        require(p.get('schema')=='virtualst.fusion.fit_panel.v001' and p.get('training_case_ids')==list(train)
                and p.get('patient_ids')==[bycase[c]['patient_id'] for c in train],'Fit-only panel patient boundary')
        genes=p.get('gene_ids');size=card['panel']['size']
        require(type(size) is int and size>0 and (mode=='constructed' or size==128),'Actual panel size128 required')
        require(isinstance(genes,list) and len(genes)==size and len(set(genes))==size
                and all(isinstance(g,str) and g and not any(x in g for x in '\t\r\n') for g in genes) and p.get('size')==size
                and p.get('rule')==card['panel']['rule'],'Panel rule/ordered gene universe')
    check_panel(panel,FIT)
    require(final.get('panel_identity')==panel['identity'],'Final panel identity')
    models=final.get('models',{});require(set(models)==set(ARMS),'Three selected model manifests')
    for arm,manifest in models.items():
        directory=_path(root,manifest.get('directory'))
        files=manifest.get('files');require(isinstance(files,list) and files,'Empty model manifest')
        require(files==sorted(files,key=lambda p:p['path']) and len({p['path'] for p in files})==len(files),'Model file order/duplicates')
        require(manifest.get('identity')==digest(files),'Model identity differs')
        for pin in files:require(_pin(root,pin).is_relative_to(directory),'Model file outside own directory')
        require({p.resolve() for p in directory.rglob('*') if p.is_file()}=={_path(root,p['path']) for p in files},'Unmanifested model files')
    features=final.get('features',{});require(set(features)==set(FIT+HELD),'Eight H-only feature caches')
    for c,f in features.items():
        pin=f.get('pin',f.get('file'))
        _pin(root,pin)
        require(f.get('feature_identity')==pin['sha256'],'Feature identity differs')
    selection=read('selection.json');require(set(selection)==set(ARMS),'Control selection arms')
    expected_reports={};fold_count=0
    for arm in ARMS:
        selected=selection[arm];folds=selected.get('folds',[])
        require(len(folds)==8,'Exactly eight inner fits per arm')
        seen=set();risks=[[],[]]
        controls=card.get('controls',{}).get(arm)
        require(isinstance(controls,list) and len(controls)==2 and all(isinstance(x,dict) for x in controls),'Two explicit controls required')
        for fold in folds:
            k,c=fold.get('control_index'),fold.get('held_case_id')
            require(type(k) is int and k in (0,1) and c in FIT and (k,c) not in seen,'Unique inner boundary')
            seen.add((k,c));train=[x for x in FIT if x!=c]
            require(fold.get('train_case_ids')==train,'Inner held patient leaked into training')
            check_panel(fold.get('panel'),train)
            risk=fold.get('raw_mse');require(type(risk) in (int,float) and math.isfinite(risk) and risk>=0,'Finite inner MSE')
            risks[k].append(float(risk));fold_count+=1
            path=fold.get('fit_report_path');require(path not in expected_reports,'Repeated inner report')
            expected_reports[path]=(arm,k,c,train,fold['panel'])
        computed=[statistics.mean(r) for r in risks]
        require(isinstance(selected.get('candidate_risks'),list) and len(selected['candidate_risks'])==2,'Two candidate risks')
        for a,b in zip(selected['candidate_risks'],computed):_equal_numbers(a,b,'Equal-patient inner risk')
        best=min(range(2),key=lambda i:(computed[i],i))
        require(type(selected.get('selected_index')) is int and selected['selected_index']==best,'Earliest-index minimum-risk control')
        path=selected.get('final_fit_report');require(path not in expected_reports,'Repeated final report')
        expected_reports[path]=(arm,best,None,list(FIT),panel)
    require(fold_count==24 and len(expected_reports)==27,'24 inner plus3 final fits')
    fit_ids=set();core_reports={}
    for path,(arm,k,c,train,fit_panel) in expected_reports.items():
        require(isinstance(path,str) and _path(root,path).is_relative_to(root/'fit_runs'),'Report outside fit_runs')
        report=read(path)
        require(report.get('card_id')==cid and report.get('arm_id')==arm and report.get('control_index')==k
                and report.get('held_case_id')==c and report.get('train_case_ids')==train
                and report.get('panel_identity')==fit_panel['identity'] and isinstance(report.get('report'),dict) and report['report'],'Fit report/control/boundary mismatch')
        fid=report.get('fit_id');require(isinstance(fid,str) and fid and fid not in fit_ids,'Distinct actual fit IDs')
        fit_ids.add(fid)
        core=report['report'];core_reports[fid]=core
        require(core.get('control')==card['controls'][arm][k] and core.get('case_ids')==train
                and core.get('gene_ids')==fit_panel['gene_ids'],'Core fitted control/case/gene boundary differs')
        patients=core.get('patient_ids')
        require(isinstance(patients,list) and len(patients)==len(train)
                and set(patients)=={bycase[x]['patient_id'] for x in train},'Core fitted patient boundary differs')
        require(isinstance(card.get('feature_basis_identity'),str) and card['feature_basis_identity']
                and core.get('expected_feature_identity')==card['feature_basis_identity'],'Shared feature recipe basis differs')
        for name in ('model_constructions','bank_constructions','reference_bank_constructions'):
            require(type(core.get(name)) is int and core[name]==1,'Core construction count differs: '+name)
        for name in ('optimizer_attempts','optimizer_executed','optimizer_committed','posterior_count'):
            require(type(core.get(name)) is int and core[name]>=0,'Missing/invalid core source counter: '+name)
        require(core['optimizer_committed']<=core['optimizer_executed']<=core['optimizer_attempts'],'Core optimizer attempt/execute/commit order')
        require(core['posterior_count']==(len(train) if core['control'].get('gamma',0)>0 else 0),'Posterior count versus fitted control/boundary')
        if 'posterior_constructions' in core:
            require(core['posterior_constructions']==core['posterior_count'],'Posterior construction provenance')
        require(core.get('latest_finite_state') is True and core.get('status') in ('max_steps','time_cap'),'Core did not return an admissible finite state')
    require({p.resolve() for p in (root/'fit_runs').glob('*.json')}=={_path(root,p) for p in expected_reports},'Unexpected/missing actual fit reports')
    summary=read('fitting_summary.json')
    require(summary.get('neural_fit_started')==27 and summary.get('neural_fit_returned')==27
            and summary.get('selected_states')==3,'Incomplete actual fit counters')
    require(final.get('fitting_summary')==summary,'Final fitting summary differs')
    source_totals={key:sum(report[key] for report in core_reports.values()) for key in
                   ('model_constructions','bank_constructions','reference_bank_constructions',
                    'optimizer_attempts','optimizer_executed','optimizer_committed')}
    source_totals['posterior_objects']=sum(report['posterior_count'] for report in core_reports.values())
    for key,value in source_totals.items():
        if key in summary or key not in ('model_constructions','bank_constructions'):
            require(type(summary.get(key)) is int and summary[key]==value,'Source-reported counter total differs: '+key)
    if 'scientific_fit_calls' in summary:
        require(summary['scientific_fit_calls']==(27 if mode=='actual' else 0),'Constructed calls cannot be scientific fits')
    seal=read('prediction_seal.json');_identity(seal)
    require(seal.get('schema')=='virtualst.fusion.prediction_seal.v001' and seal.get('card_id')==cid,'Prediction seal ancestry')
    predictions=seal.get('predictions',{});keys={a+'/'+c for a in ARMS for c in HELD}
    require(set(predictions)==keys,'All exact12 predictions required')
    predarrays={};predpaths=set()
    for key,pin in predictions.items():
        arm,c=key.split('/');path=_pin(root,pin,original_output_root);predpaths.add(path)
        require(path==root/'predictions'/f'{arm}__{c}.npz','Canonical prediction path')
        arr=_npz(path,('mean','support_ids','gene_ids','metadata_json'));meta=arr['metadata'];mean=arr['mean']
        require(mean.dtype==np.float64 and mean.shape==(32,len(panel['gene_ids'])) and np.isfinite(mean).all() and np.all(mean>=0),'Finite nonnegative native mean')
        require(arr['support_ids'].tolist()==plans[c]['support_ids'] and arr['gene_ids'].tolist()==panel['gene_ids'],'Prediction gene/support order')
        require(meta.get('schema')=='virtualst.fusion.prediction.v001' and meta.get('card_id')==cid and meta.get('arm_id')==arm
                and meta.get('case_id')==c and meta.get('model_identity')==models[arm]['identity']
                and meta.get('panel_identity')==panel['identity'] and meta.get('feature_identity')==features[c]['feature_identity']
                and meta.get('units')=='expected_observed_native_count' and meta.get('backbone_adapted') is False,'Prediction H-only model ancestry')
        predarrays[key]=arr
    require({p.resolve() for p in (root/'predictions').glob('*.npz')}==predpaths,'Unexpected/missing prediction files')
    per_case=[];truthpins={}
    for c in HELD:
        reservation=read('held_read_'+c+'.json')
        require(reservation==dict(card_id=cid,case_id=c,seal_identity=seal['identity'],state='RESERVED_ONCE_BEFORE_ORIGINAL_READ'),'Held read reservation')
        path=root/'truth'/f'{c}.npz';arr=_npz(path,('counts','observed','support_ids','gene_ids','metadata_json'))
        y,m,meta=arr['counts'],arr['observed'],arr['metadata']
        require(y.dtype==np.float64 and m.dtype==np.bool_ and y.shape==m.shape==(32,len(panel['gene_ids']))
                and np.array_equal(np.isnan(y),~m) and np.isfinite(y[m]).all() and np.all(y[m]>=0)
                and np.all(y[m]==np.floor(y[m])) and np.all(y[m]<=2**53) and m.any(),'Native observed integer/missing truth')
        require(arr['support_ids'].tolist()==plans[c]['support_ids'] and arr['gene_ids'].tolist()==panel['gene_ids'],'Truth support/gene order')
        require(meta.get('schema')=='virtualst.fusion.truth.v001' and meta.get('card_id')==cid and meta.get('case_id')==c
                and meta.get('source_key')==bycase[c]['source_key'] and meta.get('input_counts_sha256')==bycase[c]['counts']['sha256']
                and meta.get('seal_identity')==seal['identity'],'Truth source/seal ancestry')
        mses={};n=int(m.sum())
        for arm in ARMS:
            error=predarrays[arm+'/'+c]['mean'][m]-y[m];sse=float(np.dot(error,error));mse=sse/n
            score=read(f'scores/{arm}__{c}.json')
            require(score.get('card_id')==cid and score.get('arm_id')==arm and score.get('case_id')==c and score.get('n_observed')==n,'Native score binding')
            _equal_numbers(score.get('sse'),sse,'Native SSE');_equal_numbers(score.get('mse'),mse,'Native MSE');mses[arm]=mse
        per_case.append(dict(case_id=c,mse=mses));truthpins[c]=file_pin(path,root)
    require({p.name for p in (root/'truth').glob('*.npz')}=={c+'.npz' for c in HELD},'Exactly four saved truths')
    aggregate=read('aggregate.json')
    require(aggregate.get('card_id')==cid and [r.get('case_id') for r in aggregate.get('per_case',[])]==list(HELD),'Aggregate case order')
    for a,b in zip(aggregate['per_case'],per_case):
        require(set(a.get('mse',{}))==set(ARMS),'Aggregate arms')
        for arm in ARMS:_equal_numbers(a['mse'][arm],b['mse'][arm],'Aggregate MSE')
    _check_contrast(aggregate.get('primary'),contrast(per_case,'fused_joint','direct_mean',primary=True))
    comparisons=aggregate.get('comparisons',{});require(set(comparisons)=={'reference_vs_direct','fused_vs_reference'},'Planned contrasts')
    _check_contrast(comparisons['reference_vs_direct'],contrast(per_case,'reference_mean','direct_mean'))
    _check_contrast(comparisons['fused_vs_reference'],contrast(per_case,'fused_joint','reference_mean'))
    require(final.get('aggregate')==aggregate and final.get('scope')==aggregate.get('scope'),'Final aggregate/scope differs')
    scope=final.get('scope')
    require(isinstance(scope,dict) and scope.get('cohort')=='HER2ST_one_repeatedly_adaptive_cohort'
            and scope.get('fit_cases')==list(FIT) and scope.get('held_cases')==list(HELD)
            and scope.get('fit_supports')==16 and scope.get('score_supports')==32
            and scope.get('genes')==len(panel['gene_ids']),'Adaptive sampled-support scope differs')
    require(all(scope.get(key) is False for key in ('independent_confirmation','full_pixel_adaptation',
                'fine_resolution_truth','data_efficiency_curve')),'Unsupported scientific scope claim')
    ep=root/'events.jsonl';require(ep.is_file() and ep.stat().st_size<=32*1024**2,'Event ledger missing/oversized')
    events=[json.loads(line,object_pairs_hook=_pairs) for line in ep.read_text(encoding='utf-8').splitlines() if line.strip()]
    prev_seq=-1;prev_time=-1.
    for e in events:
        require(type(e.get('seq')) is int and e['seq']>prev_seq and type(e.get('elapsed_s')) in (int,float)
                and math.isfinite(e['elapsed_s']) and e['elapsed_s']>=prev_time and isinstance(e.get('event'),str),'Event order/time invalid')
        prev_seq,prev_time=e['seq'],e['elapsed_s']
    def named(name):return [(i,e) for i,e in enumerate(events) if e['event']==name]
    starts,returns=named('FIT_STARTED'),named('FIT_RETURNED')
    require(len(starts)==len(returns)==27 and {e.get('fit_id') for _,e in starts}==fit_ids
            and {e.get('fit_id') for _,e in returns}==fit_ids,'Actual fit events/report count')
    for fid in fit_ids:
        require(next(i for i,e in starts if e['fit_id']==fid)<next(i for i,e in returns if e['fit_id']==fid),'Fit return before start')
        event=next(e for _,e in returns if e['fit_id']==fid)
        for key in ('optimizer_attempts','optimizer_executed','optimizer_committed'):
            if key in event:require(event[key]==core_reports[fid][key],'Fit event/core optimizer counters differ')
    seals=named('PREDICTION_SEALED');saved=named('PREDICTION_SAVED')
    require(len(seals)==1 and seals[0][1].get('seal_identity')==seal['identity'] and len(saved)==12,'One complete prediction seal')
    require({e.get('arm_id')+'/'+e.get('case_id') for _,e in saved}==keys and max(i for i,_ in saved)<seals[0][0],'All predictions before seal')
    require(max(i for i,_ in returns)<min(i for i,_ in saved),'All final fitting must precede saved predictions')
    for _,e in saved:
        key=e['arm_id']+'/'+e['case_id'];require(_pin(root,e.get('pin'),original_output_root)==_pin(root,predictions[key],original_output_root),'Prediction event pin differs')
    reads=[(i,e) for i,e in named('PINNED_INPUT_READ') if e.get('kind')=='counts']
    traversals=named('COUNT_GZIP_TRAVERSAL')
    require(len(reads)==len(traversals)==8 and {e.get('case_id') for _,e in reads}==set(FIT+HELD)
            and {e.get('case_id') for _,e in traversals}==set(FIT+HELD),'Exactly one original count read/traversal each')
    for c in FIT+HELD:
        ri,re=next((i,e) for i,e in reads if e['case_id']==c);ti,te=next((i,e) for i,e in traversals if e['case_id']==c)
        require(re.get('bytes')==bycase[c]['counts']['bytes'] and re.get('sha256')==bycase[c]['counts']['sha256']
                and te.get('role')==bycase[c]['role'] and ri<ti,'Count read source/role/traversal differs')
        if c in HELD:require(ri>seals[0][0] and ti>seals[0][0],'Held RNA before all12 predictions/seal')
        else:require(ti<min(i for i,_ in starts),'Original fitting counts must precede inner fits')
    truth_events=named('HELD_TRUTH_SAVED')
    require(len(truth_events)==4 and {e.get('case_id') for _,e in truth_events}==set(HELD),'Four truth persistence events')
    for i,e in truth_events:
        require(i>next(j for j,x in traversals if x['case_id']==e['case_id']) and _pin(root,e.get('pin'))==root/'truth'/f"{e['case_id']}.npz",'Truth event pin/order')
    require(len(named('RESULT_SAVED'))==1 and named('RESULT_SAVED')[0][0]>max(i for i,_ in truth_events),'Result event after truths')
    if mode=='actual':
        supervisor=read('supervisor_result.json')
        require(supervisor.get('card_id')==cid and supervisor.get('status')=='PASS'
                and type(supervisor.get('exit_code')) is int and supervisor['exit_code']==0,'Actual supervisor terminal PASS required')
        flags=[value for key,value in supervisor.items() if 'cap' in key.lower() and ('exceed' in key.lower() or 'hit' in key.lower())]
        require(flags and all(value is False for value in flags),'Actual resource caps missing/exceeded')
    return dict(schema='virtualst.fusion.saved_verification.v001',status='PASS',mode=mode,card_id=cid,
                source_digest=card['source_digest'],models_verified=3,predictions_verified=12,truths_verified=4,
                saved_fit_reports_verified=27,source_reported_totals=source_totals,
                original_inputs_opened=0,models_constructed=0,fits=0,
                scientific_confirmation=False,primary=aggregate['primary'],
                limitation='Saved consistency only; constructed outputs are invented; no independent scientific confirmation.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    parser.add_argument('--mode',choices=('actual','constructed'),default='actual')
    parser.add_argument('--original-output-root')
    args=parser.parse_args()
    try:
        print(json.dumps(verify(args.output,mode=args.mode,original_output_root=args.original_output_root),sort_keys=True,allow_nan=False))
    except (ValueError,OSError,KeyError,TypeError) as exc:
        print(json.dumps(dict(status='FAIL',error=str(exc)),sort_keys=True));return 1
    return 0


if __name__=='__main__':raise SystemExit(main())
