"""Independent saved-only native-PSD consistency checker; never loads a model.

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
import io
import struct

import numpy as np

ARMS = ('softplus_direct', 'psd_direct_profile', 'psd_reference_profile', 'psd_reference_bp')
ENGINES = dict(softplus_direct='softplus_adam', psd_direct_profile='psd_profile',
               psd_reference_profile='psd_profile', psd_reference_bp='psd_factor_bp')
COUNTERS = ('model_constructions','bank_constructions','posterior_count',
            'optimizer_attempts','optimizer_executed','optimizer_committed',
            'head_solve_calls','head_attempted_iterations','head_spectral_proposals',
            'head_committed_iterations','head_restarts','outer_attempts','outer_accepted',
            'reference_cache_builds','moment_compilations','adapter_forwards')
COMMON = COUNTERS[:6]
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


def _loads(value):
    return json.loads(value, object_pairs_hook=_pairs,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Nonfinite JSON '+x)))


def _historical_pin(pin):
    require(isinstance(pin,dict) and set(pin)=={'path','bytes','sha256'},'Exact historical pin required')
    require(isinstance(pin['path'],str) and bool(pin['path']) and type(pin['bytes']) is int
            and pin['bytes']>0 and isinstance(pin['sha256'],str) and len(pin['sha256'])==64
            and all(c in '0123456789abcdef' for c in pin['sha256']),'Invalid historical pin')


def _number(value,name,*,nonnegative=True):
    require(type(value) in (int,float) and math.isfinite(value)
            and (not nonnegative or value>=0),'Invalid finite scalar: '+name)
    return value


def _archive(path, *, fields=None, cap=16*1024**2, numeric=False):
    """Validate all headers before allocating any array; never permit pickle."""
    require(path.is_file() and path.stat().st_size<=cap,'Missing/oversized NPZ')
    arrays={};payloads={}
    try:
        # Bound the central-directory entry count before ZipFile allocates it.
        with path.open('rb') as stream:
            require(path.stat().st_size>=22,'Truncated NPZ directory')
            stream.seek(-22,2);end=stream.read(22)
        sig,disk,cdisk,dcount,count,size,offset,comment=struct.unpack('<4s4H2LH',end)
        require(sig==b'PK\x05\x06' and disk==cdisk==comment==0 and 0<count==dcount<=512
                and size<=512*(46+512) and offset+size==path.stat().st_size-22,
                'Bounded non-ZIP64 NPZ central directory required')
        with zipfile.ZipFile(path) as archive:
            members=archive.infolist();names=[m.filename for m in members]
            require(0<len(members)<=512 and len(set(names))==len(names)
                    and all('/' not in n and '\\' not in n and n.endswith('.npy') for n in names)
                    and sum(m.file_size for m in members)<=cap,'NPZ member/expanded-byte cap')
            if fields is not None:require(set(names)=={n+'.npy' for n in fields},'Unexpected NPZ members')
            for member in members:
                require(not numeric or member.compress_type==zipfile.ZIP_STORED,'Stored numeric model archive required')
                with archive.open(member) as stream:
                    version=np.lib.format.read_magic(stream)
                    require(version in ((1,0),(2,0)),'Unsupported NPY header version')
                    header=(np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0)
                    shape,fortran,dtype=header(stream,max_header_size=65536)
                    require(not dtype.hasobject and dtype.fields is None and dtype.kind in ('b','i','u','f','U')
                            and len(shape)<=8 and all(type(n) is int and n>=0 for n in shape),'Unsafe NPY dtype/shape')
                    require(not numeric or dtype.kind in ('b','i','u','f'),'Numeric deployment arrays required')
                    require(math.prod(shape)*dtype.itemsize==member.file_size-stream.tell(),'NPY payload/header size differs')
                payloads[member.filename]=archive.read(member)
        for name,raw in payloads.items():
            value=np.load(io.BytesIO(raw),allow_pickle=False,max_header_size=65536)
            require(value.dtype.kind!='f' or np.isfinite(value).all() or not numeric,'Nonfinite deployment array')
            arrays[name[:-4]]=value
    except (OSError,EOFError,KeyError,TypeError,zipfile.BadZipFile) as exc:
        raise ValueError('Unreadable saved NPZ') from exc
    return arrays,payloads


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
    arrays,_=_archive(path,fields=fields)
    meta=arrays.pop('metadata_json')
    require(meta.shape==() and meta.dtype.kind=='U','Scalar unicode metadata required')
    obj=_loads(str(meta.item()))
    require(isinstance(obj,dict),'Metadata object required')
    arrays['metadata']=obj
    for key in ('support_ids','gene_ids'):
        a=arrays[key]
        require(a.ndim==1 and a.dtype.kind=='U' and len(a)>0 and len(set(a.tolist()))==len(a)
                and all(x and not any(c in x for c in '\t\r\n') for x in a.tolist()),'Ordered distinct unicode '+key)
    return arrays


def _feature(root,c,entry,case,plan,card,mode):
    pin=entry.get('pin');path=_pin(root,pin)
    require(path==root/'features'/(c+'.npz'),'Canonical copied H path')
    require(entry.get('feature_identity')==pin['sha256']
            and (pin['bytes'],pin['sha256'])==(case['features']['bytes'],case['features']['sha256']),
            'Copied H differs from byte-pinned parent cache')
    limits=card.get('limits',{})
    cap=limits.get('max_feature_expanded_bytes')
    require(type(cap) is int and 0<cap<=512*1024**2,'Bounded feature expanded-byte limit')
    file_cap=limits.get('max_feature_file_bytes')
    require(type(file_cap) is int and 0<file_cap<=512*1024**2 and path.stat().st_size<=file_cap,'Feature byte limit')
    arr,_=_archive(path,fields=('h','row','col','weight','n_supports','support_ids','metadata_json'),cap=cap)
    h,row,col,w=arr['h'],arr['row'],arr['col'],arr['weight']
    require(type(card.get('feature_width')) is int and card['feature_width']>0
            and (card['feature_width']==1536 or mode=='constructed'),
            'Actual H width1536 required')
    require(h.dtype==np.float64 and h.ndim==2 and h.shape[1]==card['feature_width'] and len(h)>0
            and np.isfinite(h).all(),'Finite declared pure H matrix')
    n=arr['n_supports'];ids=arr['support_ids'];meta=arr['metadata_json']
    require(n.shape==() and n.dtype.kind in ('i','u') and int(n)==len(plan['support_ids'])
            and ids.dtype.kind=='U' and ids.ndim==1 and ids.tolist()==plan['support_ids'],'H support boundary/order')
    require(row.dtype==col.dtype==np.int64 and row.ndim==1 and row.shape==col.shape==w.shape
            and w.dtype==np.float64 and np.isfinite(w).all() and np.all(w>=0)
            and np.all(row>=0) and np.all(row<int(n)) and np.all(col>=0) and np.all(col<len(h))
            and np.all(np.bincount(row,weights=w,minlength=int(n))>0),'H finite fixed nonempty COO geometry')
    require(meta.shape==() and meta.dtype.kind=='U','H scalar unicode metadata')
    meta=_loads(str(meta.item()))
    require(isinstance(meta,dict) and meta.get('case_id')==c and meta.get('patient_id')==case['patient_id']
            and meta.get('feature_basis_identity')==card['feature_basis_identity']
            and meta.get('image_pin')==case['image'] and meta.get('selection_pin')==case['selection']
            and meta.get('contract')==card.get('feature_contract')
            and card.get('feature_contract')==('frozen_final_local_context1536' if mode=='actual'
                                             else 'invented_features_no_actual_backbone'),
            'Pure H recipe/source/patient ancestry')
    return path


def _model(root,arm,manifest,card,panel,plans,bycase):
    directory=_path(root,manifest.get('directory'))
    require(directory==root/'models'/arm,'Canonical per-arm model directory')
    files=manifest.get('files')
    require(isinstance(files,list) and len(files)==2 and files==sorted(files,key=lambda p:p['path'])
            and len({p['path'] for p in files})==2,'Exact sorted model metadata/archive manifest')
    require(manifest.get('identity')==digest(files),'Model identity differs')
    paths={_pin(root,p) for p in files}
    require(paths=={directory/'metadata.json',directory/'state.npz'}
            and {p for p in directory.rglob('*') if p.is_file()}==paths,
            'Missing/unmanifested model files')
    meta=_json(directory/'metadata.json');config=meta.get('config',{})
    expected_schema=('virtualst.fused_native_h_only.v001' if arm=='softplus_direct'
                     else 'virtualst.native_psd.h_only.v001')
    require(meta.get('schema')==expected_schema and meta.get('config_sha256')==digest(config),
            'Typed model schema/config identity')
    top={'schema','config','config_sha256','bank','flags','expected_feature_identity','conventions',
         'source_pins','ancestry','arrays','archive'}
    if arm!='softplus_direct':top.add('fit_metadata')
    require(set(meta)==top,'Exact typed deployment metadata fields')
    conventions=(dict(features='declared_shared_H_basis_recipe_no_query_RNA',
        support='fixed_nonnegative_COO_W_row_mass_positive',output='native_observed_gene_expression_mean_W_times_atomic_m',
        preprocessing='caller_supplies_declared_H_basis_or_reconstructs_lawful_transform_separately')
        if arm=='softplus_direct' else dict(features='declared_shared_frozen_H_basis_recipe',
        support='fixed_nonnegative_COO_W_row_mass_positive',mean='epsilon_m_times_row_mass_plus_native_positive_quadratic_moments',
        reference='fixed_raw_H_cosine_patient_excluded_density_sqrt_ratio_map',
        phi='one_plus_tanh_affine_divided_by_sqrt_hidden',preprocessing='caller_supplies_declared_lawful_H_basis_no_callbacks'))
    require(meta.get('conventions')==conventions,'Typed deployment conventions')
    ancestry=meta.get('ancestry',{})
    require(all(ancestry.get(k)==v for k,v in dict(card_id=card['card_id'],arm_id=arm,
            panel_identity=panel['identity'],source_digest=card['source_digest'],backbone_adapted=False).items()),
            'Model export ancestry')
    require(config.get('gene_ids')==panel['gene_ids'] and config.get('input_dim')==card['feature_width']
            and config.get('seed')==card['seed'] and config.get('dtype')=='float64'
            and meta.get('expected_feature_identity')==card['feature_basis_identity'],
            'Model ordered genes/input/basis/seed/dtype')
    reference=arm not in ('softplus_direct','psd_direct_profile')
    flags=meta.get('flags',{})
    require(set(flags)==({'reference_enabled','joint_training_enabled'} if arm=='softplus_direct' else {'reference_enabled'})
            and flags.get('reference_enabled') is reference,'Model exact reference flags')
    if arm=='softplus_direct':require(flags.get('joint_training_enabled') is False,'Softplus auxiliary flag')
    else:require(config.get('reference_enabled') is reference,'PSD reference config/flag')
    source=meta.get('source_pins');pinned={p['path']:p for p in card['source_pins']}
    if isinstance(source,dict):
        source=[dict(path='src/virtualst/fused_native_v001/'+k,**v) for k,v in source.items()]
    require(isinstance(source,list) and source,'Model source closure missing')
    if arm=='softplus_direct':
        expected_sources={'src/virtualst/fused_native_v001/'+name for name in
                          ('__init__.py','contracts.py','joint.py','model.py','persistence.py','reference.py','training.py')}
    else:
        expected_sources={'src/virtualst/__init__.py',
                          *('src/virtualst/fused_native_v001/'+name for name in
                            ('__init__.py','contracts.py','reference.py','model.py','persistence.py')),
                          *('src/virtualst/native_psd_v001/'+name for name in
                            ('__init__.py','psd_solver.py','reference.py','model.py','moments.py','training.py','persistence.py'))}
    require({p.get('path') for p in source}==expected_sources and len(source)==len(expected_sources),
            'Exact typed model source closure')
    if arm!='softplus_direct':require(source==sorted(source,key=lambda p:p['path']),'Sorted PSD source closure')
    for pin in source:
        _historical_pin(pin);require(pinned.get(pin['path'])==pin,'Model source not in frozen card closure')
    bank=meta.get('bank');_identity(bank)
    require(bank.get('schema')=='virtualst.fused_native_reference_bank.v001'
            and bank.get('fitted_case_ids')==list(FIT)
            and bank.get('fitted_patient_ids')==[bycase[c]['patient_id'] for c in FIT]
            and bank.get('gene_ids')==panel['gene_ids']
            and bank.get('feature_identities')==[card['feature_basis_identity']],
            'Saved bank fit-only genes/patients/basis')
    require(bank.get('normalization')=='patient_equal_observed_mean_native_count_per_support_mass_then_ratio_minus_one'
            and bank.get('patient_exclusion')=='refit_scale_and_values_using_only_other_patient_groups'
            and bank.get('support_convention')=='fixed_nonnegative_COO_W_row_mass_positive'
            and bank.get('storage_limits')==dict(max_patients=64,max_excluded_elements=20000000)
            and _number(bank.get('epsilon'),'bank epsilon')>0,'Saved reference bank conventions')
    rows=[(c,bycase[c]['patient_id'],s) for c in FIT for s in plans[c]['support_ids']]
    require(list(zip(bank.get('case_ids',[]),bank.get('patient_ids',[]),bank.get('support_ids',[])))==rows,
            'Saved bank source/support row boundary')
    archive=meta.get('archive',{});ap=directory/'state.npz'
    require(set(archive)=={'name','bytes','sha256'} and archive['name']=='state.npz'
            and file_pin(ap,root)==dict(path=ap.relative_to(root).as_posix(),bytes=archive['bytes'],sha256=archive['sha256']),
            'Model archive byte identity')
    arrays,payloads=_archive(ap,cap=256*1024**2,numeric=True)
    require(list(payloads)==sorted(payloads),'Sorted model archive member order')
    records=meta.get('arrays',{})
    require(set(records)==set(payloads),'Model archive exact array manifest')
    for name,raw in payloads.items():
        a=arrays[name[:-4]];r=records[name]
        require(set(r)=={'shape','dtype','bytes','sha256','data_sha256'} and r['shape']==list(a.shape)
                and r['dtype']==str(a.dtype) and r['bytes']==len(raw) and r['sha256']==sha256(raw).hexdigest()
                and r['data_sha256']==sha256(np.ascontiguousarray(a).tobytes()).hexdigest(),
                'Model numeric array manifest/content differs')
        if name.startswith('bank.'):
            b=bank.get('tensors',{}).get(name[5:-4],{})
            require(b==dict(shape=r['shape'],dtype=r['dtype'],sha256=r['data_sha256']),
                    'Model bank tensor content identity')
    require({n for n in arrays if n.startswith('bank.')}=={'bank.'+n for n in bank.get('tensors',{})},
            'Exact saved bank arrays')
    n=len(rows);g=len(panel['gene_ids'])
    shapes={'base_keys':(n,card['feature_width']),'values':(n,g),'value_mask':(n,g),'gene_scale':(g,)}
    for i,patient in enumerate(bank['fitted_patient_ids']):
        count=n-bank['patient_ids'].count(patient)
        shapes[f'excluded_{i:04d}_values']=(count,g);shapes[f'excluded_{i:04d}_gene_scale']=(g,)
    require(set(bank['tensors'])==set(shapes),'Exact patient-excluded bank tensors')
    for key,shape in shapes.items():
        a=arrays['bank.'+key]
        require(a.shape==shape and (a.dtype==np.bool_ if key=='value_mask' else a.dtype in (np.float32,np.float64)),
                'Saved reference bank tensor shape/dtype')
        if key.endswith('gene_scale'):require(np.all(a>0),'Positive reference gene scale')
    require(np.all(arrays['bank.values'][~arrays['bank.value_mask']]==0),'Explicit missing bank values')
    for i,patient in enumerate(bank['fitted_patient_ids']):
        allowed=np.asarray(bank['patient_ids'])!=patient
        require(np.all(arrays[f'bank.excluded_{i:04d}_values'][~arrays['bank.value_mask'][allowed]]==0),
                'Explicit missing patient-excluded bank values')
    require(all(str(a.dtype)==config['dtype'] for name,a in arrays.items() if name.startswith('model.')),
            'Model numeric dtype differs from config')
    if arm=='softplus_direct':
        require(set(config)=={'input_dim','gene_ids','hidden','shared_rank','latent_dim','seed','loading_cap',
                'loading_init','reference_cap','dtype','reference_quality_features'}
                and config['reference_quality_features']==['max_cosine','normalized_entropy'],
                'Exact old softplus configuration schema')
        h,r,q=(config[x] for x in ('hidden','shared_rank','latent_dim'));d=card['feature_width']
        require(all(type(x) is int and x>0 for x in (h,r,q)) and h<=1024 and r<=256 and q<=32,'Bounded softplus dimensions')
        model_shapes={'shared_mean_factor':(r,g),'mean_bias':(g,),'residual_logit':(g,),
            'reference_mean_weight':(g,),'reference_mean_bias':(g,),
            'reference_loading_weight':(g,q),'reference_loading_bias':(g,q),
            'image_adapter.weight':(h,d),'image_adapter.bias':(h,),
            'shared_programs.weight':(r,h),'shared_programs.bias':(r,),
            'gene_residual.weight':(g,h),'gene_residual.bias':(g,),
            'key_projection.weight':(h,d),'reference_gate.weight':(1,h+2),
            'reference_gate.bias':(1,),'loading_head.weight':(g*q,h),'loading_head.bias':(g*q,)}
        require({n for n in arrays if n.startswith('model.')}=={'model.'+n for n in model_shapes}
                and all(arrays['model.'+n].shape==shape for n,shape in model_shapes.items()),
                'Exact old softplus numeric deployment shapes')
    else:
        require(set(config)=={'input_dim','gene_ids','hidden','seed','epsilon_m','reference_enabled','dtype'}
                and _number(config.get('epsilon_m'),'PSD epsilon_m')>0,'Exact new PSD configuration schema')
        h=config.get('hidden');require(type(h) is int and 0<h<=256,'PSD hidden width')
        k=h+1+int(reference);q=arrays.get('model.Q');g=len(panel['gene_ids'])
        require(set(n for n in arrays if n.startswith('model.'))=={'model.Q','model.adapter.weight','model.adapter.bias'}
                and q.shape==(g,k,k) and arrays['model.adapter.weight'].shape==(h,card['feature_width'])
                and arrays['model.adapter.bias'].shape==(h,),'PSD exact deployment shapes')
        eig=np.linalg.eigvalsh(.5*(q+q.swapaxes(-1,-2)));tol=1e-10*np.maximum(1.,np.max(np.abs(eig),axis=-1))
        require(np.all(np.max(np.abs(q-q.swapaxes(-1,-2)),axis=(-1,-2))<=tol) and np.all(eig[:,0]>=-tol),
                'Saved Q symmetry/PSD roundoff')
    return meta


def _spectral_counts(attempted,proposals,committed,restarts):
    # Every attempted iteration projects once; monotone FISTA restart projects again.
    require(all(type(x) is int and x>=0 for x in (attempted,proposals,committed,restarts))
            and committed<=attempted and restarts<=attempted
            and proposals==attempted+restarts,'PSD spectral work/restart accounting')


def _adam_history(core,adam):
    starts=core.get('optimizer_transaction_starts')
    attempts=core['optimizer_attempts'];executed=core['optimizer_executed'];committed=core['optimizer_committed']
    require(type(starts) is int and starts>=0 and isinstance(adam,list) and len(adam)==starts
            and committed<=executed<=attempts<=starts<=attempts+1
            and sum(e.get('committed') is True for e in adam)==committed,'Adam source transaction/history totals')
    aborted=[i for i,e in enumerate(adam) if e.get('committed') is not True]
    if aborted:
        rollback=core.get('optimizer_rollback_verified')
        require(aborted==[len(adam)-1] and core.get('status')=='time_cap'
                and isinstance(core.get('expired_stage'),str) and bool(core['expired_stage'])
                and isinstance(rollback,dict) and set(rollback)=={'factor','theta','model_Q','optimizer','gradients'}
                and all(x is True for x in rollback.values()),'Adam aborted transaction rollback receipt')
    else:
        require(starts==attempts==executed==committed,'Adam complete transactions differ')


def _psd_report(core,engine,arm):
    solver='factor_bp' if engine=='psd_factor_bp' else 'profile'
    reference=arm!='psd_direct_profile'
    require(core.get('schema')=='virtualst.native_psd.fit.v001' and core.get('solver')==solver
            and core.get('reference_enabled') is reference and core.get('failure') is None
            and core.get('latest_complete_state') is True,'PSD source type/finite/failure state')
    for key in COUNTERS:
        require(type(core.get(key)) is int and core[key]>=0,'Missing/invalid PSD source counter: '+key)
    _spectral_counts(core['head_attempted_iterations'],core['head_spectral_proposals'],
                     core['head_committed_iterations'],core['head_restarts'])
    require(core['outer_accepted']<=core['outer_attempts'],'PSD outer attempt/commit order')
    _number(core.get('elapsed_seconds'),'fit elapsed');require(_number(core.get('seconds_limit'),'fit seconds')>0,'Positive fit seconds')
    units=core.get('count_units',{})
    require(all(units.get(k)==v for k,v in dict(adapter_forwards='one AtomicCase encode call',
            moment_compilations='one case/mode compile_moments call',
            reference_cache_builds='one case reference_values call').items()),'PSD explicit accounting units')
    for key in ('optimizer_constructions','head_spectral_setup_calls'):
        require(type(core.get(key)) is int and core[key]>=0,'PSD typed work counter: '+key)
    require(core.get('outer_or_scientific_optimum_claim') is False,'Unsupported PSD optimum claim')
    heads=core.get('head_reports');require(isinstance(heads,list) and len(heads)==core['head_solve_calls'],
                                           'Head receipt/call accounting')
    mapping=dict(head_attempted_iterations='attempted_iterations',head_spectral_proposals='executed_spectral_proposals',
                 head_committed_iterations='committed_iterations',head_restarts='restarts')
    sums={k:0 for k in mapping};receipts=[]
    for entry in heads:
        require(isinstance(entry,dict) and entry.get('status')=='returned' and isinstance(entry.get('report'),dict),
                'Unknown/unreturned head work is inadmissible in a finite successful fit')
        report=entry['report'];receipts.append(report)
        for key,source in mapping.items():
            require(type(report.get(source)) is int and report[source]>=0,'Invalid returned head counter')
            sums[key]+=report[source]
        _spectral_counts(report['attempted_iterations'],report['executed_spectral_proposals'],
                         report['committed_iterations'],report['restarts'])
        require(report.get('objective_normalizer')==len(core['gene_ids'])
                and report.get('outer_or_scientific_optimum_claim') is False,'Conditional head certificate scope/normalizer')
        for key in ('initial_objective','objective','elapsed_seconds','seconds_limit'):_number(report.get(key),'head '+key)
        gap=report.get('normalized_head_gap_upper')
        if gap is not None:_number(gap,'normalized conditional head gap')
    require(all(core[k]==v for k,v in sums.items()) and core['head_spectral_setup_calls']==4*len(receipts),
            'Head source receipt totals differ')
    outer=core.get('outer_history');adam=core.get('adam_history')
    require(isinstance(outer,list) and len(outer)==core['outer_attempts']
            and sum(e.get('accepted') is True for e in outer)==core['outer_accepted'],'Outer trial source history totals')
    _adam_history(core,adam)
    if engine=='psd_profile':
        require(all(core[k]==0 for k in ('optimizer_attempts','optimizer_executed','optimizer_committed','optimizer_constructions')),
                'Profile must perform zero Adam work')
        require(core['head_solve_calls']>=1,'A saved profile state requires a head solve receipt')
    else:
        require(all(core[k]==0 for k in ('head_solve_calls','head_attempted_iterations','head_spectral_proposals',
                'head_committed_iterations','head_restarts','outer_attempts','outer_accepted','head_spectral_setup_calls'))
                and core['optimizer_constructions']==1,'Factor BP separate Adam/head work')
    require(core['reference_cache_builds']==(len(core['case_ids']) if reference else 0),
            'Source fixed reference cache builds versus fitting boundary')
    counts=core.get('original_observed_per_patient')
    require(isinstance(counts,dict) and set(counts)==set(core['patient_ids'])
            and all(type(n) is int and n>0 for n in counts.values())
            and core.get('original_observed_entries')==sum(counts.values()),'Original observed denominator accounting')
    init=core.get('initialization')
    require(isinstance(init,dict) and init.get('full_rank') is True and init.get('seed')==20261017
            and type(init.get('dimension')) is int and 1<init['dimension']<=258
            and init.get('factor_shape')==[len(core['gene_ids']),init['dimension'],init['dimension']]
            and all(isinstance(init.get(k),str) and len(init[k])==64 and all(c in '0123456789abcdef' for c in init[k])
                    for k in ('theta0_sha256','Q_initial_sha256')),'PSD typed full-rank initialization receipt')
    d=core.get('last_diagnostics');state=core.get('latest_state')
    require(isinstance(d,dict) and isinstance(state,dict) and d.get('state_provenance')==state
            and type(state.get('state_id')) is int and state['state_id']>=0
            and state.get('solver')==solver and type(state.get('step')) is int and state['step']>=0
            and isinstance(state.get('kind'),str) and bool(state['kind'])
            and core.get('diagnostic_status')=='saved_before_deadline','Saved diagnostic state provenance')
    for key in ('objective','off_native_raw_mse','mixture_native_raw_mse'):_number(d.get(key),'latest '+key)
    _number(d.get('min_eigenvalue'),'latest min_eigenvalue',nonnegative=False)
    require(d.get('raw_mse_denominator')=='original patient observed entries before mode duplication',
            'Native raw-risk denominator must precede mode duplication')
    if reference:
        on=_number(d.get('on_native_raw_mse'),'latest on raw MSE');weight=core['control'].get('reference_on_weight')
        require(type(weight) in (int,float) and 0<weight<1,'Reference mixture weight')
        _equal_numbers(d.get('reference_on_weight'),weight,'Diagnostic reference mixture weight')
        _equal_numbers(d['mixture_native_raw_mse'],weight*on+(1-weight)*d['off_native_raw_mse'],'Native raw-risk mixture')
    else:
        require(d.get('on_native_raw_mse') is None and d.get('reference_on_weight')==0,'Direct off-only raw-risk diagnostic')
        _equal_numbers(d['mixture_native_raw_mse'],d['off_native_raw_mse'],'Direct raw-risk mixture')
    unknown=core.get('unknown_diagnostics');require(isinstance(unknown,list),'Explicit unknown diagnostics')
    gap=d.get('mean_head_gap');_equal_numbers(d.get('head_gap'),gap,'Mean/alias conditional gap')
    if gap is None:
        require(d.get('head_gap_status')=='unknown' and any('mean_head_gap' in str(s) for s in unknown),
                'Unknown/capped head gap must be explicit')
    else:
        _number(gap,'latest mean conditional head gap')
        require(engine=='psd_profile' and d.get('head_gap_status')=='saved_finite_conditional_bound'
                and isinstance(d.get('head_certificate'),str) and bool(d['head_certificate'])
                and any(r.get('normalized_head_gap_upper')==gap and r.get('status')==d.get('head_status')
                        and r.get('certificate')==d['head_certificate'] for r in receipts),
                'Saved finite head gap/certificate must match a returned source receipt')


def _supervisor(supervisor,cid,limits):
    require(supervisor.get('schema')=='virtualst.native_psd.supervisor.v001'
            and supervisor.get('card_id')==cid and supervisor.get('status')=='PASS'
            and type(supervisor.get('exit_code')) is int and supervisor['exit_code']==0,
            'Actual supervisor terminal PASS required')
    require(all(supervisor.get(key) is False for key in ('wall_cap_exceeded','RSS_cap_exceeded','GPU_cap_exceeded')),
            'Actual resource caps missing/exceeded')
    require(_number(supervisor.get('elapsed_seconds'),'supervisor elapsed')<=limits['wall_seconds']
            and _number(supervisor.get('process_tree_RSS_peak_bytes'),'supervisor RSS')<=limits['RSS_bytes'],
            'Actual supervisor measured caps exceeded')


def _check_scope(scope,card,genes,mode):
    require(mode in ('actual','constructed'),'Unknown scope mode')
    require(scope==card.get('scientific_scope'),'Prospective scientific scope differs')
    allowed=('HER2ST_one_repeatedly_adaptive_cohort',) if mode=='actual' else ('HER2ST_one_repeatedly_adaptive_cohort','invented_computational_fixture')
    require(isinstance(scope,dict) and scope.get('cohort') in allowed
            and scope.get('fit_cases')==list(FIT) and scope.get('held_cases')==list(HELD)
            and scope.get('fit_supports')==16 and scope.get('score_supports')==32
            and scope.get('genes')==len(genes),'Adaptive sampled-support scope differs')
    require(all(scope.get(key) is False for key in ('independent_confirmation','full_pixel_adaptation',
                'fine_resolution_truth','data_efficiency_curve','joint_auxiliary_fitted')),'Unsupported scientific scope claim')


def verify(output, *, mode='actual', original_output_root=None):
    require(mode in ('actual','constructed'),'Unknown verification mode')
    root=Path(output).resolve(strict=True)
    require(root.is_dir(),'Saved output directory required')
    read=lambda name:_json(_path(root,name))
    card=read('card.json');_identity(card,'card_id');cid=card['card_id']
    require(card.get('schema')=='virtualst.native_psd.card.v001','Card schema')
    require(card.get('arm_ids')==list(ARMS) and card.get('fit_case_ids')==list(FIT) and card.get('held_case_ids')==list(HELD),'Exact arm/case partition')
    require(card.get('support_policy')=={'fit':16,'held':32},'Prospective support counts')
    require(type(card.get('seed')) is int and card['seed']==20261017,'Prospective seed')
    sources=card.get('source_pins')
    require(isinstance(sources,list) and sources and all(isinstance(p,dict) for p in sources),'Source pins missing')
    require(len({p.get('path') for p in sources})==len(sources),'Repeated source pins')
    require(card.get('source_digest')==digest(sorted(sources,key=lambda p:p['path'])),'Source digest differs')
    for p in sources:
        _historical_pin(p)
    cases=card.get('cases',[])
    require([c.get('case_id') for c in cases]==list(FIT+HELD),'Ordered eight cases required')
    bycase={c['case_id']:c for c in cases}
    require(len({c.get('patient_id') for c in cases})==8 and all(c.get('patient_id') and c.get('source_key') for c in cases),'Independent declared patient/source boundaries')
    for c in cases:
        require(all(isinstance(c.get(k),str) and bool(c[k]) for k in ('patient_id','source_key')),'Text source/patient identities')
        require(c.get('role')==('fit' if c['case_id'] in FIT else 'held'),'Case role differs')
        for key in ('image','counts','selection','features'):_historical_pin(c.get(key))
    require(isinstance(card.get('feature_basis_identity'),str) and len(card['feature_basis_identity'])==64,
            'Common feature recipe basis required')
    release,lease=read('owner_release.json'),read('lease.json')
    require(release.get('card_id')==cid and release.get('source_digest')==card['source_digest'],'Release ancestry')
    require(release.get('authority')=='D234' and type(release.get('invocations')) is int
            and release['invocations']==1,'One D234 finite invocation required')
    require(release==dict(schema='virtualst.native_psd.owner_release.v001',card_id=cid,
            source_digest=card['source_digest'],authority='D234',allowed_stage='one_finite_actual_micro',invocations=1),
            'Exact NEW release stage/schema')
    require(lease.get('card_id')==cid and type(lease.get('pid')) is int and lease['pid']>0
            and isinstance(lease.get('started_utc'),str) and bool(lease['started_utc'])
            and lease.get('reservation')=='EXCLUSIVE_ONE_INVOCATION','Exclusive lease missing')
    final=read('finalresult.json')
    require(final.get('schema')=='virtualst.native_psd.result.v001' and final.get('status')=='COMPLETE'
            and final.get('mode')==mode and final.get('card_id')==cid
            and final.get('source_digest')==card['source_digest'],'Result mode/card/completion mismatch')
    plans=read('support_plan.json');plans=plans.get('cases') if isinstance(plans,dict) else plans
    require(isinstance(plans,list) and [p.get('case_id') for p in plans]==list(FIT+HELD),'Support plan cases')
    plans={p['case_id']:p for p in plans}
    require(card.get('support_plans')==plans,'Prospectively frozen support plans differ')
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
    models=final.get('models',{});require(set(models)==set(ARMS),'Four selected model manifests')
    model_metadata={}
    for arm,manifest in models.items():
        model_metadata[arm]=_model(root,arm,manifest,card,panel,plans,bycase)
    features=final.get('features',{});require(set(features)==set(FIT+HELD),'Eight H-only feature caches')
    feature_paths=set()
    for c,f in features.items():
        feature_paths.add(_feature(root,c,f,bycase[c],plans[c],card,mode))
    require({p for p in (root/'features').glob('*.npz')}==feature_paths,'Exactly eight copied H caches')
    selection=read('selection.json');require(set(selection)==set(ARMS),'Control selection arms')
    expected_reports={};fold_count=0;panels={panel['identity']:panel}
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
            fp=fold['panel'];previous=panels.setdefault(fp['identity'],fp)
            require(previous==fp,'Panel identity reuse differs')
            risk=fold.get('raw_mse');require(type(risk) in (int,float) and math.isfinite(risk) and risk>=0,'Finite inner MSE')
            risks[k].append(float(risk));fold_count+=1
            path=fold.get('fit_report_path');require(path not in expected_reports,'Repeated inner report')
            expected_reports[path]=(arm,k,c,train,fold['panel'])
        computed=[statistics.mean(r) for r in risks]
        require(isinstance(selected.get('candidate_risks'),list) and len(selected['candidate_risks'])==2,'Two candidate risks')
        for a,b in zip(selected['candidate_risks'],computed):_equal_numbers(a,b,'Equal-patient inner risk')
        best=min(range(2),key=lambda i:(computed[i],i))
        require(type(selected.get('selected_index')) is int and selected['selected_index']==best,'Earliest-index minimum-risk control')
        require(selected.get('selected_control')==controls[best],'Selected control differs')
        path=selected.get('final_fit_report');require(path not in expected_reports,'Repeated final report')
        expected_reports[path]=(arm,best,None,list(FIT),panel)
    require(fold_count==32 and len(expected_reports)==36,'32 inner plus4 final fits')
    require(len(panels)==5 and {tuple(p['training_case_ids']) for p in panels.values()}==
            {tuple(FIT),*(tuple(c for c in FIT if c!=h) for h in FIT)},'Exactly five shared fit-only panels')
    fit_ids=set();core_reports={};fit_wrappers={};final_reports={}
    for path,(arm,k,c,train,fit_panel) in expected_reports.items():
        require(isinstance(path,str) and _path(root,path).is_relative_to(root/'fit_runs'),'Report outside fit_runs')
        report=read(path)
        require(report.get('card_id')==cid and report.get('arm_id')==arm and report.get('control_index')==k
                and type(report.get('control_index')) is int
                and report.get('held_case_id')==c and report.get('train_case_ids')==train
                and report.get('panel_identity')==fit_panel['identity'] and report.get('engine')==ENGINES[arm]
                and isinstance(report.get('report'),dict) and report['report'],'Fit report/engine/control/boundary mismatch')
        fid=report.get('fit_id');require(isinstance(fid,str) and fid and fid not in fit_ids,'Distinct actual fit IDs')
        require(fid==arm+'__c'+str(k)+'__'+(c or 'final') and path=='fit_runs/'+fid+'.json',
                'Canonical fit ID/report path differs')
        fit_ids.add(fid)
        core=report['report'];core_reports[fid]=core;fit_wrappers[fid]=report
        if c is None:final_reports[arm]=core
        require(core.get('control')==card['controls'][arm][k] and core.get('case_ids')==train
                and core.get('gene_ids')==fit_panel['gene_ids'],'Core fitted control/case/gene boundary differs')
        patients=core.get('patient_ids')
        require(isinstance(patients,list) and len(patients)==len(train)
                and set(patients)=={bycase[x]['patient_id'] for x in train},'Core fitted patient boundary differs')
        require(isinstance(card.get('feature_basis_identity'),str) and card['feature_basis_identity']
                and core.get('expected_feature_identity' if arm=='softplus_direct' else 'feature_identity')
                    ==card['feature_basis_identity'],'Shared feature recipe basis differs')
        for name in ('model_constructions','bank_constructions'):
            require(type(core.get(name)) is int and core[name]==1,'Core construction count differs: '+name)
        for name in ('optimizer_attempts','optimizer_executed','optimizer_committed','posterior_count'):
            require(type(core.get(name)) is int and core[name]>=0,'Missing/invalid core source counter: '+name)
        require(core['optimizer_committed']<=core['optimizer_executed']<=core['optimizer_attempts'],'Core optimizer attempt/execute/commit order')
        require(core['posterior_count']==0,'No auxiliary posterior in four native mean arms')
        if 'posterior_constructions' in core:
            require(type(core['posterior_constructions']) is int and core['posterior_constructions']==core['posterior_count'],'Posterior construction provenance')
        require(core.get('latest_finite_state') is True and isinstance(core.get('status'),str)
                and core['status'] and not any(x in core['status'].lower() for x in ('exception','nonfinite','failed')),
                'Core did not return an admissible finite state')
        if arm!='softplus_direct':_psd_report(core,ENGINES[arm],arm)
    require({p for p in (root/'fit_runs').glob('*.json')}=={_path(root,p) for p in expected_reports},'Unexpected/missing actual fit reports')
    require(card['controls']['psd_reference_profile']==card['controls']['psd_reference_bp'],
            'Same-forward profile/BP control menus differ')
    by_boundary={(w['arm_id'],w['control_index'],w['held_case_id']):w['report'] for w in fit_wrappers.values()}
    for k in range(2):
        for held in FIT:
            a=by_boundary[('psd_reference_profile',k,held)]['initialization']
            b=by_boundary[('psd_reference_bp',k,held)]['initialization']
            require(a==b,'Same-forward reference profile/BP theta0/Qinit differ')
    require(final_reports['psd_reference_profile']['initialization']==final_reports['psd_reference_bp']['initialization'],
            'Final same-forward reference profile/BP theta0/Qinit differ')
    for arm,core in final_reports.items():
        if arm!='softplus_direct':
            keys=('status','failure','control','solver','latest_finite_state','last_diagnostics','elapsed_seconds','seconds_limit')
            require(model_metadata[arm].get('fit_metadata')=={k:core[k] for k in keys},
                    'PSD exported final fit status/diagnostics differ')
    summary=read('fitting_summary.json')
    require(summary.get('fit_started')==36 and summary.get('fit_returned')==36
            and summary.get('selected_states')==4 and summary.get('deployment_model_reloads')==4
            and summary.get('panel_constructions')==5 and summary.get('fitting_original_count_reads')==4
            and summary.get('held_original_count_reads')==4,'Incomplete actual fitting accounting')
    require(final.get('fitting_summary')==summary,'Final fitting summary differs')
    require(set(summary.get('by_arm',{}))==set(ARMS),'Source accounting per exact arm')
    source_totals={};by_engine={}
    for arm in ARMS:
        reports=[r['report'] for r in fit_wrappers.values() if r['arm_id']==arm]
        totals={key:sum(r[key] for r in reports) if all(key in r for r in reports) else None for key in COUNTERS}
        row=summary['by_arm'][arm]
        require(isinstance(row,dict) and set(row)==set(COUNTERS) and
                all(row[k] is None if v is None else type(row[k]) is int for k,v in totals.items()),
                'Typed source-reported per-arm counters: '+arm)
        require(summary['by_arm'][arm]==totals,'Source-reported per-arm counters differ: '+arm)
        source_totals[arm]=totals
        engine=ENGINES[arm];by_engine.setdefault(engine,[]).extend(reports)
    engine_totals={e:{key:sum(r[key] for r in rr) if all(key in r for r in rr) else None for key in COUNTERS}
                   for e,rr in by_engine.items()}
    if 'by_engine' in summary:require(summary['by_engine']==engine_totals,'Source-reported engine counters differ')
    require(summary.get('scientific_fit_calls')==(36 if mode=='actual' else 0),'Constructed calls cannot be scientific fits')
    seal=read('prediction_seal.json');_identity(seal)
    require(seal.get('schema')=='virtualst.fusion.prediction_seal.v001' and seal.get('card_id')==cid,'Prediction seal ancestry')
    predictions=seal.get('predictions',{});keys={a+'/'+c for a in ARMS for c in HELD}
    require(set(predictions)==keys,'All exact16 predictions required')
    predarrays={};predpaths=set()
    for key,pin in predictions.items():
        arm,c=key.split('/');path=_pin(root,pin,original_output_root);predpaths.add(path)
        require(path==root/'predictions'/f'{arm}__{c}.npz','Canonical prediction path')
        arr=_npz(path,('mean','support_ids','gene_ids','metadata_json'));meta=arr['metadata'];mean=arr['mean']
        require(mean.dtype==np.float64 and mean.shape==(32,len(panel['gene_ids'])) and np.isfinite(mean).all() and np.all(mean>=0),'Finite nonnegative native mean')
        require(arr['support_ids'].tolist()==plans[c]['support_ids'] and arr['gene_ids'].tolist()==panel['gene_ids'],'Prediction gene/support order')
        require(meta.get('schema')=='virtualst.native_psd.prediction.v001' and meta.get('card_id')==cid and meta.get('arm_id')==arm
                and meta.get('case_id')==c and meta.get('model_identity')==models[arm]['identity']
                and meta.get('panel_identity')==panel['identity'] and meta.get('feature_identity')==features[c]['feature_identity']
                and meta.get('units')=='expected_observed_native_count' and meta.get('backbone_adapted') is False,'Prediction H-only model ancestry')
        predarrays[key]=arr
    require({p for p in (root/'predictions').glob('*.npz')}==predpaths,'Unexpected/missing prediction files')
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
        require(meta.get('schema')=='virtualst.native_psd.truth.v001' and meta.get('card_id')==cid and meta.get('case_id')==c
                and meta.get('source_key')==bycase[c]['source_key'] and meta.get('input_counts_sha256')==bycase[c]['counts']['sha256']
                and meta.get('seal_identity')==seal['identity'],'Truth source/seal ancestry')
        mses={};n=int(m.sum())
        for arm in ARMS:
            error=predarrays[arm+'/'+c]['mean'][m]-y[m];sse=float(np.dot(error,error));mse=sse/n
            require(math.isfinite(sse) and math.isfinite(mse) and mse>=0,'Finite observed-only native raw MSE/SSE')
            score=read(f'scores/{arm}__{c}.json')
            require(score.get('card_id')==cid and score.get('arm_id')==arm and score.get('case_id')==c and score.get('n_observed')==n,'Native score binding')
            _equal_numbers(score.get('sse'),sse,'Native SSE');_equal_numbers(score.get('mse'),mse,'Native MSE');mses[arm]=mse
        per_case.append(dict(case_id=c,mse=mses));truthpins[c]=file_pin(path,root)
    require({p.name for p in (root/'truth').glob('*.npz')}=={c+'.npz' for c in HELD},'Exactly four saved truths')
    require({p.name for p in (root/'scores').glob('*.json')}=={a+'__'+c+'.json' for a in ARMS for c in HELD},
            'Exactly sixteen saved scores')
    require({p.name for p in root.glob('held_read_*.json')}=={'held_read_'+c+'.json' for c in HELD},
            'Exactly four held-read reservations')
    aggregate=read('aggregate.json')
    require(aggregate.get('card_id')==cid and [r.get('case_id') for r in aggregate.get('per_case',[])]==list(HELD),'Aggregate case order')
    for a,b in zip(aggregate['per_case'],per_case):
        require(set(a.get('mse',{}))==set(ARMS),'Aggregate arms')
        for arm in ARMS:_equal_numbers(a['mse'][arm],b['mse'][arm],'Aggregate MSE')
    _check_contrast(aggregate.get('primary'),contrast(per_case,'psd_reference_profile','softplus_direct',primary=True))
    comparisons=aggregate.get('comparisons',{})
    require(set(comparisons)=={'psd_direct_vs_softplus','reference_vs_psd_direct','profile_vs_factor_bp'},'Planned contrasts')
    for key,a,b in (('psd_direct_vs_softplus','psd_direct_profile','softplus_direct'),
                    ('reference_vs_psd_direct','psd_reference_profile','psd_direct_profile'),
                    ('profile_vs_factor_bp','psd_reference_profile','psd_reference_bp')):
        _check_contrast(comparisons[key],contrast(per_case,a,b))
    require(final.get('aggregate')==aggregate,'Final aggregate differs')
    scope=aggregate.get('scope');_check_scope(scope,card,panel['gene_ids'],mode)
    runtime=read('runtime.json');limits=card.get('limits',{})
    require(runtime==final.get('runtime') and runtime.get('card_id')==cid
            and runtime.get('new_base_model_constructions')==0 and runtime.get('new_image_decodes')==0
            and runtime.get('pure_H_cache_parent')==card.get('cache_parent')
            and isinstance(card.get('cache_parent'),dict) and bool(card['cache_parent']),
            'Measured runtime/cache parent/new-work provenance')
    for key,limit in (('elapsed_seconds','wall_seconds'),('own_RSS_peak_bytes','RSS_bytes'),
                      ('cuda_peak_allocated_bytes','GPU_bytes')):
        value=_number(runtime.get(key),key);cap=_number(limits.get(limit),limit)
        require(cap>0 and value<=cap,'Measured runtime cap exceeded: '+key)
    ep=root/'events.jsonl';require(ep.is_file() and ep.stat().st_size<=32*1024**2,'Event ledger missing/oversized')
    events=[_loads(line) for line in ep.read_text(encoding='utf-8').splitlines() if line.strip()]
    prev_seq=-1;prev_time=-1.
    for e in events:
        require(type(e.get('seq')) is int and e['seq']>prev_seq and type(e.get('elapsed_s')) in (int,float)
                and math.isfinite(e['elapsed_s']) and e['elapsed_s']>=prev_time and isinstance(e.get('event'),str),'Event order/time invalid')
        prev_seq,prev_time=e['seq'],e['elapsed_s']
    def named(name):return [(i,e) for i,e in enumerate(events) if e['event']==name]
    starts,returns=named('FIT_STARTED'),named('FIT_RETURNED')
    require(len(starts)==len(returns)==36 and {e.get('fit_id') for _,e in starts}==fit_ids
            and {e.get('fit_id') for _,e in returns}==fit_ids,'Actual fit events/report count')
    for fid in fit_ids:
        require(next(i for i,e in starts if e['fit_id']==fid)<next(i for i,e in returns if e['fit_id']==fid),'Fit return before start')
        event=next(e for _,e in returns if e['fit_id']==fid)
        start=next(e for _,e in starts if e['fit_id']==fid);wrapper=fit_wrappers[fid]
        require(all(start.get(k)==wrapper[k] for k in ('arm_id','engine','control_index','held_case_id','train_case_ids','panel_identity'))
                and all(event.get(k)==wrapper[k] for k in ('arm_id','engine'))
                and event.get('status')==core_reports[fid]['status'],
                'Fit event/wrapper source boundary differs')
        for key in ('optimizer_attempts','optimizer_executed','optimizer_committed'):
            if key in event:require(event[key]==core_reports[fid][key],'Fit event/core optimizer counters differ')
    seals=named('PREDICTION_SEALED');saved=named('PREDICTION_SAVED')
    require(len(seals)==1 and seals[0][1].get('seal_identity')==seal['identity'] and len(saved)==16,'One complete prediction seal')
    require({e.get('arm_id')+'/'+e.get('case_id') for _,e in saved}==keys and max(i for i,_ in saved)<seals[0][0],'All predictions before seal')
    require(max(i for i,_ in returns)<min(i for i,_ in saved),'All final fitting must precede saved predictions')
    for _,e in saved:
        key=e['arm_id']+'/'+e['case_id'];require(_pin(root,e.get('pin'),original_output_root)==_pin(root,predictions[key],original_output_root),'Prediction event pin differs')
    reloads=named('DEPLOYMENT_MODEL_RELOADED')
    require(len(reloads)==4 and {e.get('arm_id') for _,e in reloads}==set(ARMS),'Exactly four deployment reloads')
    for i,e in reloads:
        require(e.get('model_identity')==models[e['arm_id']]['identity']
                and max(j for j,_ in returns)<i
                and i<min(j for j,p in saved if p['arm_id']==e['arm_id']),
                'Saved model identity/reload/prediction order')
    feature_reads=[(i,e) for i,e in named('PINNED_INPUT_READ') if e.get('kind')=='features']
    ready=named('CACHED_H_FEATURE_READY')
    require(len(feature_reads)==len(ready)==8 and {e.get('case_id') for _,e in feature_reads}==set(FIT+HELD)
            and {e.get('case_id') for _,e in ready}==set(FIT+HELD),'Exactly eight parent H reads/copies')
    require(not [(i,e) for i,e in named('PINNED_INPUT_READ') if e.get('kind')=='image'],
            'Unexpected original image read this cycle')
    for c in FIT+HELD:
        ri,re=next((i,e) for i,e in feature_reads if e['case_id']==c)
        ci,ce=next((i,e) for i,e in ready if e['case_id']==c)
        require(re.get('bytes')==bycase[c]['features']['bytes'] and re.get('sha256')==bycase[c]['features']['sha256']
                and _pin(root,ce.get('pin'))==root/'features'/(c+'.npz') and ri<ci<min(i for i,_ in starts),
                'H source/copy/pin/order differs')
    reads=[(i,e) for i,e in named('PINNED_INPUT_READ') if e.get('kind')=='counts']
    traversals=named('COUNT_GZIP_TRAVERSAL')
    require(len(reads)==len(traversals)==8 and {e.get('case_id') for _,e in reads}==set(FIT+HELD)
            and {e.get('case_id') for _,e in traversals}==set(FIT+HELD),'Exactly one original count read/traversal each')
    for c in FIT+HELD:
        ri,re=next((i,e) for i,e in reads if e['case_id']==c);ti,te=next((i,e) for i,e in traversals if e['case_id']==c)
        require(re.get('bytes')==bycase[c]['counts']['bytes'] and re.get('sha256')==bycase[c]['counts']['sha256']
                and te.get('role')==bycase[c]['role'] and ri<ti,'Count read source/role/traversal differs')
        if c in HELD:require(ri>seals[0][0] and ti>seals[0][0],'Held RNA before all16 predictions/seal')
        else:require(ti<min(i for i,_ in starts),'Original fitting counts must precede inner fits')
    truth_events=named('HELD_TRUTH_SAVED')
    require(len(truth_events)==4 and {e.get('case_id') for _,e in truth_events}==set(HELD),'Four truth persistence events')
    for i,e in truth_events:
        require(i>next(j for j,x in traversals if x['case_id']==e['case_id']) and _pin(root,e.get('pin'))==root/'truth'/f"{e['case_id']}.npz",'Truth event pin/order')
    require(len(named('RESULT_SAVED'))==1 and named('RESULT_SAVED')[0][0]>max(i for i,_ in truth_events),'Result event after truths')
    if mode=='actual':
        _supervisor(read('supervisor_result.json'),cid,limits)
    return dict(schema='virtualst.native_psd.saved_verification.v003',status='PASS',mode=mode,card_id=cid,
                source_digest=card['source_digest'],checker_revision='v003_spectral_restarts_and_pre_step_transactions',models_verified=4,predictions_verified=16,truths_verified=4,
                saved_fit_reports_verified=36,source_reported_totals=source_totals,
                source_reported_by_engine=engine_totals,panels_verified=5,feature_caches_verified=8,
                original_inputs_opened=0,models_constructed=0,fits=0,
                scientific_confirmation=False,primary=aggregate['primary'],
                limitation=('Saved consistency only; constructed outputs are invented; no independent scientific confirmation.'
                            if mode=='constructed' else
                            'Saved consistency only; actual output and reported conduct are not independently observed; no independent scientific confirmation.'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    parser.add_argument('--mode',choices=('actual','constructed'),default='actual')
    parser.add_argument('--original-output-root')
    args=parser.parse_args()
    try:
        print(json.dumps(verify(args.output,mode=args.mode,original_output_root=args.original_output_root),sort_keys=True,allow_nan=False))
    except (ValueError,OSError,KeyError,TypeError,AttributeError,OverflowError,EOFError) as exc:
        print(json.dumps(dict(status='FAIL',error=str(exc)),sort_keys=True));return 1
    return 0


if __name__=='__main__':raise SystemExit(main())
