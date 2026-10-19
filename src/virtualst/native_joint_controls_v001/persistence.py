"""NEW kind-specific explanation state, fully checked before backbone factory.

Regression beta and independent fixed-read codes are lawful parameters of this
control schema. Neither payload impersonates a compiled JCO prediction artifact.
Only selected image tensors and the checked uncompiled base head are restored.
"""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np
import torch

from virtualst.native_query_v001.persistence import (
    MAX_ARCHIVE_BYTES,MAX_ELEMENTS,MAX_HEADER_BYTES,MAX_MEMBERS,MAX_METADATA_BYTES,
    _CONVENTIONAL_ENCODER,_DTYPES,_array_spec,_hash,_integer,_json_domain,_keys,
    _plain_path,_read_arrays,_read_file,_sha,_unique_pairs,
)
from virtualst.native_joint_operator_v001.model import (
    NativeJointOperatorModel,prediction_state_spec,prediction_identity_from_state,
    canonical_flags_check,
)
from virtualst.native_joint_operator_v001.basis import BasisState
from virtualst.native_joint_operator_v001.persistence import _provenance
from virtualst.native_envelope_v001.contracts import coefficient_array
from .contracts import (
    PREDICTOR_SCHEMA,JointOperatorConfig,FittedPreprocessing,NativeImageEncoder,
    canonical,checked_ids,checked_kind,source_pins,deadline_check,
)
from .controls import (
    ControlDictionary,NativeExplanationPredictor,dictionary_state_spec,
    dictionary_identity_from_state,predictor_state_spec,predictor_identity_from_state,
)

SCHEMA=PREDICTOR_SCHEMA
_TOP_KEYS={'schema','kind','dictionary_architecture','predictor_architecture',
    'dictionary_architecture_sha256','predictor_architecture_sha256','source_pins',
    'preprocessing','adapt_late','ancestry','dictionary_identity','base_prediction_identity',
    'prediction_identity','arrays','archive','identity'}
_PP_KEYS={'gene_ids','metadata','global_scale_squared','identity'}
_DICTIONARY_KEYS={'schema','kind','base_architecture','base_prediction_identity',
    'gene_ids','operator_ids','training_patient_ids','provenance','auxiliary','source_pins'}
_PREDICTOR_KEYS={'schema','kind','dictionary_architecture','dictionary_identity',
    'gene_ids','operator_ids','basis','coefficients','provenance','source_pins'}
_MEMBERS={'metadata.json','state.npz'}
_PREDICTION_ARRAYS={'coefficients.npy','basis.mean.npy','basis.scale.npy','basis.anchors.npy'}


def _read_json(path):
    raw=_read_file(path,MAX_METADATA_BYTES)
    try:
        value=json.loads(raw,object_pairs_hook=_unique_pairs,
            parse_constant=lambda _:(_ for _ in ()).throw(ValueError('Nonfinite JSON')))
    except (UnicodeError,RecursionError) as error:
        raise ValueError('Invalid bounded UTF-8 JSON') from error
    _json_domain(value);return value


def _expected(dictionary,predictor):
    """Pure exact kind, base head/image and own auxiliary/predictor inventories."""
    _keys(dictionary,_DICTIONARY_KEYS,'control dictionary architecture')
    _keys(predictor,_PREDICTOR_KEYS,'control predictor architecture')
    # Validate the own schemas before indexing nested base/auxiliary state. These
    # pure contracts accept no JCO compiled state and construct no image model.
    auxiliary_spec=dictionary_state_spec(dictionary)
    predictor_spec=predictor_state_spec(predictor)
    kind=checked_kind(dictionary['kind']);architecture=dictionary['base_architecture']
    checked_kind(kind,JointOperatorConfig(**architecture['config']))
    head_spec=prediction_state_spec(architecture);encoder=architecture['encoder']
    _keys(encoder,set(_CONVENTIONAL_ENCODER)|{'embedding_dim','base_reference',
        'frozen_base_fingerprint','selected_state_spec','adapt_late'},'encoder architecture')
    for key,value in _CONVENTIONAL_ENCODER.items():
        if type(encoder[key]) is not type(value) or encoder[key]!=value:
            raise ValueError('Unsupported frozen image prefix/output convention')
    _integer(encoder['embedding_dim'],1,8192,'embedding dimension')
    if type(encoder['adapt_late']) is not bool:raise ValueError('Explicit adaptation flag required')
    _hash(encoder['frozen_base_fingerprint'],'frozen base')
    _provenance(encoder['base_reference'],name='base reference',allow_none=False)
    if not encoder['base_reference']:raise ValueError('Explicit base reference required')
    selected=encoder['selected_state_spec']
    if type(selected) is not dict or not selected or len(selected)>MAX_MEMBERS:
        raise ValueError('Exact bounded selected image inventory required')
    expected={}
    for prefix,spec in (('head.',head_spec),('image.',selected)):
        for key,record in spec.items():
            if (type(key) is not str or not key or len(key)>110
                    or any(char not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.' for char in key)
                    or (prefix=='head.' and key.startswith('encoder.'))
                    or (prefix=='image.' and not NativeImageEncoder._selected(key))):
                raise ValueError('Undeclared prediction tensor name')
            expected[prefix+key+'.npy']=_array_spec(record,'base prediction state')
    auxiliary={name:_array_spec(record,'control auxiliary')
               for name,record in auxiliary_spec.items()}
    name='beta' if kind=='joint_regression' else 'fixed_codes'
    if set(auxiliary)!={name}:raise ValueError('Exactly one declared kind-specific parameter required')
    expected.update({'dictionary.'+key+'.npy':value for key,value in auxiliary.items()})
    extra={name+'.npy':_array_spec(record,'control predictor state')
           for name,record in predictor_spec.items()}
    if set(extra)!=_PREDICTION_ARRAYS:raise ValueError('Exact basis and coefficient arrays required')
    expected.update(extra)
    if (len(expected)>MAX_MEMBERS
            or sum(math.prod(shape) for shape,_ in expected.values())>MAX_ELEMENTS):
        raise ValueError('Deployment array inventory exceeds member/element bounds')
    return expected


def _bind(dictionary,predictor,dictionary_identity):
    """Cross-bind actual fitted B/F population, H basis and panel-rule ancestry."""
    architecture=dictionary['base_architecture'];kind=dictionary['kind']
    genes=architecture['gene_ids'];pp=architecture['preprocessing_metadata']
    if (dictionary['gene_ids']!=genes or dictionary['training_patient_ids']!=pp.get('training_patient_ids')
            or predictor['kind']!=kind or predictor['gene_ids']!=genes
            or predictor['operator_ids']!=dictionary['operator_ids']
            or predictor['dictionary_architecture']!=dictionary
            or predictor['dictionary_identity']!=dictionary_identity):
        raise ValueError('Control dictionary/predictor/base axes or state binding disagree')
    provenance=dictionary['provenance'];p=predictor['provenance']
    records=pp.get('training_cases');fields={'case_id','patient_id','support_ids','image_sha256'}
    if type(records) is not list or not records or any(type(row) is not dict or not fields<=set(row) for row in records):
        raise ValueError('Exact actual fitted B/F image identities required')
    actual={row['case_id']:{key:row[key] for key in fields} for row in records}
    if (len(actual)!=len(records) or set(provenance['training_case_ids'])!=set(actual)
            or provenance['training_patient_ids']!=pp['training_patient_ids']
            or provenance['preprocessing_identity']!=architecture['preprocessing_identity']):
        raise ValueError('Control fitted population/provenance differs from actual preprocessing')
    basis=predictor['basis'];metadata=_provenance(basis['metadata'],name='basis metadata',allow_none=False,fitted_metadata=True)
    images=metadata.get('B_images')
    if (type(images) is not list or not images or any(type(row) is not dict or set(row)!=fields for row in images)):
        raise ValueError('Complete fitted H basis image identities required')
    declared={row['case_id']:row for row in images}
    if (len(declared)!=len(images) or declared!=actual or basis['dimension']!=3*architecture['config']['probe_width']
            or metadata.get('model_identity')!=dictionary['base_prediction_identity']
            or metadata.get('dictionary_identity')!=dictionary_identity):
        raise ValueError('Control basis differs from its actual frozen B/F image population')
    if set(p['panel_gene_ids'])!=set(genes):raise ValueError('Common declared evaluation panel changed')
    if kind=='joint_regression':
        if (provenance['fitting_population']!='B' or p['B_patient_ids']!=dictionary['training_patient_ids']
                or set(p['B_case_ids'])!=set(actual)
                or set(p['F_patient_ids'])!=set(p['B_patient_ids'])|set(p['C_patient_ids'])
                or set(p['F_case_ids'])!=set(p['B_case_ids'])|set(p['C_case_ids'])):
            raise ValueError('Regression B/C/F ancestry is inconsistent')
    elif (provenance['fitting_population']!='F' or p['F_patient_ids']!=dictionary['training_patient_ids']
            or set(p['F_case_ids'])!=set(actual) or p['C_patient_ids'] or p['C_case_ids']):
        raise ValueError('Fixed-read control must fit full F with no C calibration')


def _metadata(metadata):
    _json_domain(metadata);_keys(metadata,_TOP_KEYS,'control deployment metadata')
    kind=checked_kind(metadata['kind'])
    if metadata['schema']!=SCHEMA or type(metadata['adapt_late']) is not bool:
        raise ValueError('Unsupported NEW control schema/adaptation flag')
    _hash(metadata['identity'],'deployment')
    if metadata['identity']!=_sha(canonical({key:value for key,value in metadata.items() if key!='identity'})):
        raise ValueError('Deployment metadata identity mismatch')
    if metadata['source_pins']!=source_pins():raise ValueError('Actual control source closure mismatch')
    dictionary=metadata['dictionary_architecture'];predictor=metadata['predictor_architecture']
    if (metadata['dictionary_architecture_sha256']!=_sha(canonical(dictionary))
            or metadata['predictor_architecture_sha256']!=_sha(canonical(predictor))):
        raise ValueError('Control architecture hash mismatch')
    expected=_expected(dictionary,predictor)
    if (dictionary['kind']!=kind or dictionary['source_pins']!=metadata['source_pins']
            or predictor['source_pins']!=metadata['source_pins']):
        raise ValueError('Control kind/source bindings disagree')
    for name in ('dictionary_identity','base_prediction_identity','prediction_identity'):_hash(metadata[name],name)
    if dictionary['base_prediction_identity']!=metadata['base_prediction_identity']:
        raise ValueError('Control base prediction identity mismatch')
    _bind(dictionary,predictor,metadata['dictionary_identity'])
    architecture=dictionary['base_architecture'];pp=metadata['preprocessing']
    _keys(pp,_PP_KEYS,'preprocessing')
    if (pp['gene_ids']!=architecture['gene_ids'] or pp['metadata']!=architecture['preprocessing_metadata']
            or pp['identity']!=architecture['preprocessing_identity']
            or pp['global_scale_squared']!=architecture['global_scale_squared']
            or architecture['encoder']['adapt_late']!=metadata['adapt_late']):
        raise ValueError('Preprocessing/adaptation and architecture disagree')
    _hash(pp['identity'],'preprocessing')
    _provenance(pp['metadata'],name='preprocessing metadata',allow_none=False,fitted_metadata=True)
    _provenance(dictionary['provenance'],name='dictionary provenance',allow_none=False,fitted_metadata=True)
    _provenance(predictor['provenance'],name='predictor provenance',allow_none=False,fitted_metadata=True)
    _provenance(metadata['ancestry'])
    _keys(metadata['arrays'],expected,'control array manifest');total=0
    for name,(shape,dtype) in expected.items():
        record=metadata['arrays'][name]
        _keys(record,{'shape','dtype','bytes','sha256','data_sha256'},'array record')
        if (type(record['shape']) is not list or any(type(x) is not int for x in record['shape'])
                or record['shape']!=shape or record['dtype']!=dtype):
            raise ValueError('Control array manifest shape/dtype mismatch')
        size=_integer(record['bytes'],1,MAX_ARCHIVE_BYTES,'NPY bytes')
        data_size=math.prod(shape)*_DTYPES[dtype].itemsize
        if not data_size+10<=size<=data_size+MAX_HEADER_BYTES+12:
            raise ValueError('Array byte/header bounds mismatch')
        _hash(record['sha256'],'array');_hash(record['data_sha256'],'array data');total+=size
    _keys(metadata['archive'],{'name','bytes','sha256'},'archive')
    if (metadata['archive']['name']!='state.npz'
            or total>_integer(metadata['archive']['bytes'],1,MAX_ARCHIVE_BYTES,'archive bytes')):
        raise ValueError('Control archive filename/member size mismatch')
    _hash(metadata['archive']['sha256'],'archive');return expected


def _state(arrays,metadata):
    dictionary=metadata['dictionary_architecture'];architecture=dictionary['base_architecture'];pp=metadata['preprocessing']
    preprocessing=FittedPreprocessing.from_state(pp['gene_ids'],
        {name:torch.from_numpy(arrays['head.'+name+'.npy']) for name in ('group_index','scales','initial_means')},
        global_scale_squared=pp['global_scale_squared'],metadata=pp['metadata'])
    if (not torch.equal(preprocessing.group_index,torch.arange(len(pp['gene_ids']),dtype=torch.int64))
            or preprocessing.identity!=pp['identity']):
        raise ValueError('Control fitted preprocessing payload mismatch')
    heads={name[5:-4]:torch.from_numpy(value) for name,value in arrays.items() if name.startswith('head.')}
    image={name[6:-4]:torch.from_numpy(value) for name,value in arrays.items() if name.startswith('image.')}
    if prediction_identity_from_state(architecture,heads,image)!=metadata['base_prediction_identity']:
        raise ValueError('Control base head/image binding mismatch')
    kind=metadata['kind'];name='beta' if kind=='joint_regression' else 'fixed_codes'
    auxiliary=arrays['dictionary.'+name+'.npy']
    if dictionary_identity_from_state(dictionary,auxiliary)!=metadata['dictionary_identity']:
        raise ValueError('Kind-specific fitted parameter identity mismatch')
    predictor=metadata['predictor_architecture'];record=predictor['basis']
    basis=BasisState(arrays['basis.mean.npy'],arrays['basis.scale.npy'],arrays['basis.anchors.npy'],record['metadata'])
    if basis.identity!=record['identity'] or basis.K!=record['K'] or basis.dimension!=record['dimension']:
        raise ValueError('Control fitted basis payload mismatch')
    coefficients=coefficient_array(arrays['coefficients.npy'],basis.K,1,len(pp['gene_ids']),strict=True)
    mode=predictor['provenance']['mode']
    if kind=='fixed_extra_read':
        if (mode!='FULL_F_FIXED_EXTRA_READ' or basis.K!=1
                or basis.metadata['requested_anchors']!=1 or np.any(basis.mean)
                or np.any(basis.scale!=1) or np.any(basis.anchors)
                or not np.all(coefficients==1)):
            raise ValueError('Full-F fixed-read prediction requires canonical constant K1 and complete branch coefficient one')
    elif mode=='DIRECT_NO_CALIBRATION_MODE' and np.any(coefficients):
        raise ValueError('Explicit no-calibration regression requires structural zero coefficients')
    if predictor_identity_from_state(predictor,basis,coefficients)!=metadata['prediction_identity']:
        raise ValueError('Control predictor state identity mismatch')
    return preprocessing,auxiliary,basis,coefficients


def _preflight(directory):
    destination=_plain_path(directory,directory=True)
    if set(path.name for path in destination.iterdir())!=_MEMBERS:
        raise ValueError('Control deployment requires exactly metadata.json and state.npz')
    metadata=_read_json(destination/'metadata.json');expected=_metadata(metadata)
    payload=_read_file(destination/'state.npz',MAX_ARCHIVE_BYTES)
    if len(payload)!=metadata['archive']['bytes'] or _sha(payload)!=metadata['archive']['sha256']:
        raise ValueError('Control archive byte/hash mismatch')
    arrays=_read_arrays(payload,metadata,expected)
    return destination,metadata,arrays,_state(arrays,metadata)


def mark_export_failure(directory,error,*,phase='exclusive_control_export'):
    try:
        destination=_plain_path(directory,directory=True)
        if not destination.is_dir():return
        raw=canonical(dict(schema='virtualst.native_joint_controls.export_failure.v001',
            phase=phase,error_type=type(error).__name__,complete_predictor=False))
        with (destination/'failure.json').open('xb') as handle:handle.write(raw)
    except (OSError,ValueError):pass


def save_h_only(model,directory,*,ancestry=None,deadline=math.inf):
    """Exclusive kind-specific artifact; no raw training or JCO compiled state."""
    if type(model) is not NativeExplanationPredictor:raise TypeError('Exact NEW explanation predictor required')
    dictionary=model.dictionary;base=dictionary.base_model
    if (type(dictionary) is not ControlDictionary or type(base) is not NativeJointOperatorModel
            or type(base.encoder) is not NativeImageEncoder or base._compiled_state is not None):
        raise TypeError('Exact own dictionary and UNCOMPILED image/head base required')
    canonical_flags_check(base);deadline_check(deadline)
    dictionary_arch=dictionary.architecture();predictor_arch=model.architecture();pp=base.preprocessing;basis=model.basis
    prediction_identity=model.prediction_identity();dictionary_identity=dictionary.identity
    metadata=dict(schema=SCHEMA,kind=dictionary.kind,dictionary_architecture=dictionary_arch,
        predictor_architecture=predictor_arch,dictionary_architecture_sha256=_sha(canonical(dictionary_arch)),
        predictor_architecture_sha256=_sha(canonical(predictor_arch)),source_pins=source_pins(),
        preprocessing=dict(gene_ids=list(pp.gene_ids),metadata=pp.metadata,global_scale_squared=pp.global_scale_squared,identity=pp.identity),
        adapt_late=base.encoder.adapt_late,ancestry=_provenance(ancestry),dictionary_identity=dictionary_identity,
        base_prediction_identity=base.prediction_identity(),prediction_identity=prediction_identity,arrays={},archive={})
    expected=_expected(dictionary_arch,predictor_arch)
    arrays={'head.'+name+'.npy':value.detach().cpu().contiguous().clone().numpy()
        for name,value in base.state_dict().items() if not name.startswith('encoder.')}
    arrays.update({'image.'+name+'.npy':value.detach().cpu().contiguous().clone().numpy()
        for name,value in base.encoder.selected_state_dict().items()})
    auxiliary_name='beta' if dictionary.kind=='joint_regression' else 'fixed_codes'
    arrays['dictionary.'+auxiliary_name+'.npy']=dictionary.payload
    arrays.update({'coefficients.npy':model.coefficients,'basis.mean.npy':basis.mean,
        'basis.scale.npy':basis.scale,'basis.anchors.npy':basis.anchors})
    if set(arrays)!=set(expected):raise ValueError('Missing or undeclared control prediction array')
    if sum(value.nbytes+MAX_HEADER_BYTES+256 for value in arrays.values())>MAX_ARCHIVE_BYTES:
        raise ValueError('Control arrays exceed archive byte bound')
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_STORED,allowZip64=False) as archive:
        for name in sorted(arrays):
            deadline_check(deadline);value=arrays[name];shape,dtype=expected[name]
            if (type(value) is not np.ndarray or list(value.shape)!=shape or value.dtype!=_DTYPES[dtype]
                    or not np.isfinite(value).all()):raise ValueError('Finite declared plain control array required')
            value=np.array(value,order='C',copy=True);arrays[name]=value;buffer=io.BytesIO()
            np.lib.format.write_array(buffer,value,version=(1,0),allow_pickle=False);raw=buffer.getvalue()
            metadata['arrays'][name]=dict(shape=shape,dtype=dtype,bytes=len(raw),sha256=_sha(raw),
                data_sha256=_sha(value.tobytes(order='C')));archive.writestr(name,raw)
    payload=stream.getvalue();metadata['archive']=dict(name='state.npz',bytes=len(payload),sha256=_sha(payload))
    metadata['identity']=_sha(canonical(metadata));_metadata(metadata);_state(arrays,metadata)
    if (dictionary.architecture()!=dictionary_arch or dictionary.identity!=dictionary_identity
            or model.architecture()!=predictor_arch or model.prediction_identity()!=prediction_identity
            or base._compiled_state is not None):
        raise ValueError('Control prediction state changed during export preparation')
    encoded=canonical(metadata)
    if len(encoded)>MAX_METADATA_BYTES or len(payload)>MAX_ARCHIVE_BYTES:raise ValueError('Encoded control state exceeds bound')
    deadline_check(deadline);destination=_plain_path(directory,directory=True);destination.mkdir(exist_ok=False)
    try:
        with (destination/'state.npz').open('xb') as handle:handle.write(payload)
        deadline_check(deadline)
        with (destination/'metadata.json').open('xb') as handle:handle.write(encoded)
        deadline_check(deadline)
    except Exception as error:mark_export_failure(destination,error);raise
    return metadata


def load_h_only(directory,*,backbone_factory,device='cpu'):
    """Validate the entire own schema/state before constructing the caller base."""
    destination,metadata,arrays,state=_preflight(directory)
    if not callable(backbone_factory):raise TypeError('Explicit caller backbone factory required')
    target=torch.device(device)
    if target.type not in ('cpu','cuda'):raise ValueError('CPU or CUDA deployment required')
    _,current,_,_=_preflight(destination)
    if current!=metadata:raise ValueError('Control state changed before factory')
    preprocessing,auxiliary,basis,coefficients=state
    architecture=metadata['dictionary_architecture']['base_architecture'];declared=architecture['encoder']
    backbone=backbone_factory(json.loads(canonical(declared['base_reference'])))
    encoder=NativeImageEncoder(backbone,base_reference=declared['base_reference'],adapt_late=metadata['adapt_late'],device=target)
    if encoder.architecture()!=declared:raise ValueError('Caller frozen base/prefix/selected image architecture mismatch')
    encoder.load_selected_state_dict({name[6:-4]:torch.from_numpy(value) for name,value in arrays.items() if name.startswith('image.')})
    base=NativeJointOperatorModel(encoder,preprocessing,config=JointOperatorConfig(**architecture['config']))
    current={name:value for name,value in base.state_dict().items() if not name.startswith('encoder.')}
    heads={name[5:-4]:torch.from_numpy(value).to(target) for name,value in arrays.items() if name.startswith('head.')}
    if set(heads)!=set(current):raise ValueError('Constructed head differs from pure validated inventory')
    for name,value in current.items():
        other=heads[name]
        if value.shape!=other.shape or value.dtype!=other.dtype or value.device!=other.device:
            raise ValueError('Constructed head differs from validated shape/dtype/device')
    with torch.no_grad():
        for name in sorted(current):current[name].copy_(heads[name])
    canonical_flags_check(base)
    if (base._compiled_state is not None or base.architecture()!=architecture
            or base.prediction_identity()!=metadata['base_prediction_identity']):
        raise ValueError('Restored uncompiled control base identity mismatch')
    base.eval();kind=metadata['kind'];kwargs={'beta':auxiliary} if kind=='joint_regression' else {'fixed_codes':auxiliary}
    dictionary=ControlDictionary(base,kind=kind,provenance=metadata['dictionary_architecture']['provenance'],**kwargs)
    model=NativeExplanationPredictor(dictionary,basis,coefficients,provenance=metadata['predictor_architecture']['provenance'])
    if (dictionary.identity!=metadata['dictionary_identity'] or dictionary.architecture()!=metadata['dictionary_architecture']
            or model.prediction_identity()!=metadata['prediction_identity'] or model.architecture()!=metadata['predictor_architecture']):
        raise ValueError('Restored own control dictionary/predictor identity mismatch')
    return model,metadata
