"""Bounded NEW H-only state, validated in full before any caller factory.

The plain deployment payload contains selected image tensors, checked new heads,
canonical codes, B-only basis and coefficients. Integrity hashes bind the actual
import closure; they are compatibility checks, not signatures or trainer resume.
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
    MAX_ARCHIVE_BYTES, MAX_ELEMENTS, MAX_HEADER_BYTES, MAX_MEMBERS,
    MAX_METADATA_BYTES, _CONVENTIONAL_ENCODER, _DTYPES, _array_spec, _hash,
    _integer, _json_domain, _keys, _plain_path, _read_arrays, _read_file,
    _sha, _unique_pairs,
)
from virtualst.native_relation_v002.persistence import _provenance as _base_provenance
from virtualst.native_envelope_v001.contracts import coefficient_array
from .contracts import (
    PREDICTOR_SCHEMA, CompiledJointState, FittedPreprocessing, NativeImageEncoder,
    JointOperatorConfig, OPERATOR_ID, canonical, checked_ids, source_pins,
    deadline_check,
)
from .basis import BasisState
from .model import (
    NativeJointOperatorModel, NativeJointOperatorPredictor,
    prediction_state_spec, prediction_identity_from_state,
    architecture_state_spec, envelope_identity_from_state,
)

SCHEMA=PREDICTOR_SCHEMA
_TOP_KEYS={'schema','architecture','predictor_architecture','architecture_sha256',
    'predictor_architecture_sha256','source_pins','preprocessing','adapt_late',
    'ancestry','compiled','base_prediction_identity','prediction_identity',
    'arrays','archive','identity'}
_PP_KEYS={'gene_ids','metadata','global_scale_squared','identity'}
_COMPILED_KEYS={'operator_ids','training_patient_ids','gene_ids','code_width',
    'model_identity','metadata','identity'}
_MEMBERS={'metadata.json','state.npz'}
_EXTRA_ARRAYS={'coefficients.npy','basis.mean.npy','basis.scale.npy','basis.anchors.npy'}
_FORBIDDEN={'operator_gram','calibration_gram','cross','beta','local_v','scenario_bank',
    'scenario_banks','deleted_codes','deleted_banks','calibration_cases','calibration_matrices',
    'calibration_counts','risks','risk_matrix','risk_matrices','state_dict','checkpoint','pickle'}


def _provenance(value,*,name='ancestry',allow_none=True,fitted_metadata=False):
    value=_base_provenance(value,name=name,allow_none=allow_none,fitted_metadata=fitted_metadata)
    pending=[value]
    while pending:
        item=pending.pop()
        if isinstance(item,dict):
            if any(key.casefold() in _FORBIDDEN for key in item):
                raise ValueError('Joint deployment metadata contains a fitting payload')
            pending.extend(item.values())
        elif isinstance(item,list):pending.extend(item)
    return value


def _read_json(path):
    raw=_read_file(path,MAX_METADATA_BYTES)
    try:
        value=json.loads(raw,object_pairs_hook=_unique_pairs,
            parse_constant=lambda _:(_ for _ in ()).throw(ValueError('Nonfinite JSON')))
    except (UnicodeError,RecursionError) as error:
        raise ValueError('Invalid bounded UTF-8 JSON') from error
    _json_domain(value)
    return value


def _expected(architecture,compiled,predictor_architecture):
    """Validate complete ordered axes and tensor inventory with no backbone."""
    head_spec=prediction_state_spec(architecture)
    encoder=architecture['encoder']
    _keys(encoder,set(_CONVENTIONAL_ENCODER)|{'embedding_dim','base_reference',
        'frozen_base_fingerprint','selected_state_spec','adapt_late'},'encoder architecture')
    for key,value in _CONVENTIONAL_ENCODER.items():
        if type(encoder[key]) is not type(value) or encoder[key]!=value:
            raise ValueError('Unsupported image prefix/output convention')
    _integer(encoder['embedding_dim'],1,8192,'embedding dimension')
    if type(encoder['adapt_late']) is not bool:raise ValueError('Explicit image adaptation flag required')
    _hash(encoder['frozen_base_fingerprint'],'frozen base')
    _provenance(encoder['base_reference'],name='base reference',allow_none=False)
    if not encoder['base_reference']:raise ValueError('Explicit base reference required')
    selected=encoder['selected_state_spec']
    if type(selected) is not dict or not selected or len(selected)>MAX_MEMBERS:
        raise ValueError('Explicit bounded selected image inventory required')
    expected={}
    for prefix,spec in (('head.',head_spec),('image.',selected)):
        for key,record in spec.items():
            if (type(key) is not str or not key or len(key)>110
                    or any(char not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.' for char in key)
                    or (prefix=='head.' and key.startswith('encoder.'))
                    or (prefix=='image.' and not NativeImageEncoder._selected(key))):
                raise ValueError('Undeclared prediction tensor name')
            expected[prefix+key+'.npy']=_array_spec(record,'prediction state')
    _keys(compiled,_COMPILED_KEYS,'compiled joint state')
    operators,patients,genes=(compiled[key] for key in ('operator_ids','training_patient_ids','gene_ids'))
    for name,axis in (('operators',operators),('patients',patients),('genes',genes)):
        if type(axis) is not list:raise ValueError('Ordered plain deployment axes required')
        if axis:checked_ids(axis,name)
    if not patients or not genes:raise ValueError('Nonempty B ancestry and native gene axis required')
    mode=architecture['config']['mode'];o,g=len(operators),len(genes)
    if operators!=([] if mode=='direct' else [OPERATOR_ID]):
        raise ValueError('One joint operator, separate from B ancestry, required')
    if (patients!=architecture['preprocessing_metadata'].get('training_patient_ids')
            or genes!=architecture['gene_ids']):
        raise ValueError('Compiled axes differ from actual fitted preprocessing ancestry')
    if mode!='direct' and len(patients)<2:raise ValueError('Joint induction requires at least two B patients')
    r=_integer(compiled['code_width'],1,4096,'code width')
    if r!=architecture['config']['code_width']:raise ValueError('Compiled code width mismatch')
    _hash(compiled['model_identity'],'compiled model');_hash(compiled['identity'],'compiled state')
    _provenance(compiled['metadata'],name='compiled metadata',allow_none=False,fitted_metadata=True)
    expected['compiled.codes.npy']=([o,g,r],'float64')
    expected['compiled.available.npy']=([o,g],'bool')
    extra={name+'.npy':_array_spec(record,'joint envelope prediction state')
           for name,record in architecture_state_spec(predictor_architecture).items()}
    if set(extra)!=_EXTRA_ARRAYS:raise ValueError('Exact four-array envelope inventory required')
    expected.update(extra)
    if (len(expected)>MAX_MEMBERS
            or sum(math.prod(shape) for shape,_ in expected.values())>MAX_ELEMENTS):
        raise ValueError('Deployment state exceeds bounded members/elements')
    return expected


def _bind_predictor(architecture,compiled,predictor):
    """Cross-bind the new envelope architecture to its actual base and B images."""
    basis=predictor['basis'];provenance=predictor['provenance']
    if (predictor['base_prediction_identity']!=compiled['model_identity']
            or predictor['canonical_identity']!=compiled['identity']
            or predictor['gene_ids']!=architecture['gene_ids']
            or predictor['operator_ids']!=compiled['operator_ids']
            or predictor['training_patient_ids']!=compiled['training_patient_ids']
            or predictor['input_recipe_id']!=architecture['input_recipe_id']
            or basis['dimension']!=3*architecture['config']['probe_width']
            or provenance['B_patient_ids']!=compiled['training_patient_ids']):
        raise ValueError('Joint predictor/base ordered axes or identities disagree')
    metadata=_provenance(basis['metadata'],name='B basis metadata',allow_none=False,fitted_metadata=True)
    fitted=architecture['preprocessing_metadata'].get('training_cases')
    images=metadata.get('B_images');fields={'case_id','patient_id','support_ids','image_sha256'}
    if (type(fitted) is not list or not fitted or type(images) is not list or not images
            or any(type(row) is not dict or not fields<=set(row) for row in fitted)
            or any(type(row) is not dict or set(row)!=fields for row in images)):
        raise ValueError('Complete B-image identity inventory required')
    actual={row['case_id']:{key:row[key] for key in fields} for row in fitted}
    declared={row['case_id']:row for row in images}
    if (len(actual)!=len(fitted) or len(declared)!=len(images) or actual!=declared
            or set(provenance['B_case_ids'])!=set(actual)):
        raise ValueError('B basis/provenance must match actual fitted images')
    if metadata.get('dictionary_identity')!=compiled['identity']:
        raise ValueError('B basis dictionary identity mismatch')


def _metadata(metadata):
    _json_domain(metadata);_keys(metadata,_TOP_KEYS,'joint deployment metadata')
    if metadata['schema']!=SCHEMA or type(metadata['adapt_late']) is not bool:
        raise ValueError('Unsupported NEW joint deployment schema/adaptation flag')
    _hash(metadata['identity'],'deployment')
    if metadata['identity']!=_sha(canonical({k:v for k,v in metadata.items() if k!='identity'})):
        raise ValueError('Deployment metadata identity mismatch')
    if metadata['source_pins']!=source_pins():raise ValueError('Actual source closure pins mismatch')
    architecture=metadata['architecture'];predictor=metadata['predictor_architecture']
    if (metadata['architecture_sha256']!=_sha(canonical(architecture))
            or metadata['predictor_architecture_sha256']!=_sha(canonical(predictor))):
        raise ValueError('Architecture identity mismatch')
    expected=_expected(architecture,metadata['compiled'],predictor)
    _bind_predictor(architecture,metadata['compiled'],predictor)
    if predictor['source_pins']!=metadata['source_pins']:raise ValueError('Predictor source binding mismatch')
    for name in ('base_prediction_identity','prediction_identity'):_hash(metadata[name],name)
    if metadata['base_prediction_identity']!=metadata['compiled']['model_identity']:
        raise ValueError('Compiled model identity mismatch')
    if architecture['encoder']['adapt_late']!=metadata['adapt_late']:
        raise ValueError('Image adaptation flags disagree')
    _provenance(metadata['ancestry'])
    pp=metadata['preprocessing'];_keys(pp,_PP_KEYS,'preprocessing')
    if (pp['gene_ids']!=architecture['gene_ids'] or pp['metadata']!=architecture['preprocessing_metadata']
            or pp['identity']!=architecture['preprocessing_identity']
            or pp['global_scale_squared']!=architecture['global_scale_squared']):
        raise ValueError('Preprocessing/architecture mismatch')
    _provenance(pp['metadata'],name='preprocessing metadata',allow_none=False,fitted_metadata=True)
    _hash(pp['identity'],'preprocessing')
    _keys(metadata['arrays'],expected,'array manifest');total=0
    for name,(shape,dtype) in expected.items():
        record=metadata['arrays'][name]
        _keys(record,{'shape','dtype','bytes','sha256','data_sha256'},'array record')
        if (type(record['shape']) is not list or any(type(x) is not int for x in record['shape'])
                or record['shape']!=shape or record['dtype']!=dtype):
            raise ValueError('Array manifest shape/dtype mismatch')
        size=_integer(record['bytes'],1,MAX_ARCHIVE_BYTES,'NPY bytes')
        data_size=math.prod(shape)*_DTYPES[dtype].itemsize
        if not data_size+10<=size<=data_size+MAX_HEADER_BYTES+12:
            raise ValueError('Array byte/header bounds mismatch')
        _hash(record['sha256'],'array');_hash(record['data_sha256'],'array data');total+=size
    _keys(metadata['archive'],{'name','bytes','sha256'},'archive')
    if (metadata['archive']['name']!='state.npz'
            or total>_integer(metadata['archive']['bytes'],1,MAX_ARCHIVE_BYTES,'archive bytes')):
        raise ValueError('Archive filename/size mismatch')
    _hash(metadata['archive']['sha256'],'archive')
    return expected


def _state(arrays,metadata):
    pp=metadata['preprocessing']
    preprocessing=FittedPreprocessing.from_state(pp['gene_ids'],
        {name:torch.from_numpy(arrays['head.'+name+'.npy']) for name in ('group_index','scales','initial_means')},
        global_scale_squared=pp['global_scale_squared'],metadata=pp['metadata'])
    if (not torch.equal(preprocessing.group_index,torch.arange(len(preprocessing.gene_ids),dtype=torch.int64))
            or preprocessing.identity!=pp['identity']):
        raise ValueError('Preprocessing payload/identity mismatch')
    record=metadata['compiled']
    compiled=CompiledJointState(record['operator_ids'],record['training_patient_ids'],record['gene_ids'],
        torch.from_numpy(arrays['compiled.codes.npy']),torch.from_numpy(arrays['compiled.available.npy']),
        record['model_identity'],record['metadata'])
    heads={name[5:-4]:torch.from_numpy(value) for name,value in arrays.items() if name.startswith('head.')}
    image={name[6:-4]:torch.from_numpy(value) for name,value in arrays.items() if name.startswith('image.')}
    if (prediction_identity_from_state(metadata['architecture'],heads,image)!=compiled.model_identity
            or compiled.identity!=record['identity']):
        raise ValueError('Canonical code/head/image binding mismatch')
    predictor=metadata['predictor_architecture'];basis_record=predictor['basis']
    basis=BasisState(arrays['basis.mean.npy'],arrays['basis.scale.npy'],arrays['basis.anchors.npy'],basis_record['metadata'])
    if (basis.identity!=basis_record['identity'] or basis.K!=basis_record['K']
            or basis.dimension!=basis_record['dimension']):
        raise ValueError('B basis payload/identity mismatch')
    coefficients=coefficient_array(arrays['coefficients.npy'],basis.K,len(compiled.operator_ids),len(compiled.gene_ids),strict=True)
    if predictor['provenance']['mode']!='REFERENCE_ENVELOPE' and np.any(coefficients):
        raise ValueError('Declared direct modes require structural zero coefficients')
    if envelope_identity_from_state(predictor,coefficients,basis)!=metadata['prediction_identity']:
        raise ValueError('Joint predictor payload identity mismatch')
    return preprocessing,compiled,basis,coefficients


def _preflight(directory):
    destination=_plain_path(directory,directory=True)
    if set(item.name for item in destination.iterdir())!=_MEMBERS:
        raise ValueError('Deployment directory requires exactly metadata.json and state.npz')
    metadata=_read_json(destination/'metadata.json');expected=_metadata(metadata)
    payload=_read_file(destination/'state.npz',MAX_ARCHIVE_BYTES)
    if len(payload)!=metadata['archive']['bytes'] or _sha(payload)!=metadata['archive']['sha256']:
        raise ValueError('Archive byte/hash identity mismatch')
    arrays=_read_arrays(payload,metadata,expected)
    state=_state(arrays,metadata)
    return destination,metadata,arrays,state


def mark_export_failure(directory,error,*,phase='exclusive_export'):
    """Invalidate even a completed export if the enclosing total deadline fails."""
    try:
        destination=_plain_path(directory,directory=True)
        if not destination.is_dir():return
        failure=canonical(dict(schema='virtualst.native_joint_operator.export_failure.v001',
            phase=phase,error_type=type(error).__name__,complete_predictor=False))
        with (destination/'failure.json').open('xb') as handle:handle.write(failure)
    except (OSError,ValueError):pass


def save_h_only(model,directory,*,ancestry=None,deadline=math.inf):
    """Write exclusive NEW state; failed or interrupted output stays unloadable."""
    if (type(model) is not NativeJointOperatorPredictor
            or type(model.base_model) is not NativeJointOperatorModel
            or type(model.base_model.encoder) is not NativeImageEncoder):
        raise TypeError('Exact NEW joint predictor/model/encoder required')
    deadline_check(deadline)
    base=model.base_model;compiled=base.compiled_state;pp=base.preprocessing
    if type(compiled) is not CompiledJointState:raise ValueError('Installed canonical joint codes required')
    architecture=base.architecture();predictor=model.architecture();basis=model.basis
    prediction_identity=model.prediction_identity();sources=source_pins()
    metadata=dict(schema=SCHEMA,architecture=architecture,predictor_architecture=predictor,
        architecture_sha256=_sha(canonical(architecture)),predictor_architecture_sha256=_sha(canonical(predictor)),
        source_pins=sources,preprocessing=dict(gene_ids=list(pp.gene_ids),metadata=pp.metadata,
            global_scale_squared=pp.global_scale_squared,identity=pp.identity),adapt_late=base.encoder.adapt_late,
        ancestry=_provenance(ancestry),compiled=dict(operator_ids=list(compiled.operator_ids),
            training_patient_ids=list(compiled.training_patient_ids),gene_ids=list(compiled.gene_ids),
            code_width=compiled.codes.shape[2],model_identity=compiled.model_identity,
            metadata=compiled.metadata,identity=compiled.identity),
        base_prediction_identity=compiled.model_identity,prediction_identity=prediction_identity,arrays={},archive={})
    expected=_expected(architecture,metadata['compiled'],predictor)
    state={'head.'+name+'.npy':value.detach().cpu().contiguous().clone().numpy()
        for name,value in base.state_dict().items() if not name.startswith('encoder.')}
    state.update({'image.'+name+'.npy':value.detach().cpu().contiguous().clone().numpy()
        for name,value in base.encoder.selected_state_dict().items()})
    state.update({'compiled.codes.npy':compiled.codes.numpy(),'compiled.available.npy':compiled.available.numpy(),
        'coefficients.npy':model.coefficients,'basis.mean.npy':basis.mean,'basis.scale.npy':basis.scale,'basis.anchors.npy':basis.anchors})
    if set(state)!=set(expected):raise ValueError('Missing or undeclared prediction tensor state')
    if sum(value.nbytes+MAX_HEADER_BYTES+256 for value in state.values())>MAX_ARCHIVE_BYTES:
        raise ValueError('Deployment arrays exceed archive bound')
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_STORED,allowZip64=False) as archive:
        for name in sorted(state):
            deadline_check(deadline);value=state[name];shape,dtype=expected[name]
            if (type(value) is not np.ndarray or list(value.shape)!=shape
                    or value.dtype!=_DTYPES[dtype] or not np.isfinite(value).all()):
                raise ValueError('Finite declared plain prediction array required')
            value=np.array(value,order='C',copy=True);state[name]=value
            buffer=io.BytesIO();np.lib.format.write_array(buffer,value,version=(1,0),allow_pickle=False)
            raw=buffer.getvalue();metadata['arrays'][name]=dict(shape=shape,dtype=dtype,bytes=len(raw),
                sha256=_sha(raw),data_sha256=_sha(value.tobytes(order='C')))
            archive.writestr(name,raw)
    payload=stream.getvalue();metadata['archive']=dict(name='state.npz',bytes=len(payload),sha256=_sha(payload))
    metadata['identity']=_sha(canonical(metadata));_metadata(metadata);_state(state,metadata)
    if (base.architecture()!=architecture or model.architecture()!=predictor
            or base.compiled_state.identity!=compiled.identity or model.prediction_identity()!=prediction_identity):
        raise ValueError('Joint predictor changed during export preparation')
    encoded=canonical(metadata)
    if len(encoded)>MAX_METADATA_BYTES or len(payload)>MAX_ARCHIVE_BYTES:raise ValueError('Encoded deployment bound exceeded')
    deadline_check(deadline);destination=_plain_path(directory,directory=True);destination.mkdir(exist_ok=False)
    try:
        with (destination/'state.npz').open('xb') as handle:handle.write(payload)
        deadline_check(deadline)
        with (destination/'metadata.json').open('xb') as handle:handle.write(encoded)
        deadline_check(deadline)
    except Exception as error:
        mark_export_failure(destination,error);raise
    return metadata


def load_h_only(directory,*,backbone_factory,device='cpu'):
    """Fully check sources, numeric state and all axes before caller construction."""
    destination,metadata,arrays,state=_preflight(directory)
    if not callable(backbone_factory):raise TypeError('Explicit caller backbone factory required')
    target=torch.device(device)
    if target.type not in ('cpu','cuda'):raise ValueError('CPU or CUDA deployment required')
    preprocessing,compiled,basis,coefficients=state
    architecture=metadata['architecture'];declared=architecture['encoder']
    # Recheck bytes and closure at the factory boundary, after all pure checks.
    _,current,_,_=_preflight(destination)
    if current!=metadata:raise ValueError('Deployment state changed before factory')
    backbone=backbone_factory(json.loads(canonical(declared['base_reference'])))
    encoder=NativeImageEncoder(backbone,base_reference=declared['base_reference'],
        adapt_late=metadata['adapt_late'],device=target)
    if encoder.architecture()!=declared:raise ValueError('Caller base/frozen prefix/selected image mismatch')
    encoder.load_selected_state_dict({name[6:-4]:torch.from_numpy(value)
        for name,value in arrays.items() if name.startswith('image.')})
    base=NativeJointOperatorModel(encoder,preprocessing,config=JointOperatorConfig(**architecture['config']))
    current={name:value for name,value in base.state_dict().items() if not name.startswith('encoder.')}
    heads={name[5:-4]:torch.from_numpy(value).to(target) for name,value in arrays.items() if name.startswith('head.')}
    if set(current)!=set(heads):raise ValueError('Constructed head differs from pure validated inventory')
    for name,value in current.items():
        other=heads[name]
        if value.shape!=other.shape or value.dtype!=other.dtype or value.device!=other.device:
            raise ValueError('Constructed head differs from validated shape/dtype/device')
    # Preserve frozen prefix versions. Never write a whole-model state_dict.
    with torch.no_grad():
        for name in sorted(current):current[name].copy_(heads[name])
    if base.architecture()!=architecture or base.prediction_identity()!=compiled.model_identity:
        raise ValueError('Restored head/image identity mismatch')
    base.install_codes(compiled);base.eval()
    model=NativeJointOperatorPredictor(base,basis,coefficients,provenance=metadata['predictor_architecture']['provenance'])
    if model.architecture()!=metadata['predictor_architecture'] or model.prediction_identity()!=metadata['prediction_identity']:
        raise ValueError('Restored joint predictor identity mismatch')
    return model,metadata
