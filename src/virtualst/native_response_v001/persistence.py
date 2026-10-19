"""Source-bound bounded numeric H-only state; all validation precedes factories.

The archive contains only the selected adaptive/reference image tails and owned
fitted prediction state. Frozen base parameters, raw targets, teachers, optimizer
state, query images and caches are never exported. Hashes establish compatibility
and integrity, and are not an authenticity signature.
"""
from __future__ import annotations

import io
import json
import math
import os
import zipfile

import numpy as np
import torch

from virtualst.native_query_v001.persistence import (
    MAX_ARCHIVE_BYTES, MAX_ELEMENTS, MAX_HEADER_BYTES, MAX_MEMBERS,
    MAX_METADATA_BYTES, _CONVENTIONAL_ENCODER, _DTYPES, _array_spec, _hash,
    _integer, _json_domain, _keys, _plain_path, _read_arrays, _read_file,
    _sha, _unique_pairs)

from .contracts import (NativeImageEncoder, ResponseConfig, canonical,
    deadline_check, identity, plain, source_pins)
from .model import (NativeResponseModel, prediction_identity_from_state,
    prediction_state_spec)
from .preprocessing import ResponsePreparation


SCHEMA='virtualst.native_response.h_only.v001'
FAILURE_NAME='UNLOADABLE_FAILURE.json'
_FILES={'metadata.json','state.npz'}
_TOP_KEYS={'schema','architecture','architecture_sha256','source_pins','preparation',
    'prediction_identity','arrays','archive','identity'}
_FORBIDDEN={'teacher','teachers','targets','raw_targets','raw_counts','target_counts',
    'optimizer','optimizers','training_state','local_views','context_views',
    'prefix_cache','cache','caches','rng_state','random_state','generator'}


def _payload_domain(value):
    _json_domain(value)
    pending=[value]
    while pending:
        item=pending.pop()
        if type(item) is dict:
            if any(name.casefold() in _FORBIDDEN for name in item):
                raise ValueError('H-only metadata contains a forbidden fitting/cache payload')
            for name,child in item.items():
                if name=='image_sha256':
                    # Native fitted ancestry records hashes under the original
                    # image-field names. These exact digests carry no pixels.
                    _keys(child,{'local_views','context_views','native_weights','token_positions','geometry'},
                        'fitted input image hashes')
                    for digest in child.values():_hash(digest,'fitted image input')
                else:pending.append(child)
        elif type(item) is list:pending.extend(item)


def _encoder(architecture):
    _keys(architecture,set(_CONVENTIONAL_ENCODER)|{'embedding_dim','base_reference',
        'frozen_base_fingerprint','selected_state_spec','adapt_late'},'image architecture')
    for name,value in _CONVENTIONAL_ENCODER.items():
        if type(architecture[name]) is not type(value) or architecture[name]!=value:
            raise ValueError('Unsupported image convention: '+name)
    _integer(architecture['embedding_dim'],1,8192,'image embedding dimension')
    _hash(architecture['frozen_base_fingerprint'],'immutable image base')
    if (type(architecture['base_reference']) is not dict or not architecture['base_reference']
            or type(architecture['adapt_late']) is not bool):
        raise ValueError('Declared base reference and adaptation flag required')
    spec=architecture['selected_state_spec']
    if type(spec) is not dict or not spec or len(spec)>MAX_MEMBERS:
        raise ValueError('Bounded nonempty selected image specification required')
    for name,record in spec.items():
        _state_name(name)
        if not NativeImageEncoder._selected(name):
            raise ValueError('Only selected block11/norm image tensors may be restored')
        _,dtype=_array_spec(record,'selected image tensor')
        if dtype!='float32':raise ValueError('Selected image tensors must remain float32')
    return spec


def _state_name(name):
    if (type(name) is not str or not name or len(name)>110
            or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.' for c in name)):
        raise ValueError('Bounded plain numeric state member name required')


def _expected(metadata):
    architecture=metadata['architecture']
    head_spec=prediction_state_spec(architecture)
    image_spec=_encoder(architecture['encoder']);reference_spec=_encoder(architecture['reference_encoder'])
    prep=metadata['preparation']
    if (type(prep) is not dict or type(prep.get('tensor_specs')) is not dict
            or prep.get('gene_ids')!=architecture['gene_ids']
            or prep.get('reference_architecture')!=architecture['reference_encoder']
            or prep.get('input_recipe_id')!=architecture['input_recipe_id']
            or prep.get('geometry_feature_names')!=architecture['geometry_feature_names']
            or identity(prep)!=architecture['preparation_identity']):
        raise ValueError('Preparation and prediction architecture bindings differ')
    cfg=ResponseConfig(**architecture['config']);g=len(architecture['gene_ids'])
    e=architecture['encoder']['embedding_dim'];d=3*e+8
    prep_shapes={'c_B':([], 'float64'),'V':([g,cfg.rank], 'float64'),
        'initial_means':([g], 'float64'),'observation.mean':([d], 'float64'),
        'observation.scale':([d], 'float64'),
        'observation.projection':([d,cfg.fixed_channels], 'float64'),
        'observation.centers':([cfg.morphotypes,cfg.fixed_channels], 'float64')}
    prep_shapes.update({'reference_selected.'+name:(item['shape'],'float32')
        for name,item in reference_spec.items()})
    if set(prep['tensor_specs'])!=set(prep_shapes):
        raise ValueError('Exact flat preparation member inventory required')
    expected={}
    for name,(shape,dtype) in prep_shapes.items():
        _state_name(name)
        record=prep['tensor_specs'][name]
        _keys(record,{'shape','dtype','sha256'},'preparation tensor record')
        _hash(record['sha256'],'preparation tensor')
        if (type(record['shape']) is not list or record['shape']!=shape or record['dtype']!=dtype
                or any(type(axis) is not int for axis in record['shape'])):
            raise ValueError('Preparation tensor shape/dtype differs from model recipe')
        expected['prep.'+name+'.npy']=_array_spec(dict(shape=shape,dtype=dtype),'preparation tensor')
    for prefix,spec in (('head.',head_spec),('image.',image_spec)):
        for name,record in spec.items():
            _state_name(name)
            expected[prefix+name+'.npy']=_array_spec(record,'prediction tensor')
    if (len(expected)>MAX_MEMBERS or sum(math.prod(shape) for shape,_ in expected.values())>MAX_ELEMENTS
            or any(len(name)>128 for name in expected)):
        raise ValueError('Deployment member/element/name bounds exceeded')
    return expected


def _metadata(metadata, *, current_sources):
    _payload_domain(metadata)
    _keys(metadata,_TOP_KEYS,'response deployment metadata')
    if metadata['schema']!=SCHEMA:raise ValueError('Unsupported response deployment schema')
    _hash(metadata['identity'],'deployment')
    if metadata['identity']!=identity({k:v for k,v in metadata.items() if k!='identity'}):
        raise ValueError('Deployment metadata identity mismatch')
    if metadata['source_pins']!=current_sources:
        raise ValueError('Exact TEN-file and actual dependency source closure changed')
    if metadata['architecture_sha256']!=identity(metadata['architecture']):
        raise ValueError('Deployment architecture identity mismatch')
    _hash(metadata['prediction_identity'],'prediction')
    expected=_expected(metadata)
    _keys(metadata['arrays'],expected,'numeric array inventory')
    total=0
    for name,(shape,dtype) in expected.items():
        record=metadata['arrays'][name]
        _keys(record,{'shape','dtype','bytes','sha256','data_sha256'},'numeric array record')
        if (type(record['shape']) is not list or record['shape']!=shape or record['dtype']!=dtype
                or any(type(axis) is not int for axis in record['shape'])):
            raise ValueError('Array shape/dtype specification mismatch')
        size=_integer(record['bytes'],1,MAX_ARCHIVE_BYTES,'NPY bytes')
        payload_bytes=math.prod(shape)*_DTYPES[dtype].itemsize
        if not payload_bytes+10<=size<=payload_bytes+MAX_HEADER_BYTES+12:
            raise ValueError('NPY byte/header bound mismatch')
        _hash(record['sha256'],'NPY payload');_hash(record['data_sha256'],'numeric data')
        total+=size
    archive=metadata['archive'];_keys(archive,{'name','bytes','sha256'},'archive')
    if archive['name']!='state.npz':raise ValueError('Fixed numeric archive filename required')
    if total>_integer(archive['bytes'],1,MAX_ARCHIVE_BYTES,'archive bytes'):
        raise ValueError('Archive/member byte mismatch')
    _hash(archive['sha256'],'archive')
    return expected


def _state_from_arrays(arrays, metadata):
    prep_state={name:torch.from_numpy(arrays['prep.'+name+'.npy'])
        for name in metadata['preparation']['tensor_specs']}
    preparation=ResponsePreparation.from_state(prep_state,metadata['preparation'])
    architecture=metadata['architecture']
    head={name:torch.from_numpy(arrays['head.'+name+'.npy']) for name in prediction_state_spec(architecture)}
    image={name:torch.from_numpy(arrays['image.'+name+'.npy'])
        for name in architecture['encoder']['selected_state_spec']}
    alpha=head['alpha']
    if alpha.ndim!=0 or not 0<=float(alpha)<=1:
        raise ValueError('One saved scalar alpha in [0,1] required')
    if prediction_identity_from_state(architecture,head,image)!=metadata['prediction_identity']:
        raise ValueError('Prediction state and architecture identity mismatch')
    return preparation,head,image


def _read_bundle(directory):
    destination=_plain_path(directory,directory=True)
    if not destination.is_dir() or {item.name for item in destination.iterdir()}!=_FILES:
        raise ValueError('Loadable H-only directory requires exactly metadata.json and state.npz')
    encoded=_read_file(destination/'metadata.json',MAX_METADATA_BYTES)
    try:
        metadata=json.loads(encoded,object_pairs_hook=_unique_pairs,
            parse_constant=lambda value:(_ for _ in ()).throw(ValueError('Nonfinite JSON')))
    except (UnicodeError,RecursionError) as error:
        raise ValueError('Invalid bounded UTF-8 deployment JSON') from error
    # One source-closure scan per preflight, never one scan per numeric tensor.
    expected=_metadata(metadata,current_sources=source_pins())
    payload=_read_file(destination/'state.npz',MAX_ARCHIVE_BYTES)
    if len(payload)!=metadata['archive']['bytes'] or _sha(payload)!=metadata['archive']['sha256']:
        raise ValueError('Archive byte/hash mismatch')
    arrays=_read_arrays(payload,metadata,expected)
    preparation,head,image=_state_from_arrays(arrays,metadata)
    return metadata,preparation,head,image


def preflight_h_only(directory):
    """Validate every schema, ID, numeric shape/domain/hash and source before factories."""
    metadata,_,_,_=_read_bundle(directory)
    return plain(metadata)


def _failure(destination, error):
    receipt=dict(schema=SCHEMA+'.unloadable_failure',status='UNLOADABLE',
        error_type=type(error).__name__,reason=str(error)[:2048],
        completed_metadata_is_not_a_success_marker_when_this_file_exists=True)
    try:
        with (destination/FAILURE_NAME).open('xb') as handle:
            handle.write(canonical(receipt));handle.flush();os.fsync(handle.fileno())
    except OSError:
        # The initial I/O failure may also prevent its receipt from being written.
        # Missing exact two-file inventory still leaves the artifact unloadable.
        pass


def save_h_only(model,directory,*,deadline=float('inf')):
    if type(model) is not NativeResponseModel:raise TypeError('Exact native response model required')
    destination=_plain_path(directory,directory=True)
    destination.mkdir(exist_ok=False)
    try:
        deadline_check(deadline);model.clear_caches();architecture=model.architecture()
        sources=source_pins()
        if sources!=model._source_snapshot:
            raise ValueError('Runtime construction source drifted before H-only export')
        state={'prep.'+name+'.npy':value for name,value in model.preparation.state_dict().items()}
        head=model.head_state_dict();image=model.encoder.selected_state_dict()
        state.update({'head.'+name+'.npy':value for name,value in head.items()})
        state.update({'image.'+name+'.npy':value for name,value in image.items()})
        metadata=dict(schema=SCHEMA,architecture=architecture,architecture_sha256=identity(architecture),
            source_pins=sources,preparation=model.preparation.metadata(),
            prediction_identity=prediction_identity_from_state(architecture,head,image),arrays={},archive={})
        expected=_expected(metadata)
        if set(state)!=set(expected):raise ValueError('Missing or undeclared deployment tensor')
        if sum(value.numel()*value.element_size()+MAX_HEADER_BYTES+256 for value in state.values())>MAX_ARCHIVE_BYTES:
            raise ValueError('Deployment state exceeds archive bound')
        stream=io.BytesIO();arrays={}
        with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_STORED,allowZip64=False) as archive:
            for name in sorted(state):
                deadline_check(deadline);value=state[name];shape,dtype=expected[name]
                if (type(value) is not torch.Tensor or list(value.shape)!=shape
                        or str(value.dtype).removeprefix('torch.')!=dtype):
                    raise ValueError('Deployment tensor shape/dtype mismatch')
                array=value.detach().cpu().contiguous().numpy()
                if not np.isfinite(array).all():raise ValueError('Finite numeric deployment state required')
                arrays[name]=array;buffer=io.BytesIO()
                np.lib.format.write_array(buffer,array,version=(1,0),allow_pickle=False)
                payload=buffer.getvalue();archive.writestr(name,payload)
                metadata['arrays'][name]=dict(shape=shape,dtype=dtype,bytes=len(payload),
                    sha256=_sha(payload),data_sha256=_sha(array.tobytes(order='C')))
        payload=stream.getvalue();metadata['archive']=dict(name='state.npz',bytes=len(payload),sha256=_sha(payload))
        metadata['identity']=identity(metadata)
        _metadata(metadata,current_sources=sources);_state_from_arrays(arrays,metadata)
        encoded=canonical(metadata)
        if len(encoded)>MAX_METADATA_BYTES or len(payload)>MAX_ARCHIVE_BYTES:
            raise ValueError('Encoded H-only state exceeds byte bounds')
        deadline_check(deadline)
        with (destination/'state.npz').open('xb') as handle:
            handle.write(payload);handle.flush();os.fsync(handle.fileno())
        deadline_check(deadline)
        # Metadata is the final success-bearing write. Any partial failure leaves
        # a marker or incomplete inventory, both rejected before any factory.
        with (destination/'metadata.json').open('xb') as handle:
            handle.write(encoded);handle.flush();os.fsync(handle.fileno())
        deadline_check(deadline)
        return plain(metadata)
    except BaseException as error:
        _failure(destination,error)
        raise


def load_h_only(directory,*,backbone_factory,device='cpu'):
    # Even a malformed device or missing callable does not allow the caller's
    # factory to run before all persisted prediction state is validated.
    metadata,preparation,head,image=_read_bundle(directory)
    target=torch.device(device)
    if target.type not in ('cpu','cuda'):raise ValueError('Explicit CPU/CUDA compute device required')
    if not callable(backbone_factory):raise TypeError('Caller-owned declared-base factory required')
    architecture=metadata['architecture'];base=architecture['encoder']['base_reference']
    # Factory construction may use CPU RNG internally. Preserve the caller's
    # stream; base loading and provenance remain the factory's responsibility.
    with torch.random.fork_rng(devices=[]):
        adaptive_backbone=backbone_factory(plain(base))
        reference_backbone=backbone_factory(plain(base))
        encoder=NativeImageEncoder(adaptive_backbone,base_reference=base,adapt_late=True,device=target)
        reference=NativeImageEncoder(reference_backbone,base_reference=base,adapt_late=False,device=target)
    if encoder.architecture()!=architecture['encoder'] or reference.architecture()!=architecture['reference_encoder']:
        raise ValueError('Caller-created immutable base architecture/fingerprint mismatch')
    # These are the only image writes. In particular, no full-backbone
    # load_state_dict can silently invalidate immutable-prefix version guards.
    encoder.load_selected_state_dict(image)
    reference.load_selected_state_dict(preparation.reference_selected)
    config=ResponseConfig(**architecture['config'])
    model=NativeResponseModel(encoder,reference,preparation,config=config)
    if model._source_snapshot!=metadata['source_pins']:
        raise ValueError('Source changed between validated preflight and model construction')
    own={name:value for name,value in model.state_dict().items()
        if not name.startswith(('encoder.','reference_encoder.'))}
    if set(own)!=set(head):raise ValueError('Exact owned prediction-head inventory required')
    with torch.no_grad():
        for name,value in own.items():value.copy_(head[name].to(value.device))
    model.clear_caches()
    if model.architecture()!=architecture or model.prediction_identity()!=metadata['prediction_identity']:
        raise ValueError('Restored predictor architecture/state identity mismatch')
    return model,plain(metadata)
