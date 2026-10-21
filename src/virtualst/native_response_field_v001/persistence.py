"""Owned local-field capsules; pure bounded validation precedes every factory.

This module is source-only until ROOT releases constructed checks. It reuses
only the unchanged NPY/path primitives of the optimized container. No old
predictor schema, validator, checked token or loader admits a field capsule.
"""
from __future__ import annotations

import ast
from collections.abc import Mapping
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re

import torch

from .contracts import FieldSpec, FieldTrainingConfig, bounded
from virtualst.native_response_optimized_v001.contracts import (
    FitConfig, Limits, Ledger, canonical, stable_id, tensor_record, check_deadline)
from virtualst.native_response_optimized_v001.preparation import Preparation, plain
from virtualst.native_response_optimized_v001 import persistence as _container

_SCHEMA = 'virtualst.native_response_field.h_only.v001.directory'
_BUNDLE = 'virtualst.field.predictor.v001'
_RECEIPT = 'virtualst.field.deployment_receipt.v001'
_PRODUCTION = {'__init__.py', 'contracts.py', 'atlas.py', 'operator.py',
               'decoder.py', 'teachers.py', 'model.py', 'learning.py', 'persistence.py'}
_TOP = {'schema', 'bundle', 'source_pins', 'arrays', 'total_array_bytes', 'identity'}
_META = {'schema', 'kind', 'config', 'field_spec', 'field_config', 'preparation',
         'image_spec', 'execution', 'alpha', 'nu', 'receipt', 'nu_binding',
         'frozen_direct', 'state_specs', 'identity'}
_MEMBER = {'file', 'shape', 'dtype', 'data_bytes', 'header_bytes', 'file_bytes',
           'data_sha256', 'sha256', 'order', 'endian'}
_ENERGY = {'complete', 'B_case_ids', 'value', 'preparation_identity',
           'field_spec', 'S', 'U', 'context_weight', 'context_bias'}
_TOKEN = object()
_HEADER = 16384
_METADATA = 16*1024*1024
_DTYPE_BYTES = {'float64': 8, 'float32': 4}

# These primitives contain no model/schema selection. Their original source is
# part of the actual transitive source closure authenticated below.
_keys = _container._keys
_sha = _container._sha
_integer = _container._integer
_plain_path = _container._plain_path
_regular = _container._regular
_root_lease = _container._root_lease
_read_metadata = _container._read_metadata
_read_tensor = _container._read_tensor
_StateView = _container._StateView
_write_tensor = _container._write_tensor


def _number(value, name, low=None):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or (low is not None and value < low)):
        raise ValueError('Finite field '+name+' required')
    return float(value)


def _ids(value, name, *, empty=False):
    if (type(value) is not list or (not value and not empty)
            or any(type(x) is not str or not x or len(x) > 512 for x in value)
            or len(set(value)) != len(value) or value != sorted(value)):
        raise ValueError('Canonical unique field '+name+' required')
    return value


def _record(value, shape, dtype='float64'):
    _keys(value, {'shape', 'dtype', 'sha256'}, 'field tensor record')
    if value['shape'] != list(shape) or value['dtype'] != dtype:
        raise ValueError('Field tensor record architecture mismatch')
    _sha(value['sha256'])


def _source_snapshot(supplied=None, *, deadline=math.inf, ledger=None):
    """Authenticate all nine owned sources AND actual local import ancestors.

    AST is used only by this future runtime operation, never while authoring.
    Dependency code is parsed, not imported or evaluated by this traversal.
    """
    package = Path(__file__).absolute().parent
    repository = package.parents[2]
    if {p.relative_to(package).as_posix() for p in package.rglob('*.py')} != _PRODUCTION:
        raise ValueError('Exact registered nine-file field package required')
    pending = list(package.glob('*.py')); seen = {}
    def enqueue(module):
        if not module or module.split('.')[0] != 'virtualst': return
        parts = module.split('.')
        for j in range(1, len(parts)+1):
            candidate = repository.joinpath('src', *parts[:j], '__init__.py')
            if candidate.is_file() and candidate not in seen: pending.append(candidate)
        candidate = repository.joinpath('src', *parts).with_suffix('.py')
        if candidate.is_file() and candidate not in seen: pending.append(candidate)
    enqueue('virtualst.native_response_field_v001')
    while pending:
        check_deadline(deadline); path = pending.pop()
        if path in seen: continue
        _regular(path); size = path.stat().st_size
        if size > _METADATA: raise ValueError('Bounded field dependency source required')
        before = _container._signature(path); raw = path.read_bytes()
        if len(raw) != size or _container._signature(path) != before:
            raise ValueError('Field source changed during authentication')
        if ledger is not None:
            ledger.add('deployment_source_hash_bytes', len(raw)); ledger.add('deployment_source_file_reads')
        seen[path] = dict(bytes=len(raw), sha256=sha256(raw).hexdigest())
        parts = path.relative_to(repository/'src').with_suffix('').parts[:-1]
        for node in ast.walk(ast.parse(raw, filename=str(path))):
            if isinstance(node, ast.Import):
                for alias in node.names: enqueue(alias.name)
            elif isinstance(node, ast.ImportFrom):
                module = ('.'.join((*parts[:len(parts)-node.level+1],
                    *((node.module or '').split('.') if node.module else ())))
                    if node.level else node.module or '')
                enqueue(module)
                for alias in node.names: enqueue(module+'.'+alias.name)
        if len(seen) > 256: raise ValueError('Unexpected field source closure expansion')
    result = [dict(path=p.relative_to(repository).as_posix(), **seen[p]) for p in sorted(seen)]
    if supplied is not None and (type(supplied) is not list or supplied != result):
        raise ValueError('Supplied field pins differ from actual complete source closure')
    return result


def current_source_pins():
    return _source_snapshot()


def _architecture(meta):
    _keys(meta, _META, 'field predictor capsule')
    if meta['schema'] != _BUNDLE or meta['kind'] != 'field_inverse':
        raise ValueError('Own field predictor schema/kind required')
    config = FitConfig(**meta['config']); fs = FieldSpec(**meta['field_spec'])
    fc = FieldTrainingConfig(**meta['field_config'])
    if (config.to_dict() != meta['config'] or fs.to_dict() != meta['field_spec']
            or fc.to_dict() != meta['field_config']):
        raise ValueError('Exact original K and owned field configurations required')
    _keys(meta['execution'], {'limits', 'flags', 'training'}, 'field execution recipe')
    limits = Limits(**meta['execution']['limits'])
    if limits.to_dict() != meta['execution']['limits'] or fs.max_array_bytes != limits.max_array_bytes:
        raise ValueError('Field and saved execution bounds differ')
    p = meta['preparation']; image = meta['image_spec']
    if (type(p) is not dict or set(p) != Preparation.KEYS or p['config'] != meta['config']
            or p['image_spec'] != image):
        raise ValueError('Field original preparation/image/config mismatch')
    # The image recipe is unchanged, but its schema is validated locally rather
    # than passing a relabelled capsule into an old strict model validator.
    from virtualst.native_response_optimized_v001.imaging import _RENDER
    image_keys = {'schema', 'recipe', 'embedding_dim', 'blocks', 'prefix_tokens', 'spatial_tokens',
        'prefix_boundary', 'image_dtype', 'head_dtype', 'device', 'base_reference',
        'frozen_prefix_identity', 'initial_tail_identity', 'tail_state_spec', 'render_recipe', 'context_recipe'}
    _keys(image, image_keys, 'unchanged field image recipe')
    if (image['schema'] != 'virtualst.native_response_optimized.image_spec.v001'
            or image['recipe'] != 'OWN_SHARED_FROZEN_PREFIX_DISTINCT_ROLE_TAILS_v001'
            or image['blocks'] != 12 or image['prefix_tokens'] != 1 or image['spatial_tokens'] != 196
            or image['prefix_boundary'] != 'complete197_before_block11'
            or image['image_dtype'] != 'float32' or image['head_dtype'] != 'float64'
            or image['render_recipe'] != _RENDER or image['context_recipe'] != 'frozen_context_prefix_CLS'
            or type(image['base_reference']) is not dict or not image['base_reference']):
        raise ValueError('Exact unchanged field image foundation recipe required')
    if type(image['device']) is not str or re.fullmatch(r'cpu|cuda:[0-9]+', image['device']) is None:
        raise ValueError('Explicit saved field image device required')
    for key in ('frozen_prefix_identity', 'initial_tail_identity'): _sha(image[key])
    e = image['embedding_dim']; tail = image['tail_state_spec']; G = len(p['gene_ids'])
    if type(e) is not int or e < 1 or type(tail) is not dict or not tail or len(tail) > 4096:
        raise ValueError('Bounded original image-tail architecture required')
    if G>limits.max_genes: raise ValueError('Field panel exceeds saved gene bound')
    if (G, config.rank, config.morphotypes, config.m) != (
            fs.gene_count, fs.local_dim, fs.morphotypes, fs.channels) or G != config.panel_size:
        raise ValueError('Field architecture differs from original K preparation')
    return config, fs, fc, limits, e, tail


def bundle_state_spec(meta):
    """Closed shapes, without constructing model, engine, teachers or factory."""
    config, fs, _, _, e, tail = _architecture(meta)
    G, D, K, C, m, w = fs.gene_count, fs.global_dim, fs.local_dim, fs.morphotypes, fs.channels, config.width
    spec = {}
    for name, item in tail.items():
        if (type(name) is not str or re.fullmatch(r'(block|norm)\.[A-Za-z0-9_.]{1,240}', name) is None
                or type(item) is not dict or set(item) != {'shape', 'dtype'}
                or item['dtype'] != 'float32' or type(item['shape']) is not list
                or not item['shape'] or len(item['shape']) > 8
                or any(type(v) is not int or v < 1 for v in item['shape'])):
            raise ValueError('Closed parameter-only float32 tail specification required')
        for prefix in ('model.tail.', 'model.baseline.tail.'): spec[prefix+name] = plain(item)
    d = 3*e+8; dim = 2*e+config.fixed_channels+2*C
    shapes = {'preparation.c_B': (), 'preparation.initial_means': (G,),
        'preparation.mean': (d,), 'preparation.scale': (d,),
        'preparation.projection': (d, config.fixed_channels),
        'preparation.centers': (C, config.fixed_channels),
        'model.W': (G,D), 'model.S': (C,D-K,K), 'model.U': (C*m*D+C*C*3*m*D,),
        'model.s_Z': (), 'model.c_R': (), 'model.context_weight': (C,), 'model.context_bias': (),
        'model.omega_raw': (m,), 'model.gamma_raw': (), 'model.rho_raw': ()}
    for prefix, ins, outs in (('model.baseline.hidden_layer',dim,w),
            ('model.baseline.output_layer',w,G), ('model.reader_hidden',2*e,w),
            ('model.reader_output',w,config.learned_channels), ('model.background',2*C,m)):
        shapes[prefix+'.weight'] = (outs,ins); shapes[prefix+'.bias'] = (outs,)
    spec.update({k: dict(shape=list(v), dtype='float64') for k,v in shapes.items()})
    if len(spec) > 8192: raise ValueError('Bounded field state inventory required')
    for name, item in spec.items():
        bounded(item['shape'], fs, name, itemsize=_DTYPE_BYTES[item['dtype']])
    bounded((D,D), fs, 'saved dictionary Gram')
    return spec


def _stage_counts(config, fc):
    return dict(direct_warm=config.warm_steps, rank_D_seed=config.axis_steps,
        field_atlas=fc.atlas_steps, operator_initializer=config.initializer_steps,
        field_native_joint=config.joint_steps)


def _validate_energy(energy, prep, fs, nu, records):
    _keys(energy, _ENERGY, 'final all-B field energy')
    if (energy['complete'] is not True or energy['B_case_ids'] != list(prep.B_case_ids)
            or energy['preparation_identity'] != prep.identity or energy['field_spec'] != fs.to_dict()
            or not math.isclose(_number(energy['value'], 'energy', 1e-8), nu, rel_tol=1e-12, abs_tol=1e-14)):
        raise ValueError('Final all-B field energy/preparation/scale mismatch')
    for key in ('S', 'U', 'context_weight', 'context_bias'):
        if energy[key] != records['model.'+key]: raise ValueError('Final field energy state binding mismatch: '+key)


def _validate_receipt(receipt, prep, config, fs, fc, alpha, nu, records):
    _keys(receipt, {'schema','complete','energy','fit','calibration'}, 'field deployment receipt')
    if receipt['schema'] != _RECEIPT or receipt['complete'] is not True:
        raise ValueError('Complete own field deployment receipt required')
    fit = receipt['fit']; cal = receipt['calibration']
    _keys(fit, {'complete','kind','B_case_ids','C_case_ids','stage_commits',
        'initialization_identity','final_teacher_refresh','final_B_verified','no_final_F_refit'}, 'field fit completion')
    if (fit['complete'] is not True or fit['kind'] != 'field_inverse'
            or fit['B_case_ids'] != list(prep.B_case_ids)
            or fit['stage_commits'] != _stage_counts(config,fc)
            or any(fit[key] is not True for key in ('final_teacher_refresh','final_B_verified','no_final_F_refit'))):
        raise ValueError('Incomplete field stages cannot become deployment state')
    for value in fit['stage_commits'].values():
        if type(value) is not int: raise ValueError('Exact committed field stage counts required')
    _sha(fit['initialization_identity']); _ids(fit['C_case_ids'], 'C roster', empty=True)
    if set(fit['C_case_ids']) & set(prep.B_case_ids): raise ValueError('Independent C boundary required')
    _keys(cal, {'complete','alpha','rule','prediction_seal','all_predictions_before_targets'}, 'field C scalar')
    if (cal['complete'] is not True or cal['alpha'] != alpha
            or cal['rule'] != 'finite_C_scalar_after_all_predictions_sealed'
            or cal['all_predictions_before_targets'] is not True):
        raise ValueError('Complete sealed-before-targets field C scalar required')
    _sha(cal['prediction_seal']); _validate_energy(receipt['energy'],prep,fs,nu,records)


def _initialization(receipt, prep, config, fs, fc, baseline_identity):
    expected = {'schema','complete','B_case_ids','preparation_identity','baseline_identity',
        'field_spec','field_config','original_config','initial_rank_D','initial_rank_D_config',
        'atlas_steps_planned','atlas_steps_committed','atlas_objectives',
        'teacher_refreshed_after_final_frame','final_teacher_refresh_complete','final_verification_complete',
        'W','S','teacher_specs','s_Z','c_R','ancestry','stage_costs',
        'initial_rank_D_teachers_and_scale_discarded','chart_seed','centering','atlas_components',
        'final_atlas_objective','final_atlas_components','normalized_teacher_second_moment',
        'teacher_scale_recipe','fixed_scales','capacity','stage_cost_semantics',
        'scientific_efficacy','final_mainline_selected'}
    _keys(receipt, expected, 'full field initialization receipt')
    if (receipt['schema'] != 'virtualst.native_response_field.initialization.v001'
            or receipt['complete'] is not True or receipt['B_case_ids'] != list(prep.B_case_ids)
            or receipt['preparation_identity'] != prep.identity or receipt['baseline_identity'] != baseline_identity
            or receipt['field_spec'] != fs.to_dict() or receipt['field_config'] != fc.to_dict()
            or receipt['original_config'] != config.to_dict() or receipt['centering'] != 'NONE'
            or receipt['initial_rank_D_teachers_and_scale_discarded'] is not True
            or receipt['fixed_scales'] is not True or receipt['scientific_efficacy'] != 'UNMEASURED'
            or receipt['final_mainline_selected'] is not False
            or receipt['teacher_scale_recipe'] != 'sum_p,sum_i ||t_i||^2/(P*N_p*K)'
            or any(receipt[key] is not True for key in ('teacher_refreshed_after_final_frame',
                'final_teacher_refresh_complete','final_verification_complete'))):
        raise ValueError('Complete original-B field initialization ancestry required')
    dconfig = dict(config.to_dict(),rank=fs.global_dim)
    if receipt['initial_rank_D_config'] != dconfig: raise ValueError('Only initial factor config may have D rank')
    seed = receipt['initial_rank_D']
    _keys(seed, {'schema','complete','B_case_ids','preparation_identity','baseline_identity','centering',
        'axis_objectives','axis_step_sizes','teacher_refreshed_after_final_frame','s_Z','c_R','frame','teacher_specs'}, 'rank-D seed receipt')
    if (seed['schema'] != 'virtualst.optimized.residual_coordinates.v001' or seed['complete'] is not True
            or seed['B_case_ids'] != list(prep.B_case_ids) or seed['preparation_identity'] != prep.identity
            or seed['baseline_identity'] != baseline_identity or seed['centering'] != 'NONE'
            or seed['teacher_refreshed_after_final_frame'] is not True):
        raise ValueError('Actual completed rank-D seed required')
    for key in ('axis_objectives','axis_step_sizes'):
        if type(seed[key]) is not list or len(seed[key]) != config.axis_steps:
            raise ValueError('Every planned rank-D axis step must complete')
        for value in seed[key]: _number(value,'rank-D step',0.)
    for key in ('atlas_steps_planned','atlas_steps_committed'):
        if type(receipt[key]) is not int or receipt[key] != fc.atlas_steps:
            raise ValueError('Every planned atlas step must commit')
    if type(receipt['atlas_objectives']) is not list or len(receipt['atlas_objectives']) != fc.atlas_steps:
        raise ValueError('Complete finite atlas objectives required')
    for value in receipt['atlas_objectives']: _number(value,'atlas objective',0.)
    _number(receipt['final_atlas_objective'],'final atlas objective',0.)
    if not math.isclose(_number(receipt['normalized_teacher_second_moment'],'normalized teacher second moment',0.),1.,rel_tol=1e-10,abs_tol=1e-10):
        raise ValueError('Actual normalized K teacher scale required')
    seed_chart=receipt['chart_seed']
    _keys(seed_chart,{'seed','draws','recipe','chart_seed_scale','tensor'},'single field chart seed')
    if (type(seed_chart['seed']) is not int or seed_chart['seed']!=config.seed
            or type(seed_chart['draws']) is not int or seed_chart['draws']!=1
            or seed_chart['chart_seed_scale']!=fc.chart_seed_scale
            or seed_chart['recipe']!='normalized_Gaussian_per_chart_fixed_radius_rounding_margin_no_retry'):
        raise ValueError('Exactly one declared chart seed draw required')
    _record(seed_chart['tensor'],(fs.morphotypes,fs.global_dim-fs.local_dim,fs.local_dim))
    if type(receipt['atlas_components']) is not list or len(receipt['atlas_components'])!=fc.atlas_steps:
        raise ValueError('Complete field atlas component records required')
    for item in receipt['atlas_components']+[receipt['final_atlas_components']]:
        _keys(item,{'data_objective','axis_objective','chart_penalty','observed_entries'},'field atlas risk components')
        for key in ('data_objective','axis_objective','chart_penalty'): _number(item[key],'atlas component',0.)
        if type(item['observed_entries']) is not int or item['observed_entries']!=sum(prep.patient_D.values()):
            raise ValueError('Full native B atlas observed denominator required')
    capacity=dict(local_inverse_dim=fs.local_dim,global_dictionary_dim=fs.global_dim,
        dictionary_parameters=fs.gene_count*fs.global_dim,common_K_dictionary_parameters=fs.gene_count*fs.local_dim,
        chart_parameters=fs.morphotypes*(fs.global_dim-fs.local_dim)*fs.local_dim,
        response_width_multiplier=fs.global_dim/fs.local_dim)
    if receipt['capacity']!=capacity: raise ValueError('Explicit D/K field capacity accounting required')
    _record(receipt['W'],(fs.gene_count,fs.global_dim)); _record(receipt['S'],(fs.morphotypes,fs.global_dim-fs.local_dim,fs.local_dim))
    _record(seed['frame'],(fs.gene_count,fs.global_dim))
    by_case = {v['case_id']:v['support_count'] for v in prep.ancestry}
    for record, width in ((receipt,fs.local_dim),(seed,fs.global_dim)):
        _keys(record['teacher_specs'],prep.B_case_ids,'B teacher hash inventory')
        for cid in prep.B_case_ids: _record(record['teacher_specs'][cid],(by_case[cid],width))
        sz = _number(record['s_Z'],'initial coordinate unit',1e-8)
        if not math.isclose(_number(record['c_R'],'initial count unit',0.),float(prep.c_B)*sz,rel_tol=1e-12,abs_tol=1e-14):
            raise ValueError('Initial field coordinate/count units differ')
    a = receipt['ancestry']
    _keys(a,{'preparation_identity','baseline_identity','prepared_identities','source_ancestry',
        'bank_identity','image_spec','bank_case_identities'},'field initialization ancestry')
    if (a['preparation_identity'] != prep.identity or a['baseline_identity'] != baseline_identity
            or a['source_ancestry'] != prep.ancestry or a['image_spec'] != prep.image_spec):
        raise ValueError('Complete frozen field initialization ancestry differs')
    _sha(a['bank_identity'])
    for key in ('prepared_identities','bank_case_identities'):
        _keys(a[key],prep.B_case_ids,'initial B identity map')
        for value in a[key].values(): _sha(value)
    _keys(receipt['stage_costs'], {'initial_rank_D','baseline_hidden','seed_and_domain','atlas',
        'final_teacher_refresh','final_verification','total'}, 'initialization work costs')
    cost_rows=[]
    for key,costs in receipt['stage_costs'].items():
        if key=='atlas':
            if type(costs) is not list or len(costs)!=fc.atlas_steps: raise ValueError('Complete atlas work phase list required')
            for row in costs:
                _keys(row,{'teacher_refresh','profiled_gradient','simultaneous_projection_and_guard'},'atlas work phases')
                cost_rows.extend(row.values())
        else: cost_rows.append(costs)
    if receipt['stage_cost_semantics']!='Ledger deltas; total includes admission/end leases and all named phases; named phases are subsets, not additive to total':
        raise ValueError('Declared complete initialization work semantics required')
    for costs in cost_rows:
        if type(costs) is not dict: raise ValueError('Finite initialization cost maps required')
        for key,value in costs.items():
            if type(key) is not str or not key or len(key)>256: raise ValueError('Bounded work counter key required')
            _number(value,'initialization cost',0.)


def _compact_receipt(predictor, records):
    """Validate actual completion BEFORE discarding full training-only payloads."""
    r = predictor.receipt; model = predictor.model; prep = predictor.prep
    config, fs, fc = model.config, model.field_spec, model.field_config
    if r.get('schema') == _RECEIPT:
        result = plain(r)
        _validate_receipt(result,prep,config,fs,fc,predictor.alpha,predictor.nu,records)
        return result
    expected = {'schema','mode','complete','stages','started','B_case_ids','C_case_ids','field_spec','field_config',
        'optimizer_meaning','inverse_unknown_width','global_dictionary_width','field_coordinates','energy',
        'final_scaled_risk','calibration','s_Z','c_R','no_final_F_refit','teachers_in_deployment',
        'preparation_identity','elapsed_seconds','elapsed_scope','final_B_verified'}
    _keys(r,expected,'actual complete field fit report')
    if (r['schema'] != 'virtualst.local_field.fit.v001' or r['mode'] != 'local_field_inverse'
            or r['complete'] is not True or r['B_case_ids'] != list(prep.B_case_ids)
            or r['field_spec'] != fs.to_dict() or r['field_config'] != fc.to_dict()
            or r['preparation_identity'] != prep.identity or r['inverse_unknown_width'] != fs.local_dim
            or r['global_dictionary_width'] != fs.global_dim or r['no_final_F_refit'] is not True
            or r['final_B_verified'] is not True
            or r['teachers_in_deployment'] is not False):
        raise ValueError('Incomplete or mismatched full field fit report')
    _ids(r['C_case_ids'],'C roster',empty=True)
    _number(r['final_scaled_risk'],'final verified B risk',0.); _number(r['elapsed_seconds'],'fit elapsed',0.)
    if r['s_Z'] != float(model.s_Z) or r['c_R'] != float(model.c_R): raise ValueError('Full report coordinate units differ')
    if type(r['stages']) is not list: raise ValueError('Actual finite stage commit list required')
    counts=(('direct_warm',config.warm_steps),('operator_initializer',config.initializer_steps),
        ('field_native_joint',config.joint_steps))
    if len(r['stages']) != sum(count for _,count in counts): raise ValueError('Missing or additional field stage commits')
    plan=((name,index) for name,count in counts for index in range(count))
    for row,(name,index) in zip(r['stages'],plan):
        _keys(row,{'stage','index','status','training_value','verification_value'},'field stage commit')
        if row['stage'] != name or type(row['index']) is not int or row['index'] != index or row['status'] != 'COMMITTED':
            raise ValueError('Every configured field update must actually commit')
        _number(row['training_value'],'stage training risk',0.); _number(row['verification_value'],'stage verified risk',0.)
    _initialization(r['field_coordinates'],prep,config,fs,fc,model.baseline.frozen_identity)
    if r['field_coordinates']['s_Z']!=float(model.s_Z) or r['field_coordinates']['c_R']!=float(model.c_R):
        raise ValueError('Final K teacher units differ from frozen model units')
    cal = r['calibration']
    _keys(cal,{'complete','alpha','a','b','patient_D','unusable','prediction_seal','all_predictions_before_targets',
        'float_checks','direct_scaled_risk','mixture_scaled_risk','claim'},'actual sealed C scalar report')
    if cal['complete'] is not True or cal['all_predictions_before_targets'] is not True or cal['alpha'] != predictor.alpha:
        raise ValueError('C predictions must all seal before target arithmetic')
    _number(cal['a'],'C moment'); _number(cal['b'],'C squared moment',0.); _sha(cal['prediction_seal'])
    if (type(cal['patient_D']) is not dict or any(type(k) is not str or not k or len(k)>512 for k in cal['patient_D'])
            or any(type(v) is not int or v < 0 for v in cal['patient_D'].values())):
        raise ValueError('Finite actual C observed denominators required')
    if type(cal['unusable']) is not list or sorted(cal['unusable'])!=sorted(k for k,v in cal['patient_D'].items() if v==0):
        raise ValueError('Actual unusable C patient receipt differs')
    if not r['C_case_ids'] and cal['patient_D']: raise ValueError('Empty C roster cannot contain patient targets')
    usable = any(v>0 for v in cal['patient_D'].values())
    _integer(cal['float_checks'],1 if usable else 0,33,'C float verification attempts')
    if usable:
        direct = _number(cal['direct_scaled_risk'],'C direct risk',0.)
        mixture = _number(cal['mixture_scaled_risk'],'C mixture risk',0.)
        if mixture > direct: raise ValueError('Saved C scalar risk verification failed')
    elif cal['direct_scaled_risk'] is not None or cal['mixture_scaled_risk'] is not None or predictor.alpha != 0.:
        raise ValueError('Unusable C boundary must use direct scalar zero')
    _validate_energy(r['energy'],prep,fs,predictor.nu,records)
    result = dict(schema=_RECEIPT,complete=r['complete'],energy=plain(r['energy']),
        fit=dict(complete=r['complete'],kind='field_inverse',B_case_ids=list(prep.B_case_ids),
            C_case_ids=list(r['C_case_ids']),stage_commits=_stage_counts(config,fc),
            initialization_identity=stable_id(r['field_coordinates']),
            final_teacher_refresh=r['field_coordinates']['final_teacher_refresh_complete'],
            final_B_verified=r['final_B_verified'],no_final_F_refit=r['no_final_F_refit']),
        calibration=dict(complete=cal['complete'],alpha=predictor.alpha,
            rule='finite_C_scalar_after_all_predictions_sealed',prediction_seal=cal['prediction_seal'],
            all_predictions_before_targets=cal['all_predictions_before_targets']))
    _validate_receipt(result,prep,config,fs,fc,predictor.alpha,predictor.nu,records)
    return result


def validate_predictor_receipt(predictor):
    """One completion rule for constructor/export/load; no recursive validate.

    This function constructs no predictor, factory, source snapshot or saved
    container. The constructor calls it after binding its inputs and BEFORE
    changing the caller's model execution flags or modes.
    """
    from .model import FieldPredictor
    if type(predictor) is not FieldPredictor: raise TypeError('Exact owned FieldPredictor required')
    state={'preparation.'+k:v for k,v in predictor.prep.state_dict().items()}
    state.update({'model.'+k:v for k,v in predictor.model.state_dict().items()})
    records={k:tensor_record(v) for k,v in state.items()}
    ledger=getattr(predictor.model._engine,'ledger',None)
    if ledger is not None:
        ledger.add('field_deployment_receipt_validation_calls')
        ledger.add('field_deployment_receipt_validation_state_bytes',sum(v.numel()*v.element_size() for v in state.values()))
    return _compact_receipt(predictor,records)


def _execution(meta, spec, records):
    execution = meta['execution']; flags = execution['flags']; training = execution['training']
    parameters = {name[len('model.'): ] for name in spec if name.startswith('model.')
                  and name not in ('model.s_Z','model.c_R')}
    _keys(flags,parameters,'entire frozen field parameter flags')
    if any(value is not False for value in flags.values()): raise ValueError('Entire field predictor must be frozen')
    parents = {''}
    for name in parameters:
        bits=name.split('.')[:-1]; parents.update('.'.join(bits[:i]) for i in range(1,len(bits)+1))
    if (type(training) is not dict or not parents <= set(training) or len(training)>8192
            or any(type(key) is not str or len(key)>256 or (key and re.fullmatch(r'[A-Za-z0-9_.]+',key) is None)
                or value is not False for key,value in training.items())):
        raise ValueError('Full frozen field module-mode recipe required')
    frozen = meta['frozen_direct']; _keys(frozen,{'state','flags','training'},'frozen private direct')
    prefix='model.baseline.'; expected={name[len(prefix):]:v for name,v in records.items() if name.startswith(prefix)}
    if frozen['state'] != expected: raise ValueError('Private baseline state identity mismatch')
    if (frozen['flags'] != {name:False for name in expected}
            or frozen['training'] != {name[len('baseline'):].lstrip('.'):v for name,v in training.items()
                if name=='baseline' or name.startswith('baseline.')}):
        raise ValueError('Private baseline flags/modes differ from complete field recipe')


def validate_bundle(meta,state):
    spec=bundle_state_spec(meta); config,fs,fc,limits,_,_=_architecture(meta)
    if not isinstance(state,Mapping) or set(state)!=set(spec) or type(meta['state_specs']) is not dict or set(meta['state_specs'])!=set(spec):
        raise ValueError('Exact field numeric inventory required; no V/teachers/optimizer/targets')
    records={}
    for name,item in spec.items():
        value=state[name]
        if (type(value) is not torch.Tensor or value.device.type!='cpu' or value.requires_grad
                or value.grad_fn is not None or list(value.shape)!=item['shape']
                or str(value.dtype).removeprefix('torch.')!=item['dtype'] or not bool(torch.isfinite(value).all())):
            raise ValueError('Field capsule numeric domain mismatch: '+name)
        records[name]=tensor_record(value)
        if records[name]!=meta['state_specs'][name]: raise ValueError('Field tensor digest mismatch: '+name)
    _sha(meta['identity'])
    if stable_id({k:v for k,v in meta.items() if k!='identity'})!=meta['identity']: raise ValueError('Field capsule identity mismatch')
    prep=Preparation({k:state['preparation.'+k] for k in ('c_B','initial_means','mean','scale','projection','centers')},meta['preparation'])
    if any(v['support_count']>limits.max_supports for v in prep.ancestry):
        raise ValueError('Saved B support roster exceeds execution bound')
    W=state['model.W']; S=state['model.S']; U=state['model.U']
    if not torch.allclose(W.T@W,torch.eye(fs.global_dim,dtype=torch.float64),atol=1e-10,rtol=1e-10):
        raise ValueError('Saved field dictionary must be Stiefel')
    # Stable per-chart norms, including very large finite malicious payloads.
    maximum=S.abs().amax(dim=(-2,-1),keepdim=True)
    lengths=torch.linalg.vector_norm(S/torch.where(maximum==0,torch.ones_like(maximum),maximum),dim=(-2,-1),keepdim=True)
    if bool((maximum>fs.beta/torch.where(lengths==0,torch.ones_like(lengths),lengths)).any()):
        raise ValueError('Saved field charts exceed Frobenius bound')
    if not math.isclose(float(torch.linalg.vector_norm(U)),1.,rel_tol=1e-10,abs_tol=1e-10): raise ValueError('Saved field U must lie on sphere')
    sz=_number(float(state['model.s_Z']),'saved coordinate unit',1e-8); cr=_number(float(state['model.c_R']),'saved count unit',0.)
    if cr<=0 or not torch.equal(state['model.c_R'],prep.c_B*state['model.s_Z']):
        raise ValueError('Saved field count units differ from exact fitted multiplication recipe')
    alpha=_number(meta['alpha'],'saved alpha',0.); nu=_number(meta['nu'],'saved nu',1e-8)
    if alpha>1: raise ValueError('Saved field alpha outside [0,1]')
    _execution(meta,spec,records); _validate_receipt(meta['receipt'],prep,config,fs,fc,alpha,nu,records)
    expected=dict(preparation=prep.identity,B_ancestry=stable_id(prep.ancestry),field_spec=fs.to_dict(),
        S=records['model.S'],U=records['model.U'],context_weight=records['model.context_weight'],
        context_bias=records['model.context_bias'],nu=nu,energy=meta['receipt']['energy'])
    if meta['nu_binding']!=expected: raise ValueError('Complete chart/operator/final-B nu binding mismatch')
    return spec


def state_bundle(predictor):
    from .model import FieldPredictor
    from virtualst.native_response_optimized_v001.model import _freeze_record
    if type(predictor) is not FieldPredictor: raise TypeError('Exact owned FieldPredictor required')
    predictor.validate(); model=predictor.model
    state={'preparation.'+k:v for k,v in predictor.prep.state_dict().items()}
    state.update({'model.'+k:v.detach().cpu().contiguous().clone() for k,v in model.state_dict().items()})
    records={k:tensor_record(v) for k,v in state.items()}; frozen=_freeze_record(model)
    receipt=_compact_receipt(predictor,records)
    meta=dict(schema=_BUNDLE,kind='field_inverse',config=model.config.to_dict(),field_spec=model.field_spec.to_dict(),
        field_config=model.field_config.to_dict(),preparation=predictor.prep.metadata(),image_spec=plain(predictor.prep.image_spec),
        execution=dict(limits=model._engine.limits.to_dict(),flags=plain(frozen['flags']),training=plain(frozen['training'])),
        alpha=predictor.alpha,nu=predictor.nu,receipt=receipt,
        nu_binding=plain(dict(predictor.nu_binding,energy=receipt['energy'])),
        frozen_direct=plain(model.baseline._frozen),state_specs=records)
    meta['identity']=stable_id(meta); validate_bundle(meta,state); return meta,state


def restore_bundle(meta,state,engine):
    from .model import FieldResidualPredictor,FieldPredictor
    from virtualst.native_response_optimized_v001.model import DirectPredictor,_freeze_record
    validate_bundle(meta,state)
    if engine.image_spec!=meta['image_spec'] or engine.limits.to_dict()!=meta['execution']['limits']:
        raise ValueError('Restored field engine image/limits differ')
    prep=Preparation({k:state['preparation.'+k] for k in ('c_B','initial_means','mean','scale','projection','centers')},meta['preparation'])
    config=FitConfig(**meta['config']); fs=FieldSpec(**meta['field_spec']); fc=FieldTrainingConfig(**meta['field_config'])
    baseline=DirectPredictor(prep,config,engine)
    baseline.load_state_dict({k[len('model.baseline.'):]:state[k] for k in state if k.startswith('model.baseline.')},strict=True); baseline.freeze()
    model=FieldResidualPredictor(prep,config,engine,baseline,state['model.W'],state['model.S'],float(state['model.s_Z']),field_spec=fs,field_config=fc)
    model.load_state_dict({k[len('model.'):]:state[k] for k in state if k.startswith('model.')},strict=True)
    predictor=FieldPredictor(model,prep,meta['alpha'],meta['nu'],meta['receipt']); predictor.validate()
    frozen=_freeze_record(model)
    if (frozen['flags']!=meta['execution']['flags'] or frozen['training']!=meta['execution']['training']
            or model.baseline._frozen!=meta['frozen_direct']):
        raise ValueError('Restored full field flags/modes/private baseline mismatch')
    returned,_=state_bundle(predictor)
    if returned!=meta: raise ValueError('Restored field capsule identity differs')
    return predictor


def _spec(meta,limits):
    _keys(meta,_META,'field predictor capsule')
    if type(limits) is not Limits or meta.get('execution',{}).get('limits')!=limits.to_dict():
        raise ValueError('Exact admitted saved field execution limits required')
    result={}
    for name,item in bundle_state_spec(meta).items():
        size=math.prod(item['shape'])*_DTYPE_BYTES[item['dtype']]
        if size>limits.max_array_bytes: raise ValueError('Field numeric member byte bound exceeded')
        result[name]=dict(shape=list(item['shape']),dtype=item['dtype'],data_bytes=size)
    return result


def _validate_directory(root,manifest,limits,*,sources,metadata_present,deadline=math.inf,ledger=None):
    _keys(manifest,_TOP,'field deployment directory')
    if manifest['schema']!=_SCHEMA: raise ValueError('Own field directory schema required')
    _sha(manifest['identity'])
    if manifest['identity']!=stable_id({k:v for k,v in manifest.items() if k!='identity'}): raise ValueError('Field directory identity mismatch')
    if manifest['source_pins']!=sources: raise ValueError('Actual field source closure differs')
    expected=_spec(manifest['bundle'],limits); _keys(manifest['arrays'],expected,'complete field numeric inventory')
    total=total_file=0; names=set()
    for index,name in enumerate(sorted(expected)):
        record=manifest['arrays'][name]; item=expected[name]; _keys(record,_MEMBER,'field numeric member')
        filename='state_'+str(index).zfill(6)+'.npy'
        if record['file']!=filename or filename in names: raise ValueError('Closed sequential field member filenames required')
        names.add(filename)
        if (type(record['shape']) is not list or any(type(v) is not int for v in record['shape'])
                or any(record[key]!=item[key] for key in ('shape','dtype','data_bytes'))):
            raise ValueError('Field numeric metadata differs from pure derived shape')
        _integer(record['data_bytes'],0,limits.max_array_bytes,'field payload bytes')
        header=_integer(record['header_bytes'],10,_HEADER,'field header bytes')
        file_bytes=_integer(record['file_bytes'],10,limits.max_array_bytes+_HEADER,'field file bytes')
        if file_bytes!=header+record['data_bytes'] or record['order']!='C' or record['endian']!='little_or_byte':
            raise ValueError('Field file size/order/endian differs')
        _sha(record['sha256']); _sha(record['data_sha256']); total+=record['data_bytes']; total_file+=file_bytes
    if (type(manifest['total_array_bytes']) is not int or manifest['total_array_bytes']!=total
            or total_file>min(limits.max_artifact_bytes,limits.max_store_bytes)):
        raise ValueError('Aggregate field numeric quota exceeded')
    if {p.name for p in root.iterdir()}!=names|({'metadata.json'} if metadata_present else set()):
        raise ValueError('Exact completed field inventory required; partial/failed/extras unloadable')
    costs=dict(numeric_read_calls=0,numeric_read_bytes=0,source_files=len(sources),source_bytes=sum(v['bytes'] for v in sources))
    for path in root.iterdir(): _regular(path)
    try:
        for record in manifest['arrays'].values():
            value=_read_tensor(root,record,deadline=deadline,costs=costs); del value
        validate_bundle(manifest['bundle'],_StateView(root,manifest['arrays'],deadline,costs))
        if metadata_present and total_file+(root/'metadata.json').stat().st_size>min(limits.max_artifact_bytes,limits.max_store_bytes):
            raise ValueError('Complete field artifact quota exceeded')
        check_deadline(deadline)
    finally:
        if ledger is not None:
            ledger.add('deployment_preflight_numeric_read_bytes',costs['numeric_read_bytes'])
            ledger.add('deployment_preflight_numeric_read_calls',costs['numeric_read_calls'])
    return costs


class CheckedFieldDeployment:
    """Own immutable authenticated directory lease, containing no arrays."""
    __slots__=('_root','_raw','_lease','_costs','_locked')
    def __init__(self,token,root,raw,lease,costs):
        if token is not _TOKEN: raise TypeError('Use own pure field preflight')
        for name,value in (('_root',root),('_raw',raw),('_lease',lease),('_costs',canonical(costs)),('_locked',True)):
            object.__setattr__(self,name,value)
    def __setattr__(self,name,value):
        if getattr(self,'_locked',False): raise AttributeError('Checked field deployment is immutable')
        object.__setattr__(self,name,value)
    @property
    def directory(self): return str(self._root)
    @property
    def metadata(self): return json.loads(self._raw)
    @property
    def bundle(self): return self.metadata['bundle']
    @property
    def identity(self): return self.metadata['identity']
    @property
    def costs(self): return json.loads(self._costs)


def _preflight(directory,*,limits,source_pins,deadline,ledger=None):
    if type(limits) is not Limits: raise TypeError('Exact finite field deployment limits required')
    root=_plain_path(directory,present=True); initial=_root_lease(root)
    manifest,raw=_read_metadata(root,limits)
    sources=_source_snapshot(source_pins,deadline=deadline,ledger=ledger)
    costs=_validate_directory(root,manifest,limits,sources=sources,metadata_present=True,deadline=deadline,ledger=ledger)
    if _root_lease(root)!=initial or (root/'metadata.json').read_bytes()!=raw: raise ValueError('Field root changed during pure preflight')
    return CheckedFieldDeployment(_TOKEN,root,raw,initial,costs)


def preflight_h_only(directory,*,limits,source_pins=None):
    """Complete own schema/numeric/source/domain checks; NO factory argument."""
    return _preflight(directory,limits=limits,source_pins=source_pins,deadline=math.inf)


def _failure(root,error,phase):
    try:
        receipt=canonical(dict(schema=_SCHEMA+'.failure',status='UNLOADABLE',phase=phase,
            error_type=type(error).__name__,reason=str(error)[:2048]))
        with (root/'FAILED.json').open('xb') as stream:
            stream.write(receipt); stream.flush(); os.fsync(stream.fileno())
    except BaseException as receipt_error: error.add_note('Field failure receipt unavailable: '+type(receipt_error).__name__)


def save_h_only(predictor,directory,*,limits,ledger,deadline,source_pins=None):
    if type(limits) is not Limits or type(ledger) is not Ledger: raise TypeError('Exact field limits/ledger required')
    root=_plain_path(directory,present=False); root.mkdir(parents=True,exist_ok=False); phase='state_admission'
    try:
        check_deadline(deadline); meta,state=state_bundle(predictor); expected=_spec(meta,limits)
        validate_bundle(meta,state); sources=_source_snapshot(source_pins,deadline=deadline,ledger=ledger)
        ledger.add('deployment_state_export_bytes',sum(v.numel()*v.element_size() for v in state.values()))
        arrays={}; total=0; phase='numeric_write'
        for index,name in enumerate(sorted(expected)):
            check_deadline(deadline)
            record=_write_tensor(root/('state_'+str(index).zfill(6)+'.npy'),state[name],expected[name],ledger,deadline)
            arrays[name]=record; total+=record['file_bytes']
            if total>min(limits.max_artifact_bytes,limits.max_store_bytes): raise ValueError('Incremental field quota exceeded')
        manifest=dict(schema=_SCHEMA,bundle=meta,source_pins=sources,arrays=arrays,total_array_bytes=sum(v['data_bytes'] for v in arrays.values()))
        manifest['identity']=stable_id(manifest); phase='draft_full_preflight'
        costs=_validate_directory(root,manifest,limits,sources=sources,metadata_present=False,deadline=deadline,ledger=ledger)
        if _source_snapshot(source_pins,deadline=deadline,ledger=ledger)!=sources: raise ValueError('Field source closure changed during export')
        raw=canonical(manifest)
        if len(raw)>_METADATA or total+len(raw)>min(limits.max_artifact_bytes,limits.max_store_bytes): raise ValueError('Complete field artifact byte bound exceeded')
        phase='metadata_commit'; check_deadline(deadline)
        with (root/'metadata.partial').open('xb') as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        check_deadline(deadline); (root/'metadata.partial').rename(root/'metadata.json')
        ledger.add('deployment_metadata_commits')
        return dict(schema=_SCHEMA+'.save_receipt',complete=True,directory=str(root),identity=manifest['identity'],
            numeric_members=len(arrays),numeric_file_bytes=total,validation_costs=costs)
    except BaseException as error: _failure(root,error,phase); raise


def load_h_only(checked,*,factory,device,limits,ledger,deadline):
    from virtualst.native_response_optimized_v001.imaging import ImageEngine
    if type(checked) is not CheckedFieldDeployment or type(limits) is not Limits or type(ledger) is not Ledger:
        raise TypeError('Own checked field deployment, limits and ledger required')
    if not callable(factory): raise TypeError('Declared genuine field backbone factory required')
    check_deadline(deadline)
    if _root_lease(checked._root)!=checked._lease: raise ValueError('Field root lease changed after preflight')
    fresh=_preflight(checked.directory,limits=limits,source_pins=None,deadline=deadline,ledger=ledger)
    if fresh._raw!=checked._raw or fresh._lease!=checked._lease: raise ValueError('Field root changed before factory admission')
    meta=fresh.bundle
    if type(device) is not str or device!=meta['image_spec']['device']: raise ValueError('Explicit field reload device differs')
    check_deadline(deadline)
    engine=ImageEngine(factory,device=device,base_reference=meta['image_spec']['base_reference'],limits=limits,ledger=ledger)
    costs=dict(numeric_read_calls=0,numeric_read_bytes=0)
    try:
        if _root_lease(checked._root)!=checked._lease: raise ValueError('Field root changed during factory')
        if engine.image_spec!=meta['image_spec']: raise ValueError('Genuine field factory ancestry differs')
        _source_snapshot(fresh.metadata['source_pins'],deadline=deadline,ledger=ledger)
        predictor=restore_bundle(meta,_StateView(fresh._root,fresh.metadata['arrays'],deadline,costs),engine)
        check_deadline(deadline)
        if _root_lease(checked._root)!=checked._lease: raise ValueError('Field root changed before restored return')
        _source_snapshot(fresh.metadata['source_pins'],deadline=deadline,ledger=ledger)
        ledger.add('deployment_load_returns'); return predictor,engine
    except BaseException:
        if callable(getattr(engine,'close',None)): engine.close()
        raise
    finally:
        ledger.add('deployment_restore_numeric_read_bytes',costs['numeric_read_bytes'])
        ledger.add('deployment_restore_numeric_read_calls',costs['numeric_read_calls'])
