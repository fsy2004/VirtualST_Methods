"""Bounded, ancestry-bound execution artifacts; never reads biological inputs."""
from pathlib import Path, PurePosixPath
import hashlib
import json
import math
import re
import zipfile

import numpy as np

from .contracts import ARM_IDS, FIT_CASES, SCORE_CASES, ExecutionError, canonical, digest, json_write, VALID_MODEL_STATES


SCHEMAS = {kind: 'virtualst.native_' + kind + '_artifact.v001'
           for kind in ('model', 'prediction', 'truth')}
VALID_STATES = VALID_MODEL_STATES
LIMITED_STATES = VALID_STATES - {'PASS', 'CONVERGED'}


def _fail(detail):
    raise ExecutionError('ARTIFACT_INVALID', detail)


def _ids(value, label):
    if not isinstance(value, (list, tuple)) or not value or any(type(v) is not str or not v for v in value):
        _fail(label + ' must be an ordered nonempty string list')
    if len(set(value)) != len(value):
        _fail(label + ' contains duplicate identities')
    return list(value)


def _finite_json(value):
    try:
        canonical(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ExecutionError('ARTIFACT_INVALID', 'Non-finite or non-JSON metadata') from exc


class ArtifactStore:
    """All references are relative to one leased output; NPZ headers precede loads."""
    def __init__(self, output, card, ledger=None):
        self.output = Path(output).resolve(strict=True)
        self.card = card
        cases=card['cases']
        self.cases=cases if isinstance(cases,dict) else {case['case_id']:case for case in cases}
        self.ledger = ledger
        limits = card['limits']
        defaults = dict(max_output_bytes=256*1024*1024, max_artifact_bytes=64*1024*1024,
                        max_array_bytes=32*1024*1024, max_json_bytes=4*1024*1024)
        self.limits = {}
        for key, default in defaults.items():
            value = limits.get(key, default)
            if type(value) is not int or value <= 0:
                _fail('Invalid finite limit ' + key)
            self.limits[key] = value
        self.accounted_bytes = 0
        self.accounted_files = {}

    def _add(self, key, amount=1):
        if self.ledger is not None:
            self.ledger.add(key, amount)

    def path(self, relative, *, exists=True):
        if type(relative) is not str or not relative or '\\' in relative or ':' in relative:
            _fail('Unsafe relative artifact path')
        parts = PurePosixPath(relative)
        if parts.is_absolute() or any(p in ('', '.', '..') for p in parts.parts) or str(parts) != relative:
            _fail('Unsafe relative artifact path')
        path = self.output.joinpath(*parts.parts)
        current = path
        while current != self.output:
            if current.is_symlink() or (hasattr(current,'is_junction') and current.is_junction()):
                _fail('Symlink artifact ancestry')
            current = current.parent
        if not path.resolve().is_relative_to(self.output):
            _fail('Artifact escaped leased output')
        if exists and (not path.is_file() or path.is_symlink()):
            _fail('Missing regular artifact')
        return path

    def relative(self, path):
        path = Path(path)
        try:
            relative = path.absolute().relative_to(self.output).as_posix()
        except ValueError as exc:
            raise ExecutionError('ARTIFACT_INVALID', 'Artifact outside output') from exc
        self.path(relative)
        return relative

    def bound_output(self):
        total = 0
        for path in self.output.rglob('*'):
            if path.is_symlink() or (hasattr(path,'is_junction') and path.is_junction()):
                _fail('Symlink in output')
            if path.is_file():
                self._add('output_stat_calls')
                size=path.stat().st_size
                total += size
                self.accounted_files[path.relative_to(self.output).as_posix()]=size
                if total > self.limits['max_output_bytes']:
                    raise ExecutionError('OUTPUT_LIMIT', 'Leased output exceeds finite cap')
        self.accounted_bytes = total
        return total

    def _account(self,path,size):
        relative=self.relative(path)
        delta=size-self.accounted_files.get(relative,0)
        self.accounted_files[relative]=size
        self.accounted_bytes+=delta
        self._add('accounted_output_bytes',delta)
        if self.accounted_bytes > self.limits['max_output_bytes']:
            raise ExecutionError('OUTPUT_LIMIT','Accounted output exceeds finite cap')

    def pin(self, path, kind=None, **identity):
        relative = self.relative(path)
        size = path.stat().st_size
        if size > self.limits['max_artifact_bytes']:
            raise ExecutionError('ARTIFACT_LIMIT', relative)
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                h.update(block)
        self._add('artifact_hash_calls'); self._add('artifact_hash_bytes', size)
        ref = dict(path=relative, bytes=size, sha256=h.hexdigest())
        if kind is not None:
            ref.update(kind=kind, card_id=self.card['card_id'], **identity)
        self._account(path,size)
        return ref

    def verify_pin(self, ref):
        if not isinstance(ref, dict) or type(ref.get('bytes')) is not int or ref['bytes'] < 0:
            _fail('Malformed file pin')
        path = self.path(ref.get('path'))
        if ref['bytes'] > self.limits['max_artifact_bytes'] or path.stat().st_size != ref['bytes']:
            _fail('Artifact byte mismatch or cap')
        actual = self.pin(path)
        if actual['sha256'] != ref.get('sha256'):
            _fail('Artifact SHA mismatch')
        return path

    def json(self, relative, value, kind=None, **identity):
        _finite_json(value)
        size=len(json.dumps(value,indent=2,sort_keys=True,allow_nan=False).encode())
        if size > min(self.limits['max_json_bytes'],self.limits['max_artifact_bytes']):
            raise ExecutionError('ARTIFACT_LIMIT', 'JSON metadata cap')
        if self.accounted_bytes+size > self.limits['max_output_bytes']:
            raise ExecutionError('OUTPUT_LIMIT','JSON would exceed output cap')
        path = self.path(relative, exists=False)
        json_write(path, value)
        if path.stat().st_size > self.limits['max_json_bytes']:
            raise ExecutionError('ARTIFACT_LIMIT', 'JSON formatted metadata cap')
        self._add('artifact_write_bytes', path.stat().st_size)
        return self.pin(path, kind, **identity)

    def read_json(self, ref):
        path = self.verify_pin(ref)
        if ref['bytes'] > self.limits['max_json_bytes']:
            _fail('JSON read cap')
        try:
            value = json.loads(path.read_text('utf-8'), parse_constant=lambda x: _fail('Nonfinite JSON'))
        except (ValueError, UnicodeError) as exc:
            raise ExecutionError('ARTIFACT_INVALID', 'Invalid JSON') from exc
        _finite_json(value)
        self._add('artifact_read_bytes', ref['bytes'])
        return value

    def _npz_headers(self, path, expected):
        total = 0
        try:
            with zipfile.ZipFile(path) as archive:
                infos = archive.infolist()
                if len(infos) != len(expected) or {i.filename for i in infos} != {k+'.npy' for k in expected}:
                    _fail('NPZ member mismatch')
                for info in infos:
                    if info.compress_type != zipfile.ZIP_STORED or info.flag_bits & 1:
                        _fail('Only unencrypted ZIP_STORED arrays accepted')
                    key = info.filename[:-4]
                    shape, dtype = expected[key]
                    with archive.open(info) as stream:
                        version = np.lib.format.read_magic(stream)
                        if version == (1,0):
                            reader=np.lib.format.read_array_header_1_0
                        elif version == (2,0):
                            reader=np.lib.format.read_array_header_2_0
                        else:
                            _fail('Unsupported bounded NPY header version')
                        actual_shape, fortran, actual_dtype = reader(stream,max_header_size=16384)
                        if (tuple(actual_shape) != tuple(shape) or actual_dtype != np.dtype(dtype)
                                or actual_dtype.hasobject or fortran):
                            _fail('NPZ shape/dtype/header mismatch')
                        nbytes = math.prod(actual_shape) * actual_dtype.itemsize
                        total += nbytes
                        if nbytes > self.limits['max_array_bytes'] or total > self.limits['max_array_bytes']:
                            raise ExecutionError('ARTIFACT_LIMIT', 'Array allocation cap')
                        if info.file_size != stream.tell() + nbytes:
                            _fail('NPZ payload byte count mismatch')
        except (zipfile.BadZipFile, ValueError, EOFError) as exc:
            raise ExecutionError('ARTIFACT_INVALID', 'Invalid bounded NPZ') from exc
        return total

    def write_arrays(self, relative, arrays):
        total = 0
        for value in arrays.values():
            if not isinstance(value, np.ndarray) or value.dtype.hasobject or not value.flags.c_contiguous:
                _fail('Only contiguous numeric arrays accepted')
            total += value.nbytes
        if total > self.limits['max_array_bytes']:
            raise ExecutionError('ARTIFACT_LIMIT', 'Array output cap')
        if self.accounted_bytes + total + 65536 > self.limits['max_output_bytes']:
            raise ExecutionError('OUTPUT_LIMIT', 'Array would exceed output cap')
        path = self.path(relative, exists=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            np.savez(stream, **arrays)
        self._add('artifact_write_bytes', path.stat().st_size)
        self._npz_headers(path, {k:(v.shape, v.dtype) for k,v in arrays.items()})
        return self.pin(path)

    def read_arrays(self, ref, expected):
        path = self.verify_pin(ref)
        self._npz_headers(path, expected)
        with np.load(path, allow_pickle=False, max_header_size=16384) as archive:
            arrays = {key: np.ascontiguousarray(archive[key]) for key in expected}
        self._add('artifact_read_bytes', ref['bytes'])
        return arrays

    def _ancestry(self, kind, arm=None, case=None):
        value = dict(schema=SCHEMAS[kind], card_id=self.card['card_id'],
                     source_digest=self.card['source_digest'], panel_identity=self.card['panel']['identity'])
        if arm is not None: value['arm_id'] = arm
        if case is not None: value['case_id'] = case
        return value

    def model(self, arm, result):
        if result.get('status') not in VALID_STATES or result.get('state_valid') is not True:
            raise ExecutionError('FIT_STATE_INVALID', 'No complete finite accepted fit state')
        directory = Path(result['artifact_dir'])
        self.relative(directory / next(iter(p.name for p in directory.iterdir() if p.is_file()), '__missing__'))
        files = []
        for path in sorted(directory.rglob('*')):
            if path.is_symlink() or (hasattr(path,'is_junction') and path.is_junction()): _fail('Model symlink/junction')
            if path.is_file(): files.append(self.pin(path))
        if not files: _fail('Empty deployment state')
        value = self._ancestry('model', arm)
        value.update(fitting_case_ids=list(FIT_CASES), status=result['status'], state_valid=True,
                     optimization_limited=result['status'] in LIMITED_STATES,
                     artifact_files=files, details=result.get('details', {}))
        return self.json('models/'+arm+'/manifest.json', value, 'model', arm_id=arm)

    def _case_metadata(self, case, item):
        case_card = self.cases[case]
        if item.get('source_key') != case_card['source_key']:
            _fail('Prediction source mismatch')
        genes = _ids(item.get('gene_ids'), 'gene_ids')
        if genes != self.card['panel']['gene_ids']:
            _fail('Panel gene/order mismatch')
        supports = _ids(item.get('support_ids'), 'support_ids')
        if len(supports) > self.card['limits'].get('max_supports',2048):
            _fail('Native supports exceed fixed limit')
        for key in ('expected_support_count','selection_rows'):
            if key in case_card and len(supports) != case_card[key]:
                _fail('Selection support count mismatch')
        for key in ('input_identity', 'geometry_identity', 'image_identity'):
            if type(item.get(key)) is not str or re.fullmatch('[0-9a-f]{64}',item[key]) is None:
                _fail('Missing SHA identity '+key)
        expected_input=digest(dict(card_id=self.card['card_id'],case=case_card,
                                   panel_identity=self.card['panel']['identity'],gene_ids=genes))
        if item['input_identity'] != expected_input:
            _fail('Input reference ancestry differs from card')
        pairs = item.get('neighbor_pairs')
        if pairs is not None:
            pairs = (np.empty((0,2),dtype=np.int64) if isinstance(pairs,(list,tuple)) and not len(pairs)
                     else np.asarray(pairs))
            if (pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in 'iu'
                    or len(pairs) > self.card['limits'].get('max_neighbor_pairs',32768)
                    or np.any(pairs < 0) or np.any(pairs >= len(supports))
                    or np.any(pairs[:,0] >= pairs[:,1]) or len(set(map(tuple,pairs.tolist()))) != len(pairs)):
                _fail('Invalid H-only neighbor graph')
            pairs = sorted(pairs.tolist())
        return dict(source_key=item['source_key'], input_identity=item['input_identity'], image_identity=item['image_identity'],
                    geometry_identity=item['geometry_identity'], support_ids=supports, gene_ids=genes,
                    neighbor_pairs=pairs, order_identity=digest([case,item['source_key'],supports,genes]))

    def prediction(self, case, arm, item):
        metadata = self._case_metadata(case, item)
        mean = item.get('mean')
        shape = (len(metadata['support_ids']), len(metadata['gene_ids']))
        if (not isinstance(mean,np.ndarray) or mean.dtype != np.float64 or mean.shape != shape
                or not np.isfinite(mean).all() or np.any(mean < 0)):
            raise ExecutionError('PREDICTION_INVALID', 'Ordered finite nonnegative NumPy64 mean required')
        data = self.write_arrays('predictions/'+case+'/'+arm+'.npz', {'mean':np.ascontiguousarray(mean)})
        data.update(shape=list(shape), dtype='float64')
        value = self._ancestry('prediction',arm,case)
        value.update(metadata, data=data, cost=item.get('cost',{}))
        return self.json('predictions/'+case+'/'+arm+'.json', value,'prediction',case_id=case,arm_id=arm)

    def truth(self, case, truth, prediction_metadata):
        item = {key:getattr(truth,key) for key in ('support_ids','gene_ids','source_key','input_identity','geometry_identity','image_identity')}
        item['neighbor_pairs'] = prediction_metadata['neighbor_pairs']
        metadata = self._case_metadata(case,item)
        if getattr(truth,'case_id',None) != case or any(metadata[k] != prediction_metadata[k] for k in metadata):
            _fail('Truth and prediction identities/order differ')
        Y,M = truth.Y,truth.M
        shape = (len(metadata['support_ids']),len(metadata['gene_ids']))
        if (not isinstance(Y,np.ndarray) or Y.dtype != np.float64 or Y.shape != shape
                or not isinstance(M,np.ndarray) or M.dtype != np.bool_ or M.shape != shape
                or not np.array_equal(np.isnan(Y),~M) or not np.isfinite(Y[M]).all()
                or np.any(Y[M] < 0) or not M.any()):
            _fail('Truth NaN/mask/observed count contract failed')
        data = self.write_arrays('truth/'+case+'.npz', {'Y':np.ascontiguousarray(Y),'M':np.ascontiguousarray(M)})
        data.update(shape=list(shape), dtypes={'Y':'float64','M':'bool'})
        value = self._ancestry('truth',case=case)
        value.update(metadata, data=data, source_count_ref=self.cases[case]['counts'])
        if hasattr(truth,'count_identity'):
            value['count_identity']=truth.count_identity
        return self.json('truth/'+case+'.json',value,'truth',case_id=case)

    def verify_ref(self, ref):
        kind = ref.get('kind')
        if ref.get('card_id') != self.card['card_id']: _fail('Reference card mismatch')
        value = self.read_json(ref)
        if kind == 'card' and value != self.card:
            _fail('Exact card content mismatch')
        if kind not in SCHEMAS: return value
        arm,case = ref.get('arm_id'),ref.get('case_id')
        for key,wanted in self._ancestry(kind,arm,case).items():
            if value.get(key) != wanted: _fail('Manifest ancestry mismatch: '+key)
        if kind == 'model':
            if (arm not in ARM_IDS or value.get('fitting_case_ids') != list(FIT_CASES)
                    or value.get('status') not in VALID_STATES or value.get('state_valid') is not True
                    or not value.get('artifact_files')): _fail('Model state/fit identity mismatch')
            for pin in value['artifact_files']: self.verify_pin(pin)
        else:
            if case not in SCORE_CASES or (kind == 'prediction' and arm not in ARM_IDS): _fail('Unexpected case/arm')
            metadata = self._case_metadata(case,value)
            if any(value.get(key) != wanted for key,wanted in metadata.items()): _fail('Case identity mismatch')
            shape = (len(metadata['support_ids']),len(metadata['gene_ids']))
            if value['data'].get('shape') != list(shape): _fail('Data shape metadata mismatch')
            if kind == 'prediction':
                if value['data'].get('dtype') != 'float64': _fail('Prediction dtype metadata mismatch')
                arrays = self.read_arrays(value['data'],{'mean':(shape,np.float64)})
                if not np.isfinite(arrays['mean']).all() or np.any(arrays['mean'] < 0): _fail('Invalid saved mean')
            else:
                if value.get('source_count_ref') != self.cases[case]['counts']: _fail('Truth source count mismatch')
                arrays = self.read_arrays(value['data'],{'Y':(shape,np.float64),'M':(shape,np.bool_)})
                Y,M=arrays['Y'],arrays['M']
                if (not np.array_equal(np.isnan(Y),~M) or not np.isfinite(Y[M]).all()
                        or np.any(Y[M]<0) or not M.any()): _fail('Invalid saved truth/mask')
        return value

    def read_prediction(self, ref):
        value=self.verify_ref(ref)
        shape=tuple(value['data']['shape'])
        return value,self.read_arrays(value['data'],{'mean':(shape,np.float64)})['mean']

    def read_truth(self, ref):
        value=self.verify_ref(ref)
        shape=tuple(value['data']['shape'])
        arrays=self.read_arrays(value['data'],{'Y':(shape,np.float64),'M':(shape,np.bool_)})
        return value,arrays['Y'],arrays['M']


def verify_ref(output, ref, *, card):
    return ArtifactStore(output,card).verify_ref(ref)
