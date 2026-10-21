"""Owned source identities, physical assay ranges and controlled integrity passes.

This is a cooperative source contract, not a sandbox against malicious Python.
Full original-file hashes are paid at pass admission/end; a bounded assay read
authenticates only the fixed-size data leaves it touches. No resident target is
hidden behind the source interface and an HOnlySession has no assay reference.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
import json
import math
import os
import stat

import numpy as np
import torch

from .contracts import Limits, Ledger, canonical, checked_ids, check_deadline, file_record, stable_id, tensor_record
from .assay_cache import VerifiedLeafLRU, read_verified_member, native_column_plan, NATIVE_PLAN

ASSAY_SCHEMA = 'virtualst.native_response_optimized.original_assay.v001'
_LEAF_BYTES = 65536


def _plain(value):
    return json.loads(canonical(value))


def _json(path, cap=16*1024*1024):
    path = Path(path)
    if path.stat().st_size > cap:
        raise ValueError('Metadata byte limit')
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise ValueError('Duplicate JSON key')
            result[k] = v
        return result
    with path.open('r', encoding='utf-8') as stream:
        return json.load(stream, object_pairs_hook=pairs,
                         parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))


def _label(value, name, optional=False):
    if optional and value is None:
        return None
    if type(value) is not str or not value or len(value) > 512 or any(x in value for x in '\t\r\n'):
        raise ValueError('Explicit bounded '+name+' required')
    return value


def _regular(path):
    raw = Path(path)
    if raw.is_symlink() or not raw.is_file():
        raise ValueError('Regular source file required')
    return raw.resolve(strict=True)


def _stat(path):
    # Paths are canonically admitted by _regular at construction/header checks.
    # Live guards retain nofollow regular-file checks without resolving every
    # path component again for each immutable cached slice.
    try:value = os.stat(path,follow_symlinks=False)
    except OSError as error:raise ValueError('Regular source file required') from error
    if not stat.S_ISREG(value.st_mode):raise ValueError('Regular source file required')
    return (value.st_size, value.st_mtime_ns, value.st_ctime_ns)


def _record(path, ledger):
    ledger.add('full_hash_attempts')
    try:
        result = file_record(path)
    except Exception:
        ledger.add('full_hash_failures')
        ledger.unknown.append('Opaque partial file-hash bytes after exception')
        raise
    ledger.add('full_hash_returns'); ledger.add('full_hash_bytes', result['bytes'])
    return result


def _range(start, stop, size, cap):
    if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= size or stop-start > cap:
        raise ValueError('Bounded nonempty integer source range required')


def _validate_values(y, mask):
    if y.dtype != np.dtype('<f8') or mask.dtype != np.dtype('bool') or y.shape != mask.shape:
        raise ValueError('Original float64/bool assay values required')
    if not np.array_equal(np.isnan(y), ~mask):
        raise ValueError('NaN iff missing; zero is an observed count')
    values = y[mask]
    if (not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 2**53)
            or np.any(values != np.floor(values))):
        raise ValueError('Exactly representable native nonnegative integer counts required')


def _npy_header(path, shape, dtype, limit):
    path = _regular(path)
    with path.open('rb') as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            actual, fortran, found = np.lib.format.read_array_header_1_0(stream, max_header_size=16384)
        elif version == (2, 0):
            actual, fortran, found = np.lib.format.read_array_header_2_0(stream, max_header_size=16384)
        else:
            raise ValueError('Closed NPY v1/v2 format required')
        offset = stream.tell()
    size = math.prod(shape)*np.dtype(dtype).itemsize
    if tuple(actual) != tuple(shape) or fortran or found != np.dtype(dtype) or found.hasobject:
        raise ValueError('NPY original axes/dtype/order mismatch')
    if size > limit or path.stat().st_size != offset+size:
        raise ValueError('NPY member size or store byte limit')
    return offset, size


def _new_npy(path, shape, dtype, *, fill, limits, ledger):
    """Incremental initialized C-order NPY; no full shape allocation."""
    size = math.prod(shape)*np.dtype(dtype).itemsize
    if size > limits.max_store_bytes:
        raise ValueError('Assay member store limit before allocation')
    ledger.add('source_write_attempts')
    with Path(path).open('xb') as stream:
        np.lib.format.write_array_header_1_0(stream, dict(descr=np.dtype(dtype).str,
            fortran_order=False, shape=tuple(shape)))
        offset = stream.tell()
        unit = np.full((min(max(1, _LEAF_BYTES//np.dtype(dtype).itemsize), math.prod(shape)),),
                       fill, dtype=dtype).tobytes()
        left = size
        while left:
            block = unit[:min(left, len(unit))]
            stream.write(block); left -= len(block); ledger.add('source_write_bytes', len(block))
    ledger.add('source_write_returns')
    return offset


def _seal_npy(path, shape, dtype, limits, ledger):
    offset, size = _npy_header(path, shape, dtype, limits.max_store_bytes)
    leaves = []
    with Path(path).open('rb') as stream:
        stream.seek(offset)
        while block := stream.read(_LEAF_BYTES):
            leaves.append(sha256(block).hexdigest())
            ledger.add('leaf_hash_bytes', len(block)); ledger.add('leaf_hash_returns')
    record = _record(path, ledger)
    return dict(file=Path(path).name, bytes=record['bytes'], sha256=record['sha256'],
                dtype=np.dtype(dtype).str, shape=list(shape), offset=offset,
                data_bytes=size, leaf_bytes=_LEAF_BYTES, leaves=leaves)


def _finish_assay(directory, supports, genes, provenance, limits, ledger):
    directory = Path(directory)
    shape = (len(supports), len(genes))
    members = {name: _seal_npy(directory/(name+'.npy'), shape, dtype, limits, ledger)
               for name, dtype in (('counts', '<f8'), ('observed', '|b1'))}
    record = dict(schema=ASSAY_SCHEMA, support_ids=list(supports), gene_ids=list(genes),
                  measurement='author_retained_catalogue_native_captured_integer_counts',
                  missing='NaN_iff_unobserved_explicit_stored_zero_is_observed',
                  provenance=_plain(provenance), members=members)
    record['identity'] = stable_id(record)
    raw = canonical(record)
    if len(raw) > limits.max_artifact_bytes:
        raise ValueError('Assay metadata artifact limit')
    with (directory/'assay.json').open('xb') as stream:
        stream.write(raw)
    ledger.add('source_metadata_write_bytes', len(raw))
    return DirectoryAssay(directory, limits=limits, ledger=ledger)


class HCase:
    """Only H&E source identity and original native-support geometry."""
    def __init__(self, case_id, patient_id, support_ids, centers_xy, component_ids,
                 image_path, side_pixels, source_id=None, alias_ids=(),
                 reported_patient_id=None, coordinate_recipe='declared_image_pitch'):
        self.case_id = _label(case_id, 'case ID')
        self.patient_id = _label(patient_id, 'model patient ID')
        self.reported_patient_id = _label(reported_patient_id, 'reported patient ID', True)
        self.source_id = _label(source_id, 'source ID', True)
        self.alias_ids = tuple(_label(x, 'alias ID') for x in alias_ids)
        if len(set(self.alias_ids)) != len(self.alias_ids):
            raise ValueError('Unique aliases required')
        self.support_ids = checked_ids(support_ids, 'original support')
        self.coordinate_recipe = _label(coordinate_recipe, 'coordinate recipe')
        if type(side_pixels) is not int or not 1 <= side_pixels <= 2**31-1:
            raise ValueError('Positive integer nominal pitch side required')
        self.side_pixels = side_pixels
        if (type(centers_xy) is not torch.Tensor or centers_xy.dtype != torch.float64
                or centers_xy.device.type != 'cpu' or centers_xy.shape != (len(self.support_ids), 2)
                or centers_xy.requires_grad or not bool(torch.isfinite(centers_xy).all())):
            raise ValueError('Detached original CPU64 centers[N,2] required')
        if (type(component_ids) is not torch.Tensor or component_ids.dtype != torch.int64
                or component_ids.device.type != 'cpu' or component_ids.shape != (len(self.support_ids),)
                or bool((component_ids < 0).any())):
            raise ValueError('CPUint64 nonnegative original components required')
        self._centers = centers_xy.detach().clone().contiguous()
        self._components = component_ids.detach().clone().contiguous()
        self.image_path = _regular(image_path)
        if self.image_path.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
            raise ValueError('Explicit JPEG/PNG source recipe required')
        self._image = file_record(self.image_path)
        self._construction_work=dict(full_hash_calls=1,full_hash_bytes=self._image['bytes'])
        self._work_ledgers=set()
        self._snapshot = _stat(self.image_path)
        self._metadata = dict(schema='virtualst.native_response_optimized.H_case.v001',
            case_id=self.case_id, patient_id=self.patient_id, support_ids=list(self.support_ids),
            centers=tensor_record(self._centers), components=tensor_record(self._components),
            image=self._image, side_pixels=self.side_pixels, source_id=self.source_id,
            alias_ids=list(self.alias_ids), reported_patient_id=self.reported_patient_id,
            coordinate_recipe=self.coordinate_recipe,original_geometry_source=None,
            capture_kernel='UNKNOWN',physical_MPP='UNKNOWN')
        self._ancillary=[]
        self._identity = stable_id(self._metadata)
        self._versions = (self._centers._version, self._components._version)

    @property
    def n_supports(self): return len(self.support_ids)
    @property
    def centers_xy(self): return self._centers.clone()
    @property
    def component_ids(self): return self._components.clone()
    @property
    def identity(self): self._check_live(); return self._identity
    @property
    def metadata(self): return _plain(self._metadata)

    def _check_live(self):
        if (self._versions != (self._centers._version, self._components._version)
                or str(self.image_path)!=self._image['path']
                or _stat(self.image_path) != self._snapshot):
            raise ValueError('H source geometry/image snapshot changed')
        for pin,snapshot in self._ancillary:
            if _stat(pin['path'])!=snapshot:raise ValueError('Original H geometry source changed')
        current = dict(self._metadata, case_id=self.case_id, patient_id=self.patient_id,
            support_ids=list(self.support_ids), source_id=self.source_id,
            alias_ids=list(self.alias_ids), reported_patient_id=self.reported_patient_id,
            coordinate_recipe=self.coordinate_recipe, side_pixels=self.side_pixels)
        if stable_id(current) != self._identity:
            raise ValueError('H source metadata changed')

    def validate(self, ledger=None):
        if ledger is not None:self._account_construction(ledger)
        self._check_live()
        record = file_record(self.image_path) if ledger is None else _record(self.image_path, ledger)
        if (record != self._image or tensor_record(self._centers) != self._metadata['centers']
                or tensor_record(self._components) != self._metadata['components']):
            raise ValueError('H source content changed')
        for pin,snapshot in self._ancillary:
            current=file_record(pin['path']) if ledger is None else _record(pin['path'],ledger)
            if current!=pin:raise ValueError('Original geometry source bytes changed')
        return self

    def _account_construction(self,ledger):
        key=id(ledger)
        if key not in self._work_ledgers:
            ledger.add('H_case_construction_full_hash_calls',self._construction_work['full_hash_calls'])
            ledger.add('H_case_construction_full_hash_bytes',self._construction_work['full_hash_bytes'])
            self._work_ledgers.add(key)

    def _bind_geometry_source(self,pin,recipe):
        """Adapter-only, before any session/bank; never binds an assay source."""
        if self._ancillary or self._metadata['original_geometry_source'] is not None:
            raise ValueError('Original geometry ancestry already fixed')
        if type(pin) is not dict or set(pin)!={'path','bytes','sha256'}:
            raise ValueError('Exact original geometry file pin required')
        pin=_plain(pin);self._ancillary=[(pin,_stat(pin['path']))]
        self._metadata['original_geometry_source']=dict(file=pin,recipe=_plain(recipe))
        self._identity=stable_id(self._metadata)


class DirectoryAssay:
    """Physical NPY seek reader, authenticated fixed-size original data leaves."""
    def __init__(self, directory, *, limits=None, ledger=None):
        self.limits = limits or Limits(); self.ledger = ledger or Ledger()
        self.directory = Path(directory).resolve(strict=True)
        if not self.directory.is_dir() or self.directory.is_symlink():
            raise ValueError('Regular assay directory required')
        manifest = _json(self.directory/'assay.json', self.limits.max_artifact_bytes)
        keys = {'schema','support_ids','gene_ids','measurement','missing','provenance','members','identity'}
        if type(manifest) is not dict or set(manifest) != keys or manifest['schema'] != ASSAY_SCHEMA:
            raise ValueError('Closed original assay manifest required')
        body = {k:v for k,v in manifest.items() if k != 'identity'}
        if stable_id(body) != manifest['identity']:
            raise ValueError('Assay identity mismatch')
        self.support_ids = checked_ids(manifest['support_ids'], 'original support')
        self.gene_ids = checked_ids(manifest['gene_ids'], 'original gene')
        self._axes=(self.support_ids,self.gene_ids)
        self._gene_lookup={g:i for i,g in enumerate(self.gene_ids)}
        self._invalid=False;self._pass_depth=0;self._pass_token=None
        self._leaf_cache=VerifiedLeafLRU(self.limits.max_assay_leaf_cache_bytes,self.ledger)
        if len(self.support_ids) > self.limits.max_supports or len(self.gene_ids) > self.limits.max_genes:
            raise ValueError('Original assay axes exceed limits')
        if (manifest['measurement'] != 'author_retained_catalogue_native_captured_integer_counts'
                or manifest['missing'] != 'NaN_iff_unobserved_explicit_stored_zero_is_observed'
                or set(manifest['members']) != {'counts','observed'}):
            raise ValueError('Exact native observation contract required')
        self._manifest = _plain(manifest); self._snapshots = {}
        self._ancestors=[]
        provenance=self._manifest['provenance']
        if type(provenance) is not dict:raise ValueError('Plain original assay provenance required')
        if provenance.get('kind')=='HER2ST_original_gzip_TSV_conversion':
            for name in ('image','selection','counts'):
                pin=provenance.get(name)
                if type(pin) is not dict or set(pin)!={'path','bytes','sha256'}:raise ValueError('Complete original source pins required')
                self._ancestors.append((pin,_stat(pin['path'])))
        self._manifest_record = _record(self.directory/'assay.json', self.ledger)
        expected_files = {'assay.json','counts.npy','observed.npy'}
        if {x.name for x in self.directory.iterdir()} != expected_files:
            raise ValueError('Unexpected/incomplete assay members')
        self.validate()

    @property
    def identity(self): self._check_live(); return self._manifest['identity']
    @property
    def metadata(self): return _plain(self._manifest)

    @property
    def in_pass(self):return self._pass_depth>0 and not self._invalid
    @property
    def pass_token(self):
        if not self.in_pass:raise ValueError('Actual original source pass required')
        return self._pass_token
    @property
    def leaf_cache_info(self):
        return dict(active=self._leaf_cache.active,resident_bytes=self._leaf_cache.resident_bytes,
                    peak_bytes=self._leaf_cache.peak_bytes,quota=self._leaf_cache.capacity,depth=self._pass_depth)

    def _invalidate(self):
        self._invalid=True;self._leaf_cache.deactivate()

    def _check_live(self):
        try:
            if self._invalid:raise ValueError('Invalidated original assay reader')
            if self.support_ids is not self._axes[0] or self.gene_ids is not self._axes[1]:
                raise ValueError('Original assay axes changed')
            for name, snapshot in self._snapshots.items():
                if _stat(self.directory/name) != snapshot:
                    raise ValueError('Assay source changed during controlled pass')
            for pin,snapshot in self._ancestors:
                if _stat(pin['path'])!=snapshot:raise ValueError('Original raw assay ancestor changed')
        except Exception:self._invalidate();raise

    def _validate_content(self):
        self._check_live()
        for pin,snapshot in self._ancestors:
            if _record(pin['path'],self.ledger)!=pin:raise ValueError('Original raw assay ancestor content changed')
        if _record(self.directory/'assay.json', self.ledger) != self._manifest_record:
            raise ValueError('Assay manifest changed')
        total = 0
        for name, dtype in (('counts','<f8'), ('observed','|b1')):
            spec = self._manifest['members'][name]
            required = {'file','bytes','sha256','dtype','shape','offset','data_bytes','leaf_bytes','leaves'}
            if (type(spec) is not dict or set(spec) != required or spec['file'] != name+'.npy'
                    or spec['dtype'] != np.dtype(dtype).str or spec['shape'] != [len(self.support_ids),len(self.gene_ids)]
                    or spec['leaf_bytes'] != _LEAF_BYTES):
                raise ValueError('Closed NPY member specification required')
            path = self.directory/spec['file']
            offset, size = _npy_header(path, spec['shape'], dtype, self.limits.max_store_bytes)
            if offset != spec['offset'] or size != spec['data_bytes'] or len(spec['leaves']) != (size+_LEAF_BYTES-1)//_LEAF_BYTES:
                raise ValueError('NPY leaf layout mismatch')
            if any(type(x) is not str or len(x) != 64 or any(c not in '0123456789abcdef' for c in x) for x in spec['leaves']):
                raise ValueError('Exact SHA256 leaves required')
            record = _record(path, self.ledger)
            if record['bytes'] != spec['bytes'] or record['sha256'] != spec['sha256']:
                raise ValueError('Original assay content mismatch')
            total += record['bytes']; self._snapshots[spec['file']] = _stat(path)
        if total > self.limits.max_store_bytes:
            raise ValueError('Assay aggregate store limit')
        self._snapshots['assay.json'] = _stat(self.directory/'assay.json')
        return self

    def validate(self):
        try:return self._validate_content()
        except Exception:self._invalidate();raise

    @contextmanager
    def pass_lease(self):
        """Nested original leases retain ONE immutable snapshot and bounded LRU."""
        self.validate()
        token=stable_id(dict(original=self._manifest['identity'],snapshots=self._snapshots,
                             ancestors=[(pin,snapshot) for pin,snapshot in self._ancestors]))
        if self._pass_depth and token!=self._pass_token:
            self._invalidate();raise ValueError('Enclosing original source snapshot changed')
        self._leaf_cache.activate(token);self._pass_token=token;self._pass_depth+=1
        self.ledger.add('original_assay_pass_entries')
        try:
            yield self
            # Every nested boundary still checks full raw/member hashes before
            # an enclosing optimizer transaction can be committed.
            self.validate();self.ledger.add('original_assay_pass_returns')
        except Exception:self._invalidate();self.ledger.add('original_assay_pass_failures');raise
        finally:
            self._pass_depth-=1
            if self._pass_depth==0:self._leaf_cache.deactivate();self._pass_token=None

    def _member_read(self, name, r0, r1, c0, c1, *, _outer_guarded=False):
        return read_verified_member(self,name,r0,r1,c0,c1,_outer_guarded=_outer_guarded)

    def read(self,row_start,row_stop,col_start,col_stop):
        _range(row_start,row_stop,len(self.support_ids),self.limits.row_block)
        _range(col_start,col_stop,len(self.gene_ids),self.limits.gene_block)
        if 9*(row_stop-row_start)*(col_stop-col_start) > self.limits.max_array_bytes:
            raise ValueError('Assay combined output limit before allocation')
        self._check_live(); self.ledger.add('assay_read_attempts')
        try:
            y=self._member_read('counts',row_start,row_stop,col_start,col_stop,_outer_guarded=True)
            mask=self._member_read('observed',row_start,row_stop,col_start,col_stop,_outer_guarded=True)
            _validate_values(y,mask); self._check_live()
        except Exception:
            self._invalidate();self.ledger.add('assay_read_failures'); raise
        self.ledger.add('assay_read_returns'); self.ledger.add('assay_logical_read_bytes',y.nbytes+mask.nbytes)
        self.ledger.add('assay_return_copy_bytes',y.nbytes+mask.nbytes)
        return torch.from_numpy(y.copy()),torch.from_numpy(mask.copy())


def write_assay(directory,Y,M,support_ids,gene_ids,limits,ledger):
    """Write invented fixtures, bounded row blocks; real TSV has its own adapter."""
    supports=checked_ids(support_ids,'original support'); genes=checked_ids(gene_ids,'original gene')
    if type(limits) is not Limits or type(ledger) is not Ledger:
        raise TypeError('Owned limits/ledger required')
    if (type(Y) is not torch.Tensor or type(M) is not torch.Tensor or Y.dtype != torch.float64
            or M.dtype != torch.bool or Y.device.type != 'cpu' or M.device.type != 'cpu'
            or Y.requires_grad or Y.shape != (len(supports),len(genes)) or M.shape != Y.shape):
        raise ValueError('Detached CPU64/bool fixture assay required')
    if len(supports)>limits.max_supports or len(genes)>limits.max_genes or 9*Y.numel()>limits.max_store_bytes:
        raise ValueError('Original fixture axes/store limit')
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=False)
    for name,value,dtype in (('counts',Y,'<f8'),('observed',M,'|b1')):
        with (directory/(name+'.npy')).open('xb') as stream:
            np.lib.format.write_array_header_1_0(stream,dict(descr=np.dtype(dtype).str,fortran_order=False,shape=tuple(Y.shape)))
            for r in range(0,len(supports),limits.row_block):
                y=Y[r:r+limits.row_block].detach().contiguous().numpy()
                mask=M[r:r+limits.row_block].detach().contiguous().numpy()
                _validate_values(y,mask)
                if y.nbytes+mask.nbytes>limits.max_array_bytes:
                    raise ValueError('Fixture write block limit')
                block=value[r:r+limits.row_block].detach().contiguous().numpy().astype(dtype,copy=False).tobytes()
                stream.write(block); ledger.add('source_write_bytes',len(block))
    return _finish_assay(directory,supports,genes,dict(kind='constructed_fixture'),limits,ledger)


def aligned_read(reader,start,stop,genes):
    """Requested-order owned result using a precomputed reader gene index."""
    genes=checked_ids(genes,'requested aligned gene')
    _range(start,stop,len(reader.support_ids),reader.limits.row_block)
    if len(genes)>reader.limits.gene_block or 9*(stop-start)*len(genes)>reader.limits.max_array_bytes:
        raise ValueError('Aligned assay block limit')
    y=torch.full((stop-start,len(genes)),float('nan'),dtype=torch.float64)
    mask=torch.zeros_like(y,dtype=torch.bool);lookup=reader._gene_lookup
    present=sorted((lookup[g],j) for j,g in enumerate(genes) if g in lookup)
    cursor=0
    while cursor<len(present):
        end=cursor+1
        while end<len(present) and present[end][0]==present[end-1][0]+1 and end-cursor<reader.limits.gene_block:end+=1
        block,observed=reader.read(start,stop,present[cursor][0],present[end-1][0]+1)
        columns=[j for _,j in present[cursor:end]];y[:,columns]=block;mask[:,columns]=observed;cursor=end
    reader.ledger.add('assay_alignment_copy_bytes',y.numel()*9)
    return y,mask


class HOnlySession:
    """Independent object graph with H cases only, no RNA accessor or payload."""
    def __init__(self,cases,*,limits,ledger):
        self.cases=MappingProxyType(dict(cases)); self.limits=limits; self.ledger=ledger
        self._active=[]; self._invalid=False
    def case(self,cid):
        if self._invalid: raise ValueError('Invalidated source session')
        result=self.cases[cid]; result._check_live(); return result
    @contextmanager
    def lease(self,case_ids,include_assays=False):
        if include_assays: raise ValueError('H-only session has no assay capability')
        ids=checked_ids(case_ids,'pass case')
        if self._invalid: raise ValueError('Invalidated source session')
        try:
            for cid in ids:self.case(cid).validate(self.ledger)
            self._active.append(frozenset(ids)); yield self
            for cid in ids:self.case(cid).validate(self.ledger)
        except Exception:
            self._invalid=True; self.ledger.add('source_pass_failures'); raise
        finally:
            if self._active and self._active[-1]==frozenset(ids):self._active.pop()
    def require_lease(self,cid):
        if self._invalid or not any(cid in x for x in self._active):
            raise ValueError('Active H source pass lease required')
        return self.case(cid)


class SourceSession(HOnlySession):
    def __init__(self,H_cases,assays,*,limits,ledger):
        if type(limits) is not Limits or type(ledger) is not Ledger:
            raise TypeError('Owned limits and ledger required')
        if limits.max_assay_leaf_cache_bytes>8*1024*1024:raise ValueError('At most8MiB immutable leaf quota per reader')
        items=list(H_cases.values()) if isinstance(H_cases,dict) else list(H_cases)
        if not items or any(type(x) is not HCase for x in items) or len({x.case_id for x in items})!=len(items):
            raise ValueError('Unique owned HCase objects required')
        super().__init__({x.case_id:x for x in items},limits=limits,ledger=ledger)
        self.assays=MappingProxyType(dict(assays)); self._assay_active=[];self._assay_frames=[]
        self._panel_caches={};self._native_plans={}
        if not set(self.assays)<=set(self.cases):raise ValueError('Assays require declared H cases')
        for cid,case in self.cases.items():
            if case.n_supports>limits.max_supports:raise ValueError('H support limit')
            case.validate(ledger)
            if cid in self.assays:
                assay=self.assays[cid]
                if type(assay) is not DirectoryAssay or assay.support_ids!=case.support_ids:
                    raise ValueError('Exact original assay/H support order required')
                assay.validate()
    @contextmanager
    def lease(self,case_ids,include_assays=True):
        ids=checked_ids(case_ids,'pass case')
        if type(include_assays) is not bool:raise TypeError('Explicit assay lease flag required')
        frame=None;active_added=False
        try:
            with super().lease(ids,include_assays=False):
                with ExitStack() as stack:
                    if include_assays:
                        for cid in ids:stack.enter_context(self.assays[cid].pass_lease())
                        frame=dict(ids=frozenset(ids),stack=stack,panels=set())
                        self._assay_frames.append(frame);self._assay_active.append(frozenset(ids));active_added=True
                        for cid in ids:
                            if cid in self._panel_caches:self._attach_panel(cid,frame)
                        self._record_reader_bound()
                    yield self
        except Exception:
            self._invalid=True;raise
        finally:
            if active_added:
                self._assay_active.pop()
                if not self._assay_frames or self._assay_frames[-1] is not frame:raise ValueError('Original pass stack mismatch')
                self._assay_frames.pop()
    def H_only(self):
        if self._invalid:raise ValueError('Invalidated source session')
        return HOnlySession(self.cases,limits=self.limits,ledger=self.ledger)
    def assay_block(self,cid,start,stop,gene_ids):
        if self._invalid or not any(cid in x for x in self._assay_active):
            raise ValueError('Active assay pass lease required')
        case=self.case(cid); genes=checked_ids(gene_ids,'panel gene')
        _range(start,stop,case.n_supports,self.limits.row_block)
        if len(genes)>self.limits.gene_block or 9*(stop-start)*len(genes)>self.limits.max_array_bytes:
            raise ValueError('Aligned assay block limit')
        # This branch precedes any original-axis lookup or alignment plan.
        cache=self._panel_caches.get(cid)
        if cache is not None and all(g in cache._gene_lookup for g in genes):
            if cache.H_identity!=case.identity:raise ValueError('Installed panel H ancestry changed')
            self.ledger.add('panel_cache_aligned_requests');return cache.aligned(start,stop,genes)
        return aligned_read(self.assays[cid],start,stop,genes)

    def _attach_panel(self,cid,frame):
        if cid not in frame['panels']:
            frame['stack'].enter_context(self._panel_caches[cid].pass_lease());frame['panels'].add(cid)

    def _record_reader_bound(self):
        active={cid for frame in self._assay_frames for cid in frame['ids']}
        panel={cid for frame in self._assay_frames for cid in frame['panels']}
        count=len(active)+len(panel)
        self.ledger.counts['assay_max_active_readers']=max(self.ledger.counts.get('assay_max_active_readers',0),count)
        self.ledger.counts['assay_max_active_leaf_quota_bytes']=max(self.ledger.counts.get('assay_max_active_leaf_quota_bytes',0),count*self.limits.max_assay_leaf_cache_bytes)
        self.ledger.event('assay_reader_admission',original_readers=len(active),panel_readers=len(panel),
            per_reader_leaf_quota_bytes=self.limits.max_assay_leaf_cache_bytes,
            maximum_declared_leaf_payload_bytes=count*self.limits.max_assay_leaf_cache_bytes,
            quota_scope='immutable_leaf_payload_not_process_RSS')

    @property
    def assay_resource_policy(self):
        return dict(original_readers=len(self.assays),maximum_installed_panel_readers=len(self.assays),
            maximum_total_readers=2*len(self.assays),per_reader_leaf_quota_bytes=self.limits.max_assay_leaf_cache_bytes,
            maximum_session_leaf_payload_bytes=2*len(self.assays)*self.limits.max_assay_leaf_cache_bytes,
            scope='reader_leaf_payload_only_not_all_process_memory')

    def original_blocks(self,cid,*,gene_ids=None,deadline=math.inf):
        if self._invalid or not any(cid in x for x in self._assay_active):raise ValueError('Active original assay pass required')
        original=self.assays[cid];case=self.case(cid)
        requested=None if gene_ids is None else tuple(sorted(checked_ids(gene_ids,'original requested gene set')))
        key=(cid,requested)
        if key not in self._native_plans:
            self._native_plans[key]=native_column_plan(original,requested,self.limits.gene_block)
            self.ledger.event('original_column_plan',case_id=cid,recipe=NATIVE_PLAN,
                original_identity=original.identity,requested_gene_set_identity=None if requested is None else stable_id(list(requested)),
                original_columns=len(original.gene_ids),coalesced_blocks=len(self._native_plans[key]))
        plan=self._native_plans[key];cache=self._panel_caches.get(cid)
        for r0 in range(0,case.n_supports,self.limits.row_block):
            r1=min(r0+self.limits.row_block,case.n_supports)
            for c0,c1 in plan:
                if self._invalid or not original.in_pass or not any(cid in x for x in self._assay_active):
                    raise ValueError('Active original assay pass required for every yielded block')
                check_deadline(deadline);self.case(cid);genes=original.gene_ids[c0:c1]
                if requested is not None and cache is not None and all(g in cache._gene_lookup for g in genes):
                    y,mask=cache.aligned(r0,r1,genes);self.ledger.add('original_blocks_via_panel_cache')
                else:y,mask=original.read(r0,r1,c0,c1)
                self.ledger.add('original_blocks_returned');yield r0,r1,genes,y,mask

    def install_panel_cache(self,case_ids,gene_ids,directory,*,deadline=math.inf):
        from .assay_cache import build_panel_cache,original_reader_identity,PANEL_RECIPE
        ids=checked_ids(case_ids,'panel cache case');genes=tuple(sorted(checked_ids(gene_ids,'panel cache gene set')))
        check_deadline(deadline)
        if self._invalid:raise ValueError('Invalidated source session')
        if not all(any(cid in x for x in self._assay_active) for cid in ids):
            with self.lease(ids,include_assays=True):
                return self.install_panel_cache(ids,genes,directory,deadline=deadline)
        result={};base=Path(directory)
        for cid in ids:
            check_deadline(deadline);case=self.case(cid);original=self.assays[cid]
            if cid in self._panel_caches:
                cache=self._panel_caches[cid]
                if cache.gene_ids!=genes or cache.H_identity!=case.identity:raise ValueError('One fixed panel gene SET/H binding per source case')
                cache.validate();self.ledger.add('panel_cache_binding_reuses')
            else:
                key=stable_id(dict(recipe=PANEL_RECIPE,case_id=cid,H_identity=case.identity,
                    original_reader=original_reader_identity(original),gene_ids=list(genes)))
                cache=build_panel_cache(base/key,original,case_id=cid,H_identity=case.identity,
                    gene_ids=genes,limits=self.limits,ledger=self.ledger,deadline=deadline)
                self._panel_caches[cid]=cache
                for frame in self._assay_frames:
                    if cid in frame['ids']:self._attach_panel(cid,frame)
            result[cid]=cache.identity
        self._record_reader_bound();return result
    def check_roles(self,B_case_ids,C_case_ids,held_case_ids):
        groups=[checked_ids(B_case_ids,'B role case')]
        for values in (C_case_ids,held_case_ids):
            values=tuple(values)
            groups.append(checked_ids(values,'optional role case') if values else ())
        flat=[x for group in groups for x in group]
        if len(flat)!=len(set(flat)) or any(x not in self.cases for x in flat):
            raise ValueError('Disjoint declared role case rosters required')
        owner={};aliases={}; images={};reported={}
        for role,ids in enumerate(groups):
            for cid in ids:
                case=self.case(cid)
                keys=[('patient',case.patient_id),('image',case.metadata['image']['sha256'])]
                keys += [('alias',x) for x in case.alias_ids]
                if case.source_id is not None and case.reported_patient_id is not None:
                    keys.append(('reported',case.source_id,case.reported_patient_id))
                for key in keys:
                    if key in owner and owner[key]!=role:raise ValueError('Known patient/source alias crosses B/C/held roles')
                    owner[key]=role
        return dict(B=list(groups[0]),C=list(groups[1]),held=list(groups[2]),
                    conservative_groups=stable_id(sorted((list(k),v) for k,v in owner.items())),
                    global_unknown_aliases='UNKNOWN_not_independence_proof')
