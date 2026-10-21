"""D293 bounded verified leaf snapshots and explicit aligned input caches.

Only immutable Python bytes enter an LRU, after authentication under an actual
original-source pass. This module is input execution, never fitted model state.
The panel schema is intentionally distinct from the original assay schema.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import math
import os

import numpy as np
import torch

from .contracts import canonical,checked_ids,check_deadline,stable_id

PANEL_SCHEMA='virtualst.native_response_optimized.aligned_assay_input.v002'
PANEL_RECIPE='canonical_selected_gene_set__all_original_supports__native_column_alignment.v002'
NATIVE_PLAN='native_contiguous_requested_columns.v002'


def _cache_directory(directory):
    """Owned cache paths may exceed Win32 MAX_PATH under nested learner seals."""
    path=Path(directory)
    if os.name=='nt':
        absolute=os.path.abspath(os.fspath(path))
        if not absolute.startswith('\\\\?\\'):
            absolute=('\\\\?\\UNC\\'+absolute[2:] if absolute.startswith('\\\\')
                      else '\\\\?\\'+absolute)
        path=Path(absolute)
    return path


class VerifiedLeafLRU:
    """A payload-byte quota, with aggregate current/peak gauges on one ledger."""
    def __init__(self,capacity,ledger):
        if type(capacity) is not int or not 1<=capacity<=8*1024*1024:raise ValueError('Immutable-leaf quota must be1..8MiB per reader')
        self.capacity=capacity;self.ledger=ledger;self._data=OrderedDict();self._bytes=0;self._token=None
        self.peak_bytes=0
    @property
    def resident_bytes(self):return self._bytes
    @property
    def active(self):return self._token is not None
    def _payload(self,change):
        self._bytes+=change
        if not 0<=self._bytes<=self.capacity:raise ValueError('Immutable leaf quota invariant')
        self.peak_bytes=max(self.peak_bytes,self._bytes)
        counts=self.ledger.counts
        current=counts.get('assay_leaf_cache_resident_bytes',0)+change
        if current<0:raise ValueError('Aggregate leaf payload accounting underflow')
        counts['assay_leaf_cache_resident_bytes']=current
        counts['assay_leaf_cache_peak_bytes']=max(counts.get('assay_leaf_cache_peak_bytes',0),current)
        counts['assay_leaf_cache_max_reader_payload_bytes']=max(counts.get('assay_leaf_cache_max_reader_payload_bytes',0),self._bytes)
    def activate(self,token):
        if type(token) is not str or not token:raise ValueError('Verified original-pass token required')
        if self._token is not None:
            if self._token!=token:raise ValueError('Cannot replace an enclosing immutable source snapshot')
            return
        self.clear();self._token=token;self.ledger.add('assay_leaf_cache_activations')
    def clear(self):
        amount=self._bytes;self._data.clear()
        if amount:self._payload(-amount)
    def deactivate(self):
        active=self.active;self.clear();self._token=None
        if active:self.ledger.add('assay_leaf_cache_deactivations')
    def get(self,key,loader):
        if not self.active:
            self.ledger.add('assay_leaf_cache_uncached_requests');return loader()
        if key in self._data:
            value=self._data.pop(key);self._data[key]=value
            self.ledger.add('assay_leaf_cache_hits');self.ledger.add('assay_leaf_cache_avoided_physical_bytes',len(value))
            return value
        self.ledger.add('assay_leaf_cache_misses');value=loader()
        if type(value) is not bytes:raise TypeError('Owned immutable bytes only in leaf cache')
        if len(value)<=self.capacity:
            while self._bytes+len(value)>self.capacity:
                _,old=self._data.popitem(last=False);self._payload(-len(old));self.ledger.add('assay_leaf_cache_evictions')
            self._data[key]=value;self._payload(len(value));self.ledger.add('assay_leaf_cache_admitted_bytes',len(value))
        else:self.ledger.add('assay_leaf_cache_oversize_bypasses')
        return value


def read_verified_member(reader,name,r0,r1,c0,c1,*,_outer_guarded=False):
    """Physical fixed-size leaves, or immutable admitted bytes from this pass."""
    if type(_outer_guarded) is not bool:raise TypeError('Explicit owned outer-read guard flag required')
    if not _outer_guarded:reader._check_live()
    spec=reader._manifest['members'][name];dtype=np.dtype(spec['dtype'])
    if (r1-r0)*(c1-c0)*dtype.itemsize>reader.limits.max_array_bytes:
        raise ValueError('Returned assay block limit before allocation')
    out=np.empty((r1-r0,c1-c0),dtype=dtype);stream=None
    def leaf_bytes(index):
        nonlocal stream
        reader._check_live()
        lo=index*spec['leaf_bytes'];amount=min(spec['leaf_bytes'],spec['data_bytes']-lo)
        if amount>reader.limits.max_array_bytes:raise ValueError('Physical assay leaf workspace exceeds limit')
        if stream is None:
            stream=(reader.directory/spec['file']).open('rb');reader.ledger.add('assay_member_opens')
        stream.seek(spec['offset']+lo);block=stream.read(amount)
        reader.ledger.add('assay_physical_read_bytes',len(block));reader.ledger.add('leaf_hash_attempts')
        if len(block)!=amount or sha256(block).hexdigest()!=spec['leaves'][index]:
            raise ValueError('Assay used leaf changed/truncated')
        reader._check_live();reader.ledger.add('leaf_hash_returns');reader.ledger.add('leaf_hash_bytes',len(block))
        return block
    try:
        for row in range(r0,r1):
            start=(row*len(reader.gene_ids)+c0)*dtype.itemsize;stop=(row*len(reader.gene_ids)+c1)*dtype.itemsize;parts=[]
            for leaf in range(start//spec['leaf_bytes'],(stop-1)//spec['leaf_bytes']+1):
                lo=leaf*spec['leaf_bytes']
                key=(name,spec['sha256'],leaf)
                block=reader._leaf_cache.get(key,lambda leaf=leaf:leaf_bytes(leaf))
                parts.append(block[max(start,lo)-lo:min(stop,lo+len(block))-lo])
            joined=b''.join(parts);reader.ledger.add('assay_slice_copy_bytes',len(joined))
            out[row-r0]=np.frombuffer(joined,dtype=dtype,count=c1-c0)
        # A cached hit reads immutable authenticated bytes. One bounded member
        # exit guard still rejects source/axis/cache mutation before any return;
        # physical misses additionally retain both live guards in leaf_bytes.
        if not _outer_guarded:reader._check_live()
        return out
    finally:
        if stream is not None:stream.close()


def native_column_plan(original,requested,gene_block):
    """Original-order coalescing; absent requested genes produce no fake block."""
    if requested is None:return tuple((c,min(c+gene_block,len(original.gene_ids))) for c in range(0,len(original.gene_ids),gene_block))
    genes=checked_ids(requested,'requested original gene set')
    selected=sorted(original._gene_lookup[g] for g in genes if g in original._gene_lookup)
    result=[];cursor=0
    while cursor<len(selected):
        end=cursor+1
        while end<len(selected) and selected[end]==selected[end-1]+1 and end-cursor<gene_block:end+=1
        result.append((selected[cursor],selected[end-1]+1));cursor=end
    return tuple(result)


def original_reader_identity(original):
    return stable_id(dict(schema=original.metadata['schema'],directory=str(original.directory),identity=original.identity))


class PanelCache:
    """A separate schema with original authority, all supports and canonical genes."""
    def __init__(self,directory,original,*,case_id,H_identity,limits,ledger,deadline=math.inf):
        from .source import _json,_plain,_record,_stat,_npy_header,_regular
        self.directory=_cache_directory(directory)
        if self.directory.is_symlink() or not self.directory.is_dir():raise ValueError('Regular panel cache directory required')
        self.directory=self.directory.resolve(strict=True);self.original=original;self.limits=limits;self.ledger=ledger
        self.case_id=case_id;self.H_identity=H_identity;self._invalid=False;self._pass_depth=0
        self._leaf_cache=VerifiedLeafLRU(limits.max_assay_leaf_cache_bytes,ledger)
        meta=_json(self.directory/'panel.json',limits.max_artifact_bytes)
        keys={'schema','recipe','case_id','H_identity','original_reader_identity','original_assay_identity',
              'original_gene_axis_identity','support_ids','gene_ids','raw_ancestry','members','identity'}
        if (type(meta) is not dict or set(meta)!=keys or meta['schema']!=PANEL_SCHEMA or meta['recipe']!=PANEL_RECIPE
                or stable_id({k:v for k,v in meta.items() if k!='identity'})!=meta['identity']):
            raise ValueError('Closed own aligned input-cache schema required')
        self._manifest=_plain(meta);self.support_ids=checked_ids(meta['support_ids'],'panel original support')
        self.gene_ids=checked_ids(meta['gene_ids'],'canonical panel gene')
        if self.gene_ids!=tuple(sorted(self.gene_ids)) or len(self.gene_ids)>limits.max_genes:
            raise ValueError('Canonical bounded panel gene axis required')
        self._axes=(self.support_ids,self.gene_ids);self._gene_lookup={g:i for i,g in enumerate(self.gene_ids)}
        self._meta_record=_record(self.directory/'panel.json',ledger);self._snapshots={}
        self._validate_binding();self.validate();self._scan_valid_values(deadline)
    @property
    def identity(self):self._check_live();return self._manifest['identity']
    @property
    def metadata(self):
        from .source import _plain
        return _plain(self._manifest)
    def _validate_binding(self):
        m=self._manifest
        if (self.case_id!=m['case_id'] or self.H_identity!=m['H_identity']
                or original_reader_identity(self.original)!=m['original_reader_identity']
                or self.original.identity!=m['original_assay_identity']
                or stable_id(list(self.original.gene_ids))!=m['original_gene_axis_identity']
                or self.support_ids!=self.original.support_ids
                or self.original.metadata['provenance']!=m['raw_ancestry']):
            raise ValueError('Panel cache original reader/support/H/raw ancestry mismatch')
    def _invalidate(self):
        self._invalid=True;self._leaf_cache.deactivate()
    def _scan_valid_values(self,deadline):
        """Validate once on explicit cache construction/reuse, never lease entry.

        Full immutable member hashes then preserve this native-domain fact.
        Reinterpreting a pre-existing C cache at each new learner's outer lease
        would cross its prediction-before-C-target barrier, so leases only hash.
        """
        from .source import _validate_values
        if not self.original.in_pass:raise ValueError('Original source pass required to admit numeric panel cache')
        temporary=not self._leaf_cache.active
        if temporary:self._leaf_cache.activate(stable_id(dict(panel=self.identity,original=self.original.pass_token)))
        try:
            for r0 in range(0,len(self.support_ids),self.limits.row_block):
                r1=min(r0+self.limits.row_block,len(self.support_ids))
                for c0 in range(0,len(self.gene_ids),self.limits.gene_block):
                    check_deadline(deadline);c1=min(c0+self.limits.gene_block,len(self.gene_ids))
                    y=read_verified_member(self,'counts',r0,r1,c0,c1)
                    mask=read_verified_member(self,'observed',r0,r1,c0,c1)
                    _validate_values(y,mask);self.ledger.add('panel_cache_domain_validated_entries',y.size)
            self._check_live()
        except Exception:self._invalidate();raise
        finally:
            if temporary:self._leaf_cache.deactivate()
    def _check_live(self):
        from .source import _stat
        try:
            if self._invalid:raise ValueError('Invalidated aligned input cache')
            self.original._check_live()
            if self.support_ids is not self._axes[0] or self.gene_ids is not self._axes[1]:raise ValueError('Panel axes changed')
            for name,snapshot in self._snapshots.items():
                if _stat(self.directory/name)!=snapshot:raise ValueError('Panel cache changed during original pass')
        except Exception:self._invalidate();raise
    def validate(self):
        from .source import _record,_stat,_npy_header,_LEAF_BYTES
        self._check_live();self._validate_binding();self.original.validate()
        try:
            if _record(self.directory/'panel.json',self.ledger)!=self._meta_record:raise ValueError('Panel manifest changed')
            if set(self._manifest['members'])!={'counts','observed'}:raise ValueError('Closed panel member set required')
            if {p.name for p in self.directory.iterdir()}!={'panel.json','counts.npy','observed.npy'}:raise ValueError('Unexpected/incomplete panel cache members')
            total=0
            for name,dtype in (('counts','<f8'),('observed','|b1')):
                spec=self._manifest['members'][name]
                keys={'file','bytes','sha256','dtype','shape','offset','data_bytes','leaf_bytes','leaves'}
                if (type(spec) is not dict or set(spec)!=keys or spec['file']!=name+'.npy'
                        or spec['dtype']!=np.dtype(dtype).str or spec['shape']!=[len(self.support_ids),len(self.gene_ids)]
                        or spec['leaf_bytes']!=_LEAF_BYTES):raise ValueError('Exact bounded panel NPY member required')
                path=self.directory/spec['file'];offset,size=_npy_header(path,spec['shape'],dtype,self.limits.max_store_bytes)
                if offset!=spec['offset'] or size!=spec['data_bytes'] or len(spec['leaves'])!=(size+_LEAF_BYTES-1)//_LEAF_BYTES:
                    raise ValueError('Panel data-leaf layout mismatch')
                if any(type(x) is not str or len(x)!=64 or any(c not in '0123456789abcdef' for c in x) for x in spec['leaves']):
                    raise ValueError('Exact panel leaf digests required')
                rec=_record(path,self.ledger);total+=rec['bytes']
                if rec['bytes']!=spec['bytes'] or rec['sha256']!=spec['sha256']:raise ValueError('Panel cache member content mismatch')
                self._snapshots[spec['file']]=_stat(path)
            if total>self.limits.max_store_bytes:raise ValueError('Panel aggregate store limit')
            self._snapshots['panel.json']=_stat(self.directory/'panel.json')
        except Exception:self._invalidate();raise
        return self
    @contextmanager
    def pass_lease(self):
        if not self.original.in_pass:raise ValueError('Panel cache requires actual original source pass')
        self.validate();token=stable_id(dict(panel=self.identity,original=self.original.pass_token))
        self._leaf_cache.activate(token);self._pass_depth+=1
        try:
            yield self;self.validate()
        except Exception:self._invalidate();raise
        finally:
            self._pass_depth-=1
            if self._pass_depth==0:self._leaf_cache.deactivate()
    def read(self,r0,r1,c0,c1):
        from .source import _range,_validate_values
        if not self.original.in_pass or self._pass_depth<1:raise ValueError('Active original and aligned-cache pass required')
        _range(r0,r1,len(self.support_ids),self.limits.row_block);_range(c0,c1,len(self.gene_ids),self.limits.gene_block)
        if 9*(r1-r0)*(c1-c0)>self.limits.max_array_bytes:raise ValueError('Panel read allocation limit')
        self._check_live();self.ledger.add('assay_read_attempts');self.ledger.add('panel_read_attempts')
        try:
            y=read_verified_member(self,'counts',r0,r1,c0,c1,_outer_guarded=True)
            mask=read_verified_member(self,'observed',r0,r1,c0,c1,_outer_guarded=True)
            _validate_values(y,mask);self._check_live()
        except Exception:self._invalidate();self.ledger.add('assay_read_failures');raise
        self.ledger.add('assay_read_returns');self.ledger.add('panel_read_returns');self.ledger.add('assay_logical_read_bytes',y.nbytes+mask.nbytes)
        self.ledger.add('assay_return_copy_bytes',y.nbytes+mask.nbytes)
        return torch.from_numpy(y.copy()),torch.from_numpy(mask.copy())
    def aligned(self,r0,r1,genes):
        genes=checked_ids(genes,'requested cached genes')
        if not all(g in self._gene_lookup for g in genes):raise ValueError('Requested gene outside installed panel cache')
        from .source import aligned_read
        return aligned_read(self,r0,r1,genes)


def build_panel_cache(directory,original,*,case_id,H_identity,gene_ids,limits,ledger,deadline):
    """Native bounded conversion or exact reuse, under the original pass."""
    from .source import (_new_npy,_seal_npy,_plain,_validate_values)
    check_deadline(deadline)
    if not original.in_pass:raise ValueError('Actual original lease required before cache build')
    genes=tuple(sorted(checked_ids(gene_ids,'panel gene set')))
    if len(genes)>limits.max_genes or 9*len(original.support_ids)*len(genes)>limits.max_store_bytes:
        raise ValueError('Panel axes/store limit before allocation')
    destination=_cache_directory(directory)
    if destination.exists():
        cache=PanelCache(destination,original,case_id=case_id,H_identity=H_identity,limits=limits,ledger=ledger,deadline=deadline)
        if cache.gene_ids!=genes:raise ValueError('Reused panel gene-set mismatch')
        ledger.add('panel_cache_reuses');return cache
    destination.mkdir(parents=True,exist_ok=False);ledger.add('panel_cache_build_attempts')
    shape=(len(original.support_ids),len(genes));lookup={g:i for i,g in enumerate(genes)}
    yo=_new_npy(destination/'counts.npy',shape,'<f8',fill=float('nan'),limits=limits,ledger=ledger)
    mo=_new_npy(destination/'observed.npy',shape,'|b1',fill=False,limits=limits,ledger=ledger)
    plan=native_column_plan(original,genes,limits.gene_block)
    try:
        with (destination/'counts.npy').open('r+b') as ys,(destination/'observed.npy').open('r+b') as ms:
            for r0 in range(0,shape[0],limits.row_block):
                check_deadline(deadline);r1=min(r0+limits.row_block,shape[0])
                for c0,c1 in plan:
                    y,mask=original.read(r0,r1,c0,c1)
                    positions=[lookup[g] for g in original.gene_ids[c0:c1]]
                    values=y.numpy();observed=mask.numpy();_validate_values(values,observed)
                    # Bounded native blocks scatter to canonical cache columns;
                    # only the selected cache is written, never a whole NG array.
                    for j,position in enumerate(positions):
                        for i,row in enumerate(range(r0,r1)):
                            check_deadline(deadline)
                            ys.seek(yo+(row*len(genes)+position)*8);ys.write(values[i,j:j+1].tobytes())
                            ms.seek(mo+row*len(genes)+position);ms.write(observed[i,j:j+1].tobytes())
                            ledger.add('panel_cache_alignment_write_bytes',9)
        original.validate();check_deadline(deadline)
        members={name:_seal_npy(destination/(name+'.npy'),shape,dtype,limits,ledger)
                 for name,dtype in (('counts','<f8'),('observed','|b1'))}
        meta=dict(schema=PANEL_SCHEMA,recipe=PANEL_RECIPE,case_id=case_id,H_identity=H_identity,
            original_reader_identity=original_reader_identity(original),original_assay_identity=original.identity,
            original_gene_axis_identity=stable_id(list(original.gene_ids)),support_ids=list(original.support_ids),gene_ids=list(genes),
            raw_ancestry=_plain(original.metadata['provenance']),members=members)
        meta['identity']=stable_id(meta);raw=canonical(meta)
        if len(raw)>limits.max_artifact_bytes or sum(x['bytes'] for x in members.values())+len(raw)>limits.max_store_bytes:
            raise ValueError('Panel cache metadata/store limit')
        with (destination/'panel.json').open('xb') as stream:stream.write(raw)
        ledger.add('panel_cache_metadata_write_bytes',len(raw));ledger.add('panel_cache_build_returns')
        return PanelCache(destination,original,case_id=case_id,H_identity=H_identity,limits=limits,ledger=ledger,deadline=deadline)
    except Exception:
        ledger.add('panel_cache_build_failures');ledger.unknown.append('Opaque partial cache I/O work after failure');raise
