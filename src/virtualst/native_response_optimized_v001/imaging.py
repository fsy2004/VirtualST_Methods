"""Own shared frozen prefix, bounded disk image bank and distinct role tails.

Numeric ROI sampling is ported from native_paradigm_v001.image_views without
its per-call full RGB hash wrapper. SourceSession owns the full-file pass lease;
the admitted JPEG/PNG is decoded once per case and never retained by ImageBank.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import math
import re

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from .contracts import (IMAGE_RECIPE, canonical, check_deadline, checked_ids,
                        stable_id, tensor_record)
from .source import HOnlySession, _json, _npy_header, _plain, _record, _stat

_BANK_SCHEMA='virtualst.native_response_optimized.image_bank.v001'
_RENDER=dict(recipe='native_support_centered_patch14_clipped_average_bilinear_geometry_v002',
    grid_hw=[14,14],output_hw=[224,224],context_scale=2,
    interpolation='bilinear',align_corners=False,device='cpu',dtype='float32',
    backend='torch.nn.functional.grid_sample',backend_version=str(torch.__version__),
    rgb_encoding='RGB_UINT8_0_255',normalization='(rgb/255-.5)/.5',
    white_padding='sample(rgb/255-1,zeros)+1_before_normalization',
    boxes='nominal_side_pixels_local__twice_side_context',
    weight_recipe='cell_intersection_clipped_bag_divided_by_clipped_bag_area_no_post_normalization',
    token_order='row_major_y_then_x',geometry=['log_native_mass','valid_fraction'],
    valid_fraction='product_axis_overlap_min_half_center_plus_min_half_extent_minus_center_divided_by_side',
    capture_kernel='UNKNOWN',physical_capture_claim=False)


def _state_record(module):
    return {name:tensor_record(value) for name,value in sorted(module.state_dict().items())}


def _versions(module):
    return tuple((name,id(v),v._version,bool(v.requires_grad),str(v.dtype),str(v.device))
        for name,v in list(module.named_parameters())+list(module.named_buffers()))


def _selected(name):return name.startswith(('blocks.11.','norm.'))


def _frozen_records(backbone):
    return {name:tensor_record(v) for name,v in sorted(backbone.state_dict().items()) if not _selected(name)}


def _roi_bounds(boxes,width,height):
    extents=[]
    for box in boxes:
        x0,y0,x1,y1=map(float,box);dx,dy=(x1-x0)/224.,(y1-y0)/224.
        extents.append((math.floor(x0+.5*dx-.5),math.floor(y0+.5*dy-.5),
                        math.floor(x1-.5*dx-.5)+2,math.floor(y1-.5*dy-.5)+2))
    return (max(0,min(width,min(b[0] for b in extents))),
            max(0,min(height,min(b[1] for b in extents))),
            max(0,min(width,max(b[2] for b in extents))),
            max(0,min(height,max(b[3] for b in extents))))


def _grid(box,width,height,origin):
    x0,y0,x1,y1=map(float,box);centers=torch.arange(224,dtype=torch.float32)+.5
    x=((x0-origin[0])+centers*((x1-x0)/224.))*(2./width)-1.
    y=((y0-origin[1])+centers*((y1-y0)/224.))*(2./height)-1.
    yy,xx=torch.meshgrid(y,x,indexing='ij');return torch.stack((xx,yy),dim=-1)


def _workspace(roi):
    x0,y0,x1,y1=roi
    return (x1-x0)*(y1-y0)*3*4*4+2*3*224*224*4*4+4*224*224*2*4


def _render(rgb,boxes,roi):
    x0,y0,x1,y1=roi
    if x1<=x0 or y1<=y0:return torch.ones((2,3,224,224),dtype=torch.float32)
    pixels=torch.from_numpy(np.array(rgb[y0:y1,x0:x1],copy=True)).permute(2,0,1).to(torch.float32)/255.
    grid=torch.stack([_grid(box,x1-x0,y1-y0,(x0,y0)) for box in boxes])
    sampled=F.grid_sample((pixels-1.)[None].expand(2,-1,-1,-1),grid,
        mode='bilinear',padding_mode='zeros',align_corners=False)+1.
    return ((sampled-.5)/.5).contiguous()


def render_rows(rgb,hcase,start,stop,*,limits,ledger,deadline):
    """Nominal-box sampling with stable v002 geometry and a full-source lease."""
    check_deadline(deadline);hcase._check_live()
    if (type(rgb) is not np.ndarray or rgb.dtype!=np.uint8 or rgb.ndim!=3
            or rgb.shape[2]!=3 or not rgb.flags.c_contiguous):
        raise ValueError('C-contiguous source RGB uint8 required')
    if (type(start) is not int or type(stop) is not int or not 0<=start<stop<=hcase.n_supports
            or stop-start>limits.row_block):raise ValueError('Bounded original view row range required')
    n=stop-start;width,height=rgb.shape[1],rgb.shape[0];side=hcase.side_pixels;half=side/2.
    # Owned package-internal slice avoids cloning the whole geometry per chunk.
    centers=hcase._centers[start:stop].clone().numpy()
    boxes=[];bags=[];areas=[];rois=[]
    for x,y in centers:
        if x<0 or y<0 or x>=width or y>=height:raise ValueError('Original centers outside source image')
        local=(x-half,y-half,x+half,y+half);context=(x-side,y-side,x+side,y+side)
        bag=(max(0.,local[0]),max(0.,local[1]),min(float(width),local[2]),min(float(height),local[3]))
        area=(bag[2]-bag[0])*(bag[3]-bag[1])
        if not math.isfinite(area) or area<=0:raise ValueError('Positive clipped native image-bag area required')
        boxes.append((local,context));bags.append(bag);areas.append(area);rois.append(_roi_bounds((local,context),width,height))
    # Returned views, concatenation/device copies and conservative live ROI work.
    work=3*2*n*3*224*224*4+n*(196+8)*8+max(map(_workspace,rois))
    if work>limits.max_view_bytes:raise ValueError('IMAGE_VIEW_LIMIT before allocation/render')
    local_views=torch.empty((n,3,224,224),dtype=torch.float32);context_views=torch.empty_like(local_views)
    weights=torch.zeros((n,196),dtype=torch.float64);geometry=torch.empty((n,2),dtype=torch.float64)
    for row,((local,context),bag,area,roi) in enumerate(zip(boxes,bags,areas,rois)):
        check_deadline(deadline);rendered=_render(rgb,(local,context),roi)
        local_views[row].copy_(rendered[0]);context_views[row].copy_(rendered[1])
        for iy in range(14):
            y0,y1=local[1]+side*iy/14.,local[1]+side*(iy+1)/14.
            oy=max(0.,min(y1,bag[3])-max(y0,bag[1]))
            for ix in range(14):
                x0,x1=local[0]+side*ix/14.,local[0]+side*(ix+1)/14.
                ox=max(0.,min(x1,bag[2])-max(x0,bag[0]));weights[row,iy*14+ix]=ox*oy/area
        mass=math.fsum(weights[row].tolist())
        if not math.isfinite(mass) or abs(mass-1)>1e-12:raise ValueError('Native image-bag mass failed')
        # Algebraically identical image intersection fractions, with no large
        # endpoint subtraction. Interior axes give half+half == side exactly.
        x,y=centers[row]
        fx=(min(half,x)+min(half,width-x))/side
        fy=(min(half,y)+min(half,height-y))/side
        geometry[row]=torch.tensor((math.log(float(weights[row].sum())),fx*fy),dtype=torch.float64)
        ledger.add('render_calls');ledger.add('render_ROI_bytes',(roi[2]-roi[0])*(roi[3]-roi[1])*3)
    rgb_means=torch.cat((local_views.to(torch.float64).mean((2,3)),context_views.to(torch.float64).mean((2,3))),dim=1)
    ledger.add('render_returned_view_bytes',local_views.numel()*8)
    ledger.event('render_batch',case_id=hcase.case_id,start=start,stop=stop,known_workspace_bytes=work,
                 resident_rgb_bytes=rgb.nbytes,RSS_status='UNKNOWN_payload_formula_only')
    return local_views,context_views,weights,geometry,rgb_means


@dataclass(frozen=True)
class ImageChunk:
    case_id:str
    start:int
    stop:int
    local:torch.Tensor
    context:torch.Tensor
    weights:torch.Tensor
    geometry:torch.Tensor
    rgb:torch.Tensor
    image_identity:str
    _records:dict
    def validate(self,embedding_dim):
        n=self.stop-self.start
        shapes=dict(local=(n,197,embedding_dim),context=(n,197,embedding_dim),weights=(n,196),geometry=(n,2),rgb=(n,6))
        for name,shape in shapes.items():
            v=getattr(self,name);dtype=torch.float32 if name in ('local','context') else torch.float64
            if (type(v) is not torch.Tensor or v.device.type!='cpu' or v.dtype!=dtype
                    or tuple(v.shape)!=shape or v.requires_grad or not bool(torch.isfinite(v).all())
                    or tensor_record(v)!=self._records[name]):raise ValueError('Owned image chunk changed')
        if bool((self.weights<0).any()) or not torch.allclose(self.weights.sum(1),torch.ones(n,dtype=torch.float64),atol=1e-12,rtol=0):
            raise ValueError('Native weight mass mismatch')
        if bool(((self.geometry[:,1]<0)|(self.geometry[:,1]>1)).any()):raise ValueError('Invalid native valid fraction')
        return self


class RoleTail(nn.Module):
    """Only block11/norm are owned; context remains the frozen prefix CLS."""
    def __init__(self,block,norm,*,image_spec,device,trainable,ledger):
        super().__init__();self.block=deepcopy(block);self.norm=deepcopy(norm)
        self.compute_device=torch.device(device);self._image_spec=_plain(image_spec);self._ledger=ledger
        self.to(device=self.compute_device,dtype=torch.float32);self.requires_grad_(trainable);self.eval()
    @property
    def spec(self):return dict(schema='virtualst.native_response_optimized.role_tail.v001',
        image_spec=_plain(self._image_spec),state_spec=_plain(self._image_spec['tail_state_spec']))
    def train(self,mode=True):super().train(False);return self
    def tokens(self,chunk):
        if type(chunk) is not ImageChunk:raise TypeError('Owned ImageChunk required')
        chunk.validate(self._image_spec['embedding_dim'])
        if chunk.image_identity!=stable_id(self._image_spec):raise ValueError('Image chunk/base recipe mismatch')
        if any(p.dtype!=torch.float32 or p.device!=self.compute_device for p in self.parameters()):
            raise ValueError('Explicit image tail dtype/device changed')
        self.eval();self._ledger.add('tail_attempts');self._ledger.add('tail_transfer_bytes',chunk.local.numel()*4)
        value=self.norm(self.block(chunk.local.to(self.compute_device)))
        if value.shape!=chunk.local.shape or value.dtype!=torch.float32 or not bool(torch.isfinite(value).all()):
            raise ValueError('Finite complete197 late tokens required')
        self._ledger.add('tail_returns');self._ledger.add('tail_view_forwards',len(value))
        self._ledger.add('tail_to_head_bytes',value.numel()*8)
        return value.to(device='cpu',dtype=torch.float64)
    def forward(self,chunk):
        local=self.tokens(chunk)[:,1:];weights=chunk.weights/chunk.weights.sum(1,keepdim=True)
        return torch.cat(((local*weights.unsqueeze(-1)).sum(1),chunk.context[:,0].to(torch.float64)),dim=1)


class ImageBank:
    def __init__(self,directory,session_H,*,limits,ledger):
        from types import MappingProxyType
        if type(session_H) is not HOnlySession:raise TypeError('Independent HOnlySession required')
        self.directory=Path(directory).resolve(strict=True);self._source=session_H;self.limits=limits;self.ledger=ledger
        meta=_json(self.directory/'bank.json',limits.max_artifact_bytes)
        if (type(meta) is not dict or set(meta)!={'schema','case_ids','image_spec','cases','shards','identity'}
                or meta['schema']!=_BANK_SCHEMA or stable_id({k:v for k,v in meta.items() if k!='identity'})!=meta['identity']):
            raise ValueError('Closed image-bank metadata required')
        self._meta=_plain(meta);self.case_ids=checked_ids(meta['case_ids'],'bank case')
        self.embedding_dim=meta['image_spec']['embedding_dim'];self._invalid=False
        # These bindings exist before the constructor's first strict validation.
        # Full verification can refresh stat snapshots only outside a live pass.
        self._binding=(self.directory,self._source,self.case_ids,self.embedding_dim,stable_id(self._meta))
        self._snapshots=MappingProxyType({});self._pass_frames=[]
        self._pass_token=None;self._pass_snapshots=None
        self._meta_record=_record(self.directory/'bank.json',ledger);self.validate()
    @property
    def image_spec(self):return _plain(self._meta['image_spec'])
    @property
    def identity(self):
        if self._invalid:raise ValueError('Invalidated image bank')
        return self._meta['identity']
    @property
    def in_pass(self):return bool(self._pass_frames) and not self._invalid
    @property
    def pass_token(self):
        if not self.in_pass:raise ValueError('Active authenticated image-bank pass required')
        return self._pass_token
    @property
    def pass_case_ids(self):
        if not self.in_pass:raise ValueError('Active authenticated image-bank pass required')
        return self._pass_frames[-1]['case_ids']
    def _check_binding(self):
        directory,source,ids,embedding,metadata=self._binding
        if (self._invalid or self.directory!=directory or self._source is not source
                or self.case_ids is not ids or self.embedding_dim!=embedding
                or stable_id(self._meta)!=metadata):
            raise ValueError('Image-bank metadata/axis/source binding changed')
    def _file_stat(self,name):
        self.ledger.add('imagebank_metadata_stat_entries')
        try:value=_stat(self.directory/name)
        except Exception:self.ledger.add('imagebank_metadata_stat_failures');raise
        self.ledger.add('imagebank_metadata_stat_returns');return value
    def _member_names(self):
        self.ledger.add('imagebank_directory_scan_entries')
        try:names={p.name for p in self.directory.iterdir()}
        except Exception:self.ledger.add('imagebank_directory_scan_failures');raise
        self.ledger.add('imagebank_directory_scan_returns');return names
    def _validate_live(self):
        # A private helper called without an admitted pass remains strict.
        if not self._pass_frames:return self._validate_full()
        self.ledger.add('imagebank_live_validation_entries')
        try:
            self._check_binding()
            if (self._snapshots is not self._pass_snapshots or not self._pass_token
                    or any(frame['token']!=self._pass_token for frame in self._pass_frames)):
                raise ValueError('Enclosing image-bank snapshot changed')
            for cid in self.case_ids:
                if self._source.case(cid).identity!=self._meta['cases'][cid]:
                    raise ValueError('Image-bank original source identity changed')
            for name,snapshot in self._pass_snapshots.items():
                if self._file_stat(name)!=snapshot:raise ValueError('Image-bank file changed during authenticated pass')
            if self._member_names()!=set(self._pass_snapshots):raise ValueError('Unexpected/incomplete bank members')
        except Exception:
            self._invalid=True;self.ledger.add('imagebank_live_validation_failures');raise
        self.ledger.add('imagebank_live_validation_returns');return self
    def _validate_full(self):
        from types import MappingProxyType
        self.ledger.add('imagebank_full_validation_entries')
        try:
            self._check_binding()
            active=bool(self._pass_frames)
            if active:self._validate_live()
            snapshots={};metadata_before=self._file_stat('bank.json')
            if _record(self.directory/'bank.json',self.ledger)!=self._meta_record:raise ValueError('Image-bank metadata changed')
            names={'bank.json'}
            if set(self._meta['cases'])!=set(self.case_ids) or set(self._meta['shards'])!=set(self.case_ids):raise ValueError('Complete bank roster required')
            for cid in self.case_ids:
                case=self._source.case(cid);case.validate(self.ledger)
                if case.identity!=self._meta['cases'][cid]:raise ValueError('Image-bank original source identity changed')
                end=0
                for shard in self._meta['shards'][cid]:
                    if (type(shard) is not dict or set(shard)!={'start','stop','members'}
                            or type(shard['start']) is not int or type(shard['stop']) is not int
                            or shard['start']!=end or not end<shard['stop']<=case.n_supports
                            or shard['stop']-end>self.limits.row_block):raise ValueError('Image-bank shard exact cover required')
                    end=shard['stop']
                    n=shard['stop']-shard['start'];e=self.embedding_dim
                    expected=dict(local=((n,197,e),'<f4'),context=((n,197,e),'<f4'),
                        weights=((n,196),'<f8'),geometry=((n,2),'<f8'),rgb=((n,6),'<f8'),descriptor=((n,3*e+8),'<f8'))
                    if set(shard['members'])!=set(expected):raise ValueError('Closed image-bank member set required')
                    for key,spec in shard['members'].items():
                        shape,dtype=expected[key]
                        if (type(spec) is not dict or set(spec)!={'file','bytes','sha256','shape','dtype'}
                                or spec['shape']!=list(shape) or spec['dtype']!=dtype
                                or type(spec['bytes']) is not int or spec['bytes']<1):raise ValueError('Exact image-bank shape/dtype metadata required')
                        name=spec['file']
                        if Path(name).name!=name or name in names:raise ValueError('Unique bounded image-bank member path required')
                        names.add(name);before=self._file_stat(name);rec=_record(self.directory/name,self.ledger)
                        if rec['bytes']!=spec['bytes'] or rec['sha256']!=spec['sha256']:raise ValueError('Image-bank shard changed')
                        _npy_header(self.directory/name,spec['shape'],spec['dtype'],self.limits.max_array_bytes)
                        after=self._file_stat(name)
                        if before!=after:raise ValueError('Image-bank shard changed during full verification')
                        snapshots[name]=after
                if end!=case.n_supports:raise ValueError('Complete native support roster required')
            if self._member_names()!=names:raise ValueError('Unexpected/incomplete bank members')
            snapshots['bank.json']=self._file_stat('bank.json')
            if snapshots['bank.json']!=metadata_before:raise ValueError('Image-bank metadata changed during full verification')
            if active:
                if snapshots!=dict(self._pass_snapshots):raise ValueError('Enclosing image-bank snapshot changed')
                self._validate_live()
            else:self._snapshots=MappingProxyType(snapshots)
        except Exception:
            self._invalid=True;self.ledger.add('imagebank_full_validation_failures');raise
        self.ledger.add('imagebank_full_validation_returns');return self
    def validate(self):
        return self._validate_live() if self._pass_frames else self._validate_full()
    def verify_checkpoint(self):
        """Force complete original-H and bank hashes, including inside a pass."""
        self.ledger.add('imagebank_checkpoint_entries')
        try:result=self._validate_full()
        except Exception:self.ledger.add('imagebank_checkpoint_failures');raise
        self.ledger.add('imagebank_checkpoint_returns');return result
    @contextmanager
    def lease(self,case_ids=None):
        """One full-bank snapshot; nested numeric rosters may only narrow it."""
        self.ledger.add('imagebank_pass_entries');frame=None
        try:
            ids=(self._pass_frames[-1]['case_ids'] if self._pass_frames else self.case_ids) if case_ids is None else checked_ids(case_ids,'image pass case')
            if not set(ids)<=set(self.case_ids):raise ValueError('Image pass outside complete bank roster')
            if self._pass_frames:
                if not set(ids)<=set(self._pass_frames[-1]['case_ids']):raise ValueError('Nested image pass must be a subset of its enclosing roster')
                self._validate_live();self.ledger.add('imagebank_nested_pass_entries')
            else:
                self._validate_full();self._pass_snapshots=self._snapshots
                self._pass_token=stable_id(dict(bank=self.identity,directory=str(self.directory),
                    snapshots=dict(self._snapshots),original_H=self._meta['cases']))
            frame=dict(case_ids=tuple(ids),token=self._pass_token);self._pass_frames.append(frame)
            self.ledger.event('imagebank_pass_admission',case_ids=list(ids),snapshot_token=self._pass_token,depth=len(self._pass_frames))
            yield self
            if self._pass_frames[-1] is not frame:raise ValueError('Image-bank pass stack mismatch')
            if len(self._pass_frames)==1:self._validate_full()
            else:self._validate_live()
            self.ledger.add('imagebank_pass_returns')
        except BaseException:
            self._invalid=True;self.ledger.add('imagebank_pass_failures');raise
        finally:
            if frame is not None:
                if self._pass_frames and self._pass_frames[-1] is frame:self._pass_frames.pop()
                else:self._invalid=True;self._pass_frames.clear()
            if not self._pass_frames:self._pass_token=None;self._pass_snapshots=None
    def _read(self,spec,start,stop):
        path=self.directory/spec['file']
        offset,size=_npy_header(path,spec['shape'],spec['dtype'],self.limits.max_array_bytes)
        count=math.prod(spec['shape'][1:]);dtype=np.dtype(spec['dtype']);amount=(stop-start)*count*dtype.itemsize
        if 2*size+amount+offset>self.limits.max_array_bytes:raise ValueError('Image-bank physical leaf/copy allocation limit')
        self.ledger.add('imagebank_read_attempts')
        with path.open('rb') as stream:
            header=stream.read(offset);raw=stream.read(size)
            extra=stream.read(1)
        self.ledger.add('imagebank_read_bytes',len(header)+len(raw)+len(extra))
        digest=sha256();digest.update(header);digest.update(raw)
        if (extra or len(raw)!=size or len(header)+len(raw)!=spec['bytes']
                or digest.hexdigest()!=spec['sha256']):raise ValueError('Image-bank used leaf changed/truncated')
        self.ledger.add('leaf_hash_bytes',len(header)+len(raw));self.ledger.add('leaf_hash_returns')
        self.ledger.add('imagebank_read_returns')
        full=np.frombuffer(raw,dtype=dtype).reshape(tuple(spec['shape']))
        return torch.from_numpy(full[start:stop].copy())
    def _rows(self,cid,start,stop,names):
        if self._invalid:raise ValueError('Invalidated image bank')
        if self._pass_frames and cid not in self._pass_frames[-1]['case_ids']:
            self._invalid=True;raise ValueError('Numeric image read outside active pass roster')
        case=self._source.case(cid)
        if (cid not in self.case_ids or case.identity!=self._meta['cases'][cid] or type(start) is not int
                or type(stop) is not int or not 0<=start<stop<=case.n_supports or stop-start>self.limits.row_block):
            raise ValueError('Bounded complete-bank row range required')
        outputs={x:[] for x in names}
        try:
            for shard in self._meta['shards'][cid]:
                lo=max(start,shard['start']);hi=min(stop,shard['stop'])
                if hi<=lo:continue
                for name in names:outputs[name].append(self._read(shard['members'][name],lo-shard['start'],hi-shard['start']))
            case._check_live()
            return {k:torch.cat(v,dim=0) for k,v in outputs.items()}
        except Exception:self._invalid=True;raise
    def case_identity(self,cid):
        if self._invalid or cid not in self.case_ids:raise ValueError('Unknown/invalid image-bank case')
        expected=self._meta['cases'][cid]
        if self._source.case(cid).identity!=expected:raise ValueError('Image-bank original H identity changed')
        return expected
    def rows(self,cid,start,stop):
        values=self._rows(cid,start,stop,('local','context','weights','geometry','rgb'))
        return ImageChunk(cid,start,stop,**values,image_identity=stable_id(self.image_spec),
            _records={k:tensor_record(v) for k,v in values.items()}).validate(self.embedding_dim)
    def descriptor_rows(self,cid,start,stop):
        value=self._rows(cid,start,stop,('descriptor',))['descriptor']
        if value.shape!=(stop-start,3*self.embedding_dim+8) or value.dtype!=torch.float64 or not bool(torch.isfinite(value).all()):
            raise ValueError('Exact finite native image descriptor required')
        return value


class ImageEngine:
    def __init__(self,factory,*,device,base_reference,limits,ledger):
        selected=str(device)
        if selected!='cpu' and not re.fullmatch(r'cuda:[0-9]+',selected):raise ValueError('Explicit cpu or indexed cuda device required')
        if not callable(factory) or type(base_reference) is not dict or not base_reference:raise ValueError('Genuine factory and plain explicit base reference required')
        self.device=torch.device(selected);self.limits=limits;self.ledger=ledger;self._closed=False
        ledger.add('image_factory_requests');ledger.add('image_factory_attempts')
        try:backbone=factory()
        except Exception:
            ledger.add('image_factory_failures');ledger.unknown.append('Opaque factory partial work');raise
        ledger.add('image_factory_returns')
        required=('patch_embed','_pos_embed','patch_drop','norm_pre','norm')
        if (not isinstance(backbone,nn.Module) or any(not callable(getattr(backbone,x,None)) for x in required)
                or not isinstance(getattr(backbone,'blocks',None),(nn.ModuleList,nn.Sequential)) or len(backbone.blocks)!=12
                or getattr(backbone,'num_prefix_tokens',None)!=1 or type(getattr(backbone,'embed_dim',None)) is not int
                or backbone.embed_dim<1 or getattr(backbone.patch_embed,'num_patches',196)!=196):
            raise ValueError('Actual timm-style12block/196patch/oneCLS backbone required')
        if getattr(backbone,'constructed_fake',False) and base_reference.get('kind')!='constructed_fake':raise ValueError('Constructed provenance must be explicit')
        if hasattr(backbone,'_token_base_reference') and _plain(backbone._token_base_reference)!=_plain(base_reference):raise ValueError('Factory base reference mismatch')
        storage={}
        for name,p in backbone.named_parameters(remove_duplicate=False):
            key=(str(p.device),p.untyped_storage().data_ptr());storage.setdefault(key,set()).add(_selected(name))
        if any(len(x)>1 for x in storage.values()):raise ValueError('Frozen prefix and selected tail storage may not alias')
        self._backbone=backbone.to(device=self.device,dtype=torch.float32);self._backbone.requires_grad_(False);self._backbone.eval()
        if any(p.dtype!=torch.float32 or p.device!=self.device for p in self._backbone.parameters()):raise ValueError('Explicit image device32 required')
        self.embedding_dim=backbone.embed_dim
        # Own independent CPU templates survive full foundation release.
        self._block=deepcopy(backbone.blocks[11]).cpu();self._norm=deepcopy(backbone.norm).cpu()
        template=nn.Module();template.add_module('block',self._block);template.add_module('norm',self._norm)
        self._initial={k:v.detach().cpu().clone() for k,v in template.state_dict().items()}
        if set(self._initial)!=set(dict(template.named_parameters())) or list(template.named_buffers()):
            raise ValueError('Selected ViT block/norm recipe requires parameter-only state, no persistent/ephemeral buffers')
        ledger.add('image_tail_template_bytes',sum(v.numel()*v.element_size() for v in self._initial.values()))
        ledger.add('image_initial_tail_state_bytes',sum(v.numel()*v.element_size() for v in self._initial.values()))
        tail_specs={k:dict(shape=list(v.shape),dtype='float32') for k,v in self._initial.items()}
        if not tail_specs or any(v.dtype!=torch.float32 or not bool(torch.isfinite(v).all()) for v in self._initial.values()):
            raise ValueError('Finite nonempty float32 tail state required')
        prefix=_frozen_records(backbone);ledger.add('foundation_state_hash_bytes',sum(v.numel()*v.element_size() for v in backbone.state_dict().values()))
        self._image_spec=dict(schema='virtualst.native_response_optimized.image_spec.v001',recipe=IMAGE_RECIPE,
            embedding_dim=self.embedding_dim,blocks=12,prefix_tokens=1,spatial_tokens=196,
            prefix_boundary='complete197_before_block11',image_dtype='float32',head_dtype='float64',device=selected,
            base_reference=_plain(base_reference),frozen_prefix_identity=stable_id(prefix),
            initial_tail_identity=stable_id({k:tensor_record(v) for k,v in sorted(self._initial.items())}),
            tail_state_spec=tail_specs,render_recipe=_plain(_RENDER),context_recipe='frozen_context_prefix_CLS')
        self._prefix_records=prefix;self._backbone_versions=_versions(self._backbone)
        ledger.add('image_live_foundation_instances');ledger.add('image_parameter_transfer_bytes',sum(v.numel()*v.element_size() for v in backbone.state_dict().values()))
    @property
    def image_spec(self):return _plain(self._image_spec)
    @property
    def initial_tail_state(self):return {k:v.clone() for k,v in self._initial.items()}
    def _check_foundation(self,full=False):
        if self._closed or self._backbone is None:raise ValueError('Foundation released; prepare all required H cases in one pass or create a fresh engine')
        if self._backbone_versions!=_versions(self._backbone) or self._backbone.training:raise ValueError('Frozen foundation state/flags changed')
        if full:
            records=_frozen_records(self._backbone)
            self.ledger.add('foundation_state_hash_bytes',sum(v.numel()*v.element_size() for k,v in self._backbone.state_dict().items() if not _selected(k)))
            if records!=self._prefix_records:raise ValueError('Frozen foundation bytes changed')
    def new_tail(self,state=None,trainable=True):
        if type(trainable) is not bool:raise TypeError('Explicit image-tail trainability required')
        state=self.initial_tail_state if state is None else state
        if type(state) is not dict or set(state)!=set(self._initial):raise ValueError('Exact own block./norm. state keys required')
        for name,value in state.items():
            target=self._initial[name]
            if (type(value) is not torch.Tensor or value.device.type!='cpu' or value.dtype!=torch.float32
                    or value.shape!=target.shape or not bool(torch.isfinite(value).all())):raise ValueError('Invalid own image-tail state')
        tail=RoleTail(self._block,self._norm,image_spec=self.image_spec,device=self.device,trainable=trainable,ledger=self.ledger)
        tail.load_state_dict({k:v.clone() for k,v in state.items()},strict=True)
        # Explicitly prove role modules do not share parameter/buffer storage.
        original={v.untyped_storage().data_ptr() for v in list(self._block.parameters())+list(self._block.buffers())+list(self._norm.parameters())+list(self._norm.buffers())}
        if any(v.device.type=='cpu' and v.untyped_storage().data_ptr() in original for v in list(tail.parameters())+list(tail.buffers())):
            raise ValueError('Role tail must own distinct storage')
        self.ledger.add('role_tail_constructions');self.ledger.add('role_tail_parameter_bytes',sum(v.numel()*v.element_size() for v in tail.state_dict().values()))
        return tail
    def _prefix(self,views):
        self._check_foundation();self.ledger.add('prefix_batch_attempts');self.ledger.add('prefix_transfer_bytes',views.numel()*4)
        x=views.to(self.device)
        x=self._backbone.norm_pre(self._backbone.patch_drop(self._backbone._pos_embed(self._backbone.patch_embed(x))))
        for block in self._backbone.blocks[:11]:x=block(x)
        if x.shape!=(len(views),197,self.embedding_dim) or x.dtype!=torch.float32 or not bool(torch.isfinite(x).all()):raise ValueError('Finite complete197 prefix required')
        self._check_foundation();self.ledger.add('prefix_batch_returns');self.ledger.add('prefix_view_forwards',len(views))
        self.ledger.add('prefix_output_transfer_bytes',x.numel()*4)
        return x.detach().to('cpu').contiguous().clone()
    def close(self):
        if not self._closed:self._backbone=None;self._closed=True;self.ledger.add('image_foundation_releases')
    def prepare(self,session_H,case_ids,directory,deadline):
        if type(session_H) is not HOnlySession:raise TypeError('Independent HOnlySession required; no assay access')
        ids=checked_ids(case_ids,'image bank case');check_deadline(deadline);self._check_foundation(full=True)
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
        meta=dict(schema=_BANK_SCHEMA,case_ids=list(ids),image_spec=self.image_spec,cases={},shards={})
        reference=None;written=0
        try:
            reference=self.new_tail(trainable=False)
            with session_H.lease(ids):
                for case_index,cid in enumerate(ids):
                    case=session_H.require_lease(cid);meta['cases'][cid]=case.identity;meta['shards'][cid]=[]
                    check_deadline(deadline)
                    with Image.open(case.image_path) as image:
                        if image.format not in ('JPEG','PNG') or image.mode!='RGB' or image.getexif().get(274,1)!=1:
                            raise ValueError('Exact unrotated source JPEG/PNG RGB required')
                        decoded=image.width*image.height*3
                        if decoded*2>self.limits.max_array_bytes:raise ValueError('Resident JPEG/RGB decode limit before load')
                        image.load();rgb=np.array(image,dtype=np.uint8,order='C',copy=True)
                    rgb.flags.writeable=False
                    before_rgb=sha256(memoryview(rgb).cast('B')).hexdigest();self.ledger.add('decoded_RGB_hash_bytes',rgb.nbytes)
                    self.ledger.add('image_decodes');self.ledger.add('image_decoded_bytes',rgb.nbytes)
                    self.ledger.unknown.append('PIL decoder internal workspace/process peak not measured')
                    for start in range(0,case.n_supports,self.limits.row_block):
                        check_deadline(deadline);session_H.require_lease(cid);self._check_foundation()
                        stop=min(start+self.limits.row_block,case.n_supports)
                        local,context,weights,geometry,rgb_means=render_rows(rgb,case,start,stop,limits=self.limits,ledger=self.ledger,deadline=deadline)
                        with torch.no_grad():
                            all_tokens=self._prefix(torch.cat((local,context),dim=0));n=stop-start
                            values=dict(local=all_tokens[:n].clone(),context=all_tokens[n:].clone(),weights=weights,geometry=geometry,rgb=rgb_means)
                            chunk=ImageChunk(cid,start,stop,**values,image_identity=stable_id(self.image_spec),_records={k:tensor_record(v) for k,v in values.items()})
                            late=reference.tokens(chunk)[:,1:];normalized=weights/weights.sum(1,keepdim=True)
                            mean=(late*normalized.unsqueeze(-1)).sum(1)
                            variance=((late-mean.unsqueeze(1)).square()*normalized.unsqueeze(-1)).sum(1)
                            values['descriptor']=torch.cat((mean,(variance.clamp_min(0)+1e-12).sqrt(),
                                values['context'][:,0].to(torch.float64),rgb_means,geometry),dim=1).contiguous()
                        members={}
                        for name,value in values.items():
                            check_deadline(deadline);array=value.detach().contiguous().numpy()
                            if array.nbytes>self.limits.max_array_bytes:raise ValueError('Image shard allocation limit')
                            expected=array.nbytes+16384
                            if written+expected>self.limits.max_store_bytes:raise ValueError('Image-bank disk reservation limit')
                            filename=f'c{case_index:06d}_r{start:09d}_{name}.npy';path=directory/filename
                            with path.open('xb') as stream:np.lib.format.write_array(stream,array,allow_pickle=False)
                            record=_record(path,self.ledger);written+=record['bytes'];self.ledger.add('imagebank_write_bytes',record['bytes'])
                            members[name]=dict(file=filename,bytes=record['bytes'],sha256=record['sha256'],shape=list(array.shape),dtype=array.dtype.str)
                        meta['shards'][cid].append(dict(start=start,stop=stop,members=members))
                    if sha256(memoryview(rgb).cast('B')).hexdigest()!=before_rgb:raise ValueError('Resident RGB changed during source pass')
                    self.ledger.add('decoded_RGB_hash_bytes',rgb.nbytes);del rgb
                self._check_foundation(full=True);check_deadline(deadline)
            # Source end hashes complete before the final loadable metadata.
            meta['identity']=stable_id(meta);raw=canonical(meta)
            if len(raw)>self.limits.max_artifact_bytes or written+len(raw)>self.limits.max_store_bytes:raise ValueError('Image-bank metadata/disk limit')
            with (directory/'bank.json').open('xb') as stream:stream.write(raw)
            self.ledger.add('imagebank_metadata_write_bytes',len(raw))
            result=ImageBank(directory,session_H,limits=self.limits,ledger=self.ledger)
        except Exception:
            self.ledger.add('imagebank_prepare_failures');self.ledger.unknown.append('Opaque decoder/kernel partial work on failed image pass')
            raise
        finally:
            del reference;self.close()
        return result
