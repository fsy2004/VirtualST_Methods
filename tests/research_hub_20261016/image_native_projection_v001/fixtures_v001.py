"""Invented small RGB/source fixtures; retained eight-channel backbone only.

Both local/context bank views have 197 tokens. Production embedding width is
768; this explicit fake width is 8. No original scientific payload is opened.
"""
from pathlib import Path
import importlib.util
import math

import numpy as np
from PIL import Image
import torch

from virtualst.native_response_optimized_v001.contracts import Limits, Ledger, file_record
from virtualst.native_response_optimized_v001.source import SourceSession, write_assay
from virtualst.native_response_optimized_v001.adapters import hcase_her2st
from virtualst.native_response_optimized_v001.imaging import ImageEngine

REPO = Path(__file__).resolve().parents[3]
RETAINED = REPO/'tests/native_response_optimized_v001/_fixtures.py'
_spec = importlib.util.spec_from_file_location('projection_retained_tiny', RETAINED)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
BASE = dict(_module.BASE)
factory = _module.factory
GENES = ('g0', 'g1', 'g2')


def limits():
    return Limits(row_block=2, gene_block=3, max_supports=16, max_genes=8,
                  max_view_bytes=32*1024**2, max_array_bytes=64*1024**2,
                  max_artifact_bytes=32*1024**2, max_store_bytes=64*1024**2)


def hcase(directory, case_id, patient, *, ordinal=0, n=3):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    yy, xx = np.meshgrid(np.arange(48), np.arange(80), indexing='ij')
    rgb = np.stack((30+(3*xx+ordinal*17+yy)%170,
                    40+(2*yy+ordinal*29+xx)%160,
                    50+(xx+yy*2+ordinal*11)%150), axis=2).astype(np.uint8)
    image = directory/(case_id+'.png'); Image.fromarray(rgb).save(image)
    selection = directory/(case_id+'_selection.tsv')
    coords = ((12, 12), (38, 24), (70, 40))[:n]
    selection.write_text('x\ty\tpixel_x\tpixel_y\n'+''.join(
        str(i)+'\t0\t'+str(x)+'\t'+str(y)+'\n' for i,(x,y) in enumerate(coords)), encoding='utf8')
    params = dict(case_id=case_id, patient_id=patient, source_id='invented_projection_only',
                  image=file_record(image), selection=file_record(selection),
                  side_pixels=16, component_ids=[0]*n)
    return hcase_her2st(params, limits=limits(), ledger=Ledger(), deadline=math.inf), params


def inputs(directory):
    """Four F slides, 3 groups, unequal row/mask counts and observed zero."""
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    cases=[]; stores={}; params={}; native={}
    roster=(('a0','A',3),('a1','A',2),('b0','B',3),('c0','C',3),('h0','H',3))
    for j,(cid,pid,n) in enumerate(roster):
        hc, pp = hcase(directory,cid,pid,ordinal=j,n=n)
        cases.append(hc); params[cid]=pp
        if cid=='h0': continue
        y=torch.tensor([[2+j,0,4],[1,3+j,2],[4,1,2+j]][:n],dtype=torch.float64)
        m=torch.ones_like(y,dtype=torch.bool)
        if cid=='a1': m[-1]=False
        if cid=='b0': m[1,1]=False
        if cid=='c0': m[:,2]=False
        y=torch.where(m,y,torch.full_like(y,float('nan')))
        order=(2,0,1) if j%2 else (0,1,2)
        stores[cid]=write_assay(directory/(cid+'_assay'),y[:,order],m[:,order],hc.support_ids,
                                tuple(GENES[i] for i in order),limits(),Ledger())
        native[cid]=(y,m,pid)
    session=SourceSession(cases,stores,limits=limits(),ledger=Ledger())
    return session,native,params


def engine():
    return ImageEngine(factory,device='cpu',base_reference=BASE,limits=limits(),ledger=Ledger())


def trusted_layout():
    shapes={'patch_embed.proj.weight':[8,3,16,16],'patch_embed.proj.bias':[8],
            'cls_token':[1,1,8],'pos_embed':[1,197,8],'norm.weight':[8],'norm.bias':[8]}
    for block in range(12):
        for name,shape in {'norm.weight':[8],'norm.bias':[8],
                           'fc.weight':[8,8],'fc.bias':[8]}.items():
            shapes['blocks.'+str(block)+'.'+name]=shape
    return {key:{'shape':shape,'dtype':'float32'} for key,shape in shapes.items()}


def block_factory(config, calls=None):
    """Independent tiny feature inventory; no module is built for this layout."""
    dictionary=1+6*(4*8)
    layout={name:dict(shape=shape,dtype='float64') for name,shape in {
        'C':[config.frozen_width,dictionary],'d':[config.frozen_width],
        'E':[config.learned_width,dictionary],'b':[config.learned_width]}.items()}
    for prefix in ('frozen_block','tail_block'):
        for name,shape in {'norm.weight':[8],'norm.bias':[8],
                           'fc.weight':[8,8],'fc.bias':[8]}.items():
            layout[prefix+'.'+name]=dict(shape=shape,dtype='float32')
    for prefix in ('frozen_norm','tail_norm'):
        for name in ('weight','bias'):layout[prefix+'.'+name]=dict(shape=[8],dtype='float32')
    def create():
        if calls is not None:calls.append('block_factory')
        backbone=factory()
        return backbone.blocks[11],backbone.norm
    create.architecture='constructed_fake'
    create.expected_feature_layout=layout
    return create
