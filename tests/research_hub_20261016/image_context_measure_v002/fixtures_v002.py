"""NEW D336 same-input fixtures; reuse the retained eight-dimensional test backbone only.

The production ImageEngine/RoleTail/source adapters are never replaced. All RGB,
selections and RNA below are invented. Importing this file performs no fitting.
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
from virtualst.image_context_measure_v002 import MeasureSpec, System, FitScene

REPO = Path(__file__).resolve().parents[3]
_fixture_path = REPO/'tests/native_response_optimized_v001/_fixtures.py'
_fixture_spec = importlib.util.spec_from_file_location('d336_retained_backbone_fixture', _fixture_path)
_retained = importlib.util.module_from_spec(_fixture_spec)
_fixture_spec.loader.exec_module(_retained)
BASE = dict(_retained.BASE)
factory = _retained.factory
GENES = ('g0', 'g1', 'g2')


def limits():
    return Limits(row_block=2, gene_block=4, max_supports=32, max_genes=16,
                  max_view_bytes=32*1024**2, max_array_bytes=128*1024**2,
                  max_artifact_bytes=32*1024**2, max_store_bytes=128*1024**2)


def spec(mode='dynamic', programs=2, width=5):
    return MeasureSpec(feature_dim=16, genes=GENES, programs=programs, rank=2,
                       width=width, mode=mode, seed=332,
                       assay_id='invented_native_integer_counts',
                       feature_provenance='retained_Tiny_RGB_source_API',
                       area_unit='one_original_native_support_identity_A')


def make_hcase(directory, cid, patient, sign=1):
    directory=Path(directory);directory.mkdir(parents=True, exist_ok=True)
    yy,xx=np.meshgrid(np.arange(64),np.arange(256),indexing='ij')
    rgb=np.stack((40+(xx%19),100+(yy%23),150+((xx+yy)%17)),axis=2).astype(np.uint8)
    # Far outside query's local[16,32] and context[8,40] x ranges.
    rgb[24:40,112:128] = [230,35,45] if sign>0 else [30,40,230]
    image=directory/(cid+'.png');Image.fromarray(rgb).save(image)
    selection=directory/(cid+'_selection.tsv')
    selection.write_text('x\ty\tpixel_x\tpixel_y\n0\t0\t24\t32\n1\t0\t120\t32\n2\t0\t254\t2\n3\t0\t216\t50\n4\t0\t24\t52\n',encoding='utf-8')
    params=dict(case_id=cid, patient_id=patient, source_id='invented_rgb_only',
                image=file_record(image), selection=file_record(selection),
                side_pixels=16, component_ids=[0,0,1,2,3])
    return hcase_her2st(params,limits=limits(),ledger=Ledger(),deadline=math.inf),params


def make_system(directory, *, mode='dynamic', programs=2, width=5, learning=False):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    lim=limits();ledger=Ledger();hcases=[];stores={};counts={}
    roster=[('a0','patient_A',1),('b0','patient_B',-1)]
    if not learning:roster.append(('a1','patient_A',-1))
    for index,(cid,patient,sign) in enumerate(roster):
        hc,_=make_hcase(directory,cid,patient,sign);hcases.append(hc)
        if learning:
            y=torch.full((5,3),float('nan'),dtype=torch.float64)
            y[0]=torch.tensor([16.,4.,0.] if sign>0 else [4.,16.,0.],dtype=torch.float64)
        else:
            y=torch.tensor([[2.,0.,3.],[float('nan'),1.+index,4.],[1.,2.,float('nan')],
                            [0.,2.,3.],[1.,float('nan'),2.]],dtype=torch.float64)
            if cid=='a1':y[2:]=float('nan')
        m=torch.isfinite(y)
        source_genes=('g2','g0','g1') if index%2 else GENES
        order=[GENES.index(g) for g in source_genes]
        stores[cid]=write_assay(directory/(cid+'_assay'),y[:,order],m[:,order],hc.support_ids,source_genes,lim,ledger)
        counts[cid]=(y,m)
    session=SourceSession(hcases,stores,limits=lim,ledger=ledger)
    calls=[]
    def counted_factory():
        calls.append('initial_constructed_backbone')
        backbone=factory()
        with torch.no_grad(): backbone.patch_embed.proj.weight.add_(.013)
        return backbone
    engine=ImageEngine(counted_factory,device='cpu',base_reference=BASE,limits=lim,ledger=ledger)
    system=System(engine,spec(mode,programs,width),architecture='constructed_fake')
    scenes=system.prepare(session.H_only(),tuple(h.case_id for h in hcases),directory/'bank',math.inf,k=2)
    fitted=[]
    with session.lease(tuple(h.case_id for h in hcases)):
        for scene in scenes:
            ys=[];ms=[]
            for start in range(0,len(scene.support_ids),lim.row_block):
                y,m=session.assay_block(scene.case_id,start,min(start+lim.row_block,len(scene.support_ids)),GENES)
                ys.append(y);ms.append(m)
            fitted.append(FitScene(scene,torch.cat(ys),torch.cat(ms),session.case(scene.case_id).patient_id))
    return system,scenes,fitted,session,calls


def dense_neighbors(graph,n):
    p=torch.zeros((n,n),dtype=torch.float64)
    for row in range(n):
        for index,weight in zip(graph.indices[row].tolist(),graph.weights[row].tolist()):
            p[row,index]+=weight
    return p

def trusted_layout():
    """Independent static layout from the retained eight-dimensional fixture.

    No factory/constructor invocation is used to authorize saved shapes.
    """
    shapes={'patch_embed.proj.weight':[8,3,16,16], 'patch_embed.proj.bias':[8],
            'cls_token':[1,1,8], 'pos_embed':[1,197,8], 'norm.weight':[8], 'norm.bias':[8]}
    for block in range(12):
        for name,shape in {'norm.weight':[8],'norm.bias':[8],'fc.weight':[8,8],'fc.bias':[8]}.items():
            shapes['blocks.'+str(block)+'.'+name]=shape
    return {key:{'shape':shape,'dtype':'float32'} for key,shape in shapes.items()}