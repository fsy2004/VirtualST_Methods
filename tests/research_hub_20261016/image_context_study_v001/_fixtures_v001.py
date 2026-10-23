"""Invented RGB/count fixtures. Source preparation is not execution authority.

The production image engine, RoleTail, source adapter, sparse graph and public
state interfaces are exercised. Only the retained eight-dimensional backbone
factory is a fixture. No real image, count, cached payload or weight is read.
"""
from pathlib import Path
import importlib.util
import math

import numpy as np
from PIL import Image
import torch

from virtualst.native_response_optimized_v001.contracts import Limits, Ledger, file_record
from virtualst.native_response_optimized_v001.source import SourceSession, HOnlySession, write_assay
from virtualst.native_response_optimized_v001.adapters import hcase_her2st
from virtualst.native_response_optimized_v001.imaging import ImageEngine

REPO = Path(__file__).resolve().parents[3]
_path = REPO/'tests/native_response_optimized_v001/_fixtures.py'
_spec = importlib.util.spec_from_file_location('d340_retained_tiny_fixture', _path)
_retained = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_retained)
BASE = dict(_retained.BASE)
factory = _retained.factory
GENES = ('g0', 'g1', 'g2')


def limits():
    return Limits(row_block=2, gene_block=4, max_supports=32, max_genes=16,
                  max_view_bytes=32*1024**2, max_array_bytes=128*1024**2,
                  max_artifact_bytes=32*1024**2, max_store_bytes=128*1024**2)


def make_hcase(directory, cid, patient, sign=1, source_id='invented_rgb_only'):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    yy, xx = np.meshgrid(np.arange(64), np.arange(256), indexing='ij')
    rgb = np.stack((40+(xx%19), 100+(yy%23), 150+((xx+yy)%17)), axis=2).astype(np.uint8)
    rgb[24:40, 112:128] = [230, 35, 45] if sign > 0 else [30, 40, 230]
    image = directory/(cid+'.png'); Image.fromarray(rgb).save(image)
    selection = directory/(cid+'_selection.tsv')
    selection.write_text('x\ty\tpixel_x\tpixel_y\n0\t0\t24\t32\n1\t0\t120\t32\n2\t0\t254\t2\n3\t0\t216\t50\n4\t0\t24\t52\n', encoding='utf-8')
    params = dict(case_id=cid, patient_id=patient, source_id=source_id,
                  image=file_record(image), selection=file_record(selection),
                  side_pixels=16, component_ids=[0, 0, 1, 2, 3])
    return hcase_her2st(params, limits=limits(), ledger=Ledger(), deadline=math.inf), params


def make_inputs(directory, include_held=False):
    """Three fit slides, two patients, unequal missingness, train-only assay map."""
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    lim = limits(); ledger = Ledger(); hcases = []; stores = {}; native = {}
    roster = [('a0', 'patient_A', 1), ('a1', 'patient_A', -1), ('b0', 'patient_B', -1)]
    if include_held:
        roster += [('h0', 'patient_H', 1), ('h1', 'patient_H', -1),
                   ('j0', 'patient_J', -1), ('k0', 'patient_K', 1)]
    for index, (cid, patient, sign) in enumerate(roster):
        hc, params = make_hcase(directory, cid, patient, sign,
                               source_id='invented_other_source' if cid == 'k0' else 'invented_rgb_only')
        hcases.append(hc)
        y = torch.tensor([[2.+index, 0., 3.], [float('nan'), 1.+index, 4.],
                          [1., 2., float('nan')], [0., 2., 3.], [1., float('nan'), 2.]], dtype=torch.float64)
        if cid == 'a1': y[2:] = float('nan')
        mask = torch.isfinite(y)
        native[cid] = dict(counts=y, observed=mask, patient_id=patient, params=params,
                           support_ids=hc.support_ids, genes=GENES, source_id=hc.source_id)
        if cid in ('a0', 'a1', 'b0'):
            order_genes = ('g2', 'g0', 'g1') if index % 2 else GENES
            order = [GENES.index(g) for g in order_genes]
            stores[cid] = write_assay(directory/(cid+'_assay'), y[:, order], mask[:, order],
                                      hc.support_ids, order_genes, lim, ledger)
    session = SourceSession(hcases, stores, limits=lim, ledger=ledger)
    return session, native


def make_system(directory, spec, session=None):
    from virtualst.image_context_measure_v002 import System, FitScene
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    if session is None: session, _ = make_inputs(directory/'inputs')
    lim = limits(); ledger = Ledger()
    engine = ImageEngine(factory, device='cpu', base_reference=BASE, limits=lim, ledger=ledger)
    system = System(engine, spec, architecture='constructed_fake')
    ids = tuple(cid for cid in session.cases if cid in ('a0', 'a1', 'b0'))
    scenes = system.prepare(session.H_only(), ids, directory/'bank', math.inf, k=2)
    cases = []
    with session.lease(ids):
        for scene in scenes:
            yy = []; mm = []
            for start in range(0, len(scene.support_ids), lim.row_block):
                y, m = session.assay_block(scene.case_id, start, min(start+lim.row_block, len(scene.support_ids)), GENES)
                yy.append(y); mm.append(m)
            cases.append(FitScene(scene, torch.cat(yy), torch.cat(mm), session.case(scene.case_id).patient_id))
    return system, scenes, cases, session


def trusted_layout():
    shapes = {'patch_embed.proj.weight': [8, 3, 16, 16], 'patch_embed.proj.bias': [8],
              'cls_token': [1, 1, 8], 'pos_embed': [1, 197, 8], 'norm.weight': [8], 'norm.bias': [8]}
    for block in range(12):
        for name, shape in {'norm.weight': [8], 'norm.bias': [8], 'fc.weight': [8, 8], 'fc.bias': [8]}.items():
            shapes['blocks.'+str(block)+'.'+name] = shape
    return {key: {'shape': shape, 'dtype': 'float32'} for key, shape in shapes.items()}
