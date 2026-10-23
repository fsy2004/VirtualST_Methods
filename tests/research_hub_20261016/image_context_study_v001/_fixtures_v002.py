"""D342 workflow-only fixture repair; invented RGB/counts and retained Tiny.

ImageEngine.prepare releases its foundation after one pass.  Prepare every
fitting and held H-only scene together, then construct FitScene objects only
for the original fitting IDs.  The v001 fixture and production sources remain
byte-for-byte frozen.  This file grants no execution authority.
"""
from pathlib import Path
import math

import torch

from _fixtures_v001 import (BASE, GENES, factory, limits, make_hcase,
                             make_inputs, make_system, trusted_layout)
from virtualst.native_response_optimized_v001.contracts import Ledger
from virtualst.native_response_optimized_v001.imaging import ImageEngine


def make_workflow_system(directory, spec, *, session, held_ids):
    """One H-only prepare; fitting RNA is read only for the three fit cases."""
    from virtualst.image_context_measure_v002 import System, FitScene
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    lim = limits(); ledger = Ledger()
    engine = ImageEngine(factory, device='cpu', base_reference=BASE, limits=lim, ledger=ledger)
    system = System(engine, spec, architecture='constructed_fake')
    ids = tuple(cid for cid in session.cases if cid in ('a0', 'a1', 'b0'))
    held_ids = tuple(held_ids)
    if not held_ids or len(set(ids+held_ids)) != len(ids)+len(held_ids):
        raise ValueError('Disjoint nonempty held H-only IDs required')
    prepared = system.prepare(session.H_only(), ids+held_ids, directory/'bank', math.inf, k=2)
    scenes = prepared[:len(ids)]; held = prepared[len(ids):]
    cases = []
    with session.lease(ids):
        for scene in scenes:
            yy = []; mm = []
            for start in range(0, len(scene.support_ids), lim.row_block):
                y, m = session.assay_block(scene.case_id, start, min(start+lim.row_block, len(scene.support_ids)), GENES)
                yy.append(y); mm.append(m)
            cases.append(FitScene(scene, torch.cat(yy), torch.cat(mm), session.case(scene.case_id).patient_id))
    return system, scenes, cases, session, held
