"""Bounded F-only panel materialization and delayed real held-count ingestion."""
from pathlib import Path


def panel_arrays(session, cid, genes):
    import numpy as np
    case = session.case(cid)
    y = np.empty((case.n_supports, len(genes)), dtype=np.float64)
    mask = np.empty(y.shape, dtype=np.bool_)
    with session.lease([cid]):
        for r in range(0, len(y), session.limits.row_block):
            end = min(r+session.limits.row_block, len(y))
            for g in range(0, len(genes), session.limits.gene_block):
                ge = min(g+session.limits.gene_block, len(genes))
                a, b = session.assay_block(cid, r, end, genes[g:ge])
                y[r:end, g:ge], mask[r:end, g:ge] = a, b
    return y, mask


def fit_scenes(scenes, hcases, assay_directories, genes, *, limits, ledger):
    import torch
    from ..native_response_optimized_v001.source import DirectoryAssay, SourceSession
    from ..image_context_measure_v002.contracts import FitScene
    ids = tuple(s.case_id for s in scenes)
    if set(ids) != set(assay_directories) or set(ids) != {c.case_id for c in hcases}:
        raise ValueError('F-only exact source scope required')
    readers = {cid: DirectoryAssay(path, limits=limits, ledger=ledger) for cid, path in assay_directories.items()}
    session = SourceSession(hcases, readers, limits=limits, ledger=ledger)
    out = []
    for scene in scenes:
        y, mask = panel_arrays(session, scene.case_id, genes)
        out.append(FitScene(scene, torch.from_numpy(y), torch.from_numpy(mask), session.case(scene.case_id).patient_id))
    return out


class OnceHeldTruth:
    """Construction retains file descriptors only; numeric readers open on call."""
    def __init__(self, files_by_id, genes, directory, *, limits, ledger, deadline):
        self.files = files_by_id
        self.genes = tuple(genes)
        self.directory = Path(directory)
        self.limits, self.ledger, self.deadline = limits, ledger, deadline
        self.called = False

    def __call__(self):
        if self.called:
            raise RuntimeError('Held truth already requested')
        self.called = True
        from ..native_response_optimized_v001.adapters import ingest_her2st
        from ..native_response_optimized_v001.source import DirectoryAssay, SourceSession
        result = {}
        for cid, files in self.files.items():
            output = self.directory/cid
            hcase, reader = ingest_her2st(files, output, limits=self.limits, ledger=self.ledger, deadline=self.deadline)
            session = SourceSession([hcase], {cid: reader}, limits=self.limits, ledger=self.ledger)
            y, mask = panel_arrays(session, cid, self.genes)
            result[cid] = {'counts': y, 'observed': mask, 'genes': self.genes,
                           'support_ids': hcase.support_ids, 'patient_id': hcase.patient_id}
        return result
