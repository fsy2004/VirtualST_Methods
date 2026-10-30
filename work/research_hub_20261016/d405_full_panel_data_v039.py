"""Explicit F-only vectorized observed-count binding for the complete panel.

No I/O or source/model import occurs until load_fitting_counts is called.
Header availability is historical export/QC availability, not an RNA-free
genome definition. No panel or auxiliary selection occurs in this loader.
"""
import hashlib
import json
from pathlib import Path


def _sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def load_fitting_counts(full_h_field,case_id,*,allowed_training_cases,panel_path,
                        expected_panel_sha256,audit_path,expected_audit_sha256,
                        repository_root,authorization_id):
    """Load only an explicitly authorized fitting case, never infer its role.

    Existing converted arrays were independently compared elementwise with the
    author gzip table. Every actual array SHA is rechecked here before mmap.
    Count joins are by original spot and symbol keys, never positional Ensembl
    row numbers. Unobserved values remain NaN/false; observed zeros stay true.
    """
    import numpy as np
    import torch
    from work.research_hub_20261016.d405_full_h_fit_v039 import FullTrainingField
    allowed=tuple(allowed_training_cases)
    if (not authorization_id or case_id not in allowed or len(set(allowed))!=len(allowed)
            or not set(allowed).issubset(('A1','B1','C1','D1'))):
        raise ValueError('explicit authorized F fitting subset required BEFORE count reads')
    if (full_h_field.provider.material_scope!='EXACT_RETAINED_F_PREFIX'
            or full_h_field.provider.ancestry['case_id']!=case_id):
        raise ValueError('actual image and native count source identities differ')
    root=Path(repository_root).resolve()
    def owned(relative):
        p=(root/relative).resolve()
        if not p.is_relative_to(root):raise ValueError('input path outside sole repository')
        return p
    panel_file,audit_file=owned(panel_path),owned(audit_path)
    if _sha(panel_file)!=expected_panel_sha256 or _sha(audit_file)!=expected_audit_sha256:
        raise ValueError('panel/audit source bytes changed')
    panel=json.loads(panel_file.read_text(encoding='utf-8-sig'))
    audit=json.loads(audit_file.read_text(encoding='utf-8-sig'))
    genes=tuple(panel['genes'])
    if len(genes)!=panel['gene_count'] or len(set(genes))!=len(genes):raise ValueError('unique full target namespace')
    symbol_sha=hashlib.sha256(json.dumps(list(genes),separators=(',',':')).encode()).hexdigest()
    if symbol_sha!=panel['ordered_symbols_sha256']:raise ValueError('full target symbol identity')
    case=next(x for x in audit['cases'] if x['case_id']==case_id)
    audited_assay=case['converted_assay']
    assay_relative=audited_assay['metadata']['path']
    assay_file=owned(assay_relative)
    # Exact assay manifest itself was read/pinned by the independent F audit.
    expected=audited_assay['metadata']['sha256']
    if _sha(assay_file)!=expected:raise ValueError('assay namespace manifest changed')
    assay=json.loads(assay_file.read_text(encoding='utf-8-sig'))
    ids,source_genes=tuple(assay['support_ids']),tuple(assay['gene_ids'])
    if len(set(ids))!=len(ids) or len(set(source_genes))!=len(source_genes):raise ValueError('ambiguous native count keys')
    if set(ids)!=set(full_h_field.support_ids):raise ValueError('full native support universe changed')
    gene_map={g:i for i,g in enumerate(source_genes)};row_map={s:i for i,s in enumerate(ids)}
    if not set(genes).issubset(gene_map):raise ValueError('a target symbol is absent; do not replace by observed zero')
    rows=np.asarray([row_map[s] for s in full_h_field.support_ids]);columns=np.asarray([gene_map[g] for g in genes])
    arrays={};receipts={}
    for role in ('counts','observed'):
        record=assay['members'][role];path=owned(str((assay_file.parent/record['file']).relative_to(root)))
        if (record['sha256']!=audited_assay['files'][role]['sha256']
                or _sha(path)!=record['sha256']):raise ValueError('converted count/mask bytes changed')
        arrays[role]=np.load(path,mmap_mode='r',allow_pickle=False)
        if arrays[role].shape!=(len(ids),len(source_genes)):raise ValueError('actual converted array shape')
        receipts[role]=dict(sha256=record['sha256'],bytes=path.stat().st_size)
    y=np.full((len(rows),len(columns)),np.nan,dtype=np.float64);observed=np.zeros(y.shape,dtype=bool)
    for start in range(0,len(rows),64):
        ix=np.ix_(rows[start:start+64],columns)
        selected=np.asarray(arrays['counts'][ix],dtype=np.float64)
        mask=np.asarray(arrays['observed'][ix],dtype=bool)
        values=selected[mask]
        if not np.isfinite(values).all() or (values<0).any() or not np.equal(values,np.floor(values)).all():
            raise ValueError('observed exported native counts are not nonnegative finite integers')
        selected[~mask]=np.nan
        y[start:start+len(selected)]=selected;observed[start:start+len(mask)]=mask
    ancestry=dict(authorization_id=authorization_id,allowed_fitting_cases=list(allowed),case_id=case_id,
        source_unit='original HER2ST patient; not catalogue/cohort or STNet rehost',
        assay_manifest_sha256=_sha(assay_file),raw_export_audit_sha256=expected_audit_sha256,
        original_header_namespace='author retained gene symbols/locus labels',panel_sha256=expected_panel_sha256,
        ordered_symbols_sha256=symbol_sha,arrays=receipts,
        limitation='retained export/QC stage; no claim of unmeasured zeros, MAR, physical cells or clean confirmation')
    result=FullTrainingField(full_h_field,'HER2ST_2021_'+case_id[0],genes,
        torch.from_numpy(y),torch.from_numpy(observed),ancestry)
    result.validate()
    return result
