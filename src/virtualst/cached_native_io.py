"""Thin frozen-image/native-count seam, without historical supervised wrappers.

Feature loading never opens counts. Scoring labels require a completed prediction
seal. These workflow checks are not an adversarial access-control system.
"""
from dataclasses import dataclass
from pathlib import Path
import csv
import gzip
import hashlib
import json
import numpy as np
from .stagewise_native_risk import FixedFeatures, BaseReference
from .stagewise_native_risk.core import frozen


@dataclass(frozen=True)
class CachedCase:
    case_id: str
    group_id: str
    features: FixedFeatures
    spot_ids: tuple
    grid_xy: np.ndarray
    pixel_xy: np.ndarray


@dataclass(frozen=True)
class NativePanel:
    targets: np.ndarray
    mask: np.ndarray
    gene_ids: tuple
    row_ids: tuple
    audit: dict


def load_cached_case(feature_path, selection_path, case_id, group_id, base_reference):
    """Read image-only NPZ and reconcile its ordered native support geometry."""
    if not case_id or not group_id or not isinstance(base_reference, BaseReference):
        raise ValueError('explicit case/group/base identity required')
    with np.load(feature_path, allow_pickle=False) as data:
        values = np.asarray(data['embeddings'])
        spot_ids = tuple(str(v) for v in data['spot_ids'])
        grid = np.asarray(data['grid_xy'])
        pixel = np.asarray(data['pixel_xy'])
    with Path(selection_path).open(encoding='utf8') as handle:
        rows = list(csv.DictReader(handle, delimiter='\t'))
    selection_grid = np.array([[float(r['x']),float(r['y'])] for r in rows])
    selection_pixel = np.array([[float(r['pixel_x']),float(r['pixel_y'])] for r in rows])
    if (values.shape != (len(spot_ids),768) or grid.shape != (len(spot_ids),2)
            or pixel.shape != grid.shape or not np.isfinite(grid).all() or not np.isfinite(pixel).all()
            or not np.equal(grid,np.floor(grid)).all()
            or not np.array_equal(grid,selection_grid) or not np.array_equal(pixel,selection_pixel)):
        raise ValueError('raw cache and selection native geometry/order mismatch')
    canonical = tuple(f'{int(x)}x{int(y)}' for x,y in grid)
    if spot_ids != canonical or len(set(spot_ids)) != len(spot_ids):
        raise ValueError('unique explicit x-by-y native spot IDs required')
    feature_ids = tuple(f'kaiko_vitb16_{j:04d}' for j in range(768))
    row_ids = tuple(case_id + ':' + spot for spot in spot_ids)
    features = FixedFeatures(values,feature_ids,base_reference,row_ids)
    return CachedCase(case_id,group_id,features,spot_ids,frozen(grid),frozen(pixel))


def combine_cached_features(cases):
    if not cases:
        raise ValueError('nonempty case list required')
    first=cases[0].features
    if any(c.features.feature_ids != first.feature_ids or c.features.base_reference != first.base_reference for c in cases):
        raise ValueError('common raw descriptor/base identity required')
    return FixedFeatures(np.concatenate([c.features.values for c in cases]),first.feature_ids,
                         first.base_reference,tuple(r for c in cases for r in c.features.row_ids))


def _require_prediction_seal(seal_path, case_id):
    if seal_path is None:
        raise ValueError('score labels require the completed prediction seal')
    seal=json.loads(Path(seal_path).read_text(encoding='utf8'))
    if (seal.get('status') != 'PREDICTIONS_SEALED' or case_id not in seal.get('case_ids',[])
            or not seal.get('arms') or set(seal.get('files',{})) != set(seal['case_ids'])):
        raise ValueError('incomplete prediction seal')
    # Validate all declared prediction files, not merely this case, before labels.
    for entry in seal['files'].values():
        path=Path(entry['path'])
        if not path.is_absolute() or not path.is_file():
            raise ValueError('sealed prediction file must exist at its absolute path')
        digest=hashlib.sha256()
        with path.open('rb') as handle:
            for block in iter(lambda: handle.read(1024*1024),b''):
                digest.update(block)
        if digest.hexdigest() != entry['sha256']:
            raise ValueError('sealed prediction bytes changed')
    return seal


def read_native_panel(count_path, case, symbols, gene_ids, *, role='fit', prediction_seal=None):
    """Left-join selected raw-count columns to cached spot IDs, never row order.

    Missing native rows become NaN/false, not observed zero. Gene availability is
    fixed by the prospective panel; a missing or ambiguous requested header fails.
    """
    if role not in ('fit','score'):
        raise ValueError('explicit fit or score role required')
    if role == 'score':
        _require_prediction_seal(prediction_seal,case.case_id)
    symbols,gene_ids=tuple(symbols),tuple(gene_ids)
    if len(symbols) != len(gene_ids) or len(set(symbols)) != len(symbols) or len(set(gene_ids)) != len(gene_ids):
        raise ValueError('one-to-one stable gene/symbol panel required')
    path=Path(count_path)
    opener=gzip.open if path.suffix == '.gz' else open
    with opener(path,'rt',encoding='utf8') as handle:
        header=next(csv.reader(handle,delimiter='\t'))
    if any(header.count(g) != 1 for g in symbols):
        raise ValueError('requested panel absent or ambiguous in source count header')
    positions=[0]+[header.index(g) for g in symbols]
    import pandas as pd
    table=pd.read_csv(path,sep='\t',usecols=positions,index_col=0)
    table.index=table.index.astype(str)
    if table.index.duplicated().any() or not set(table.index).issubset(case.spot_ids):
        raise ValueError('count support IDs duplicate or lie outside cached native support')
    values=table.loc[:,list(symbols)].to_numpy(dtype=float)
    if (not np.isfinite(values).all() or (values<0).any()
            or not np.equal(values,np.floor(values)).all()):
        raise ValueError('selected native entries must be finite nonnegative raw integer counts')
    targets=np.full((len(case.spot_ids),len(symbols)),np.nan)
    mask=np.zeros(targets.shape,dtype=bool)
    lookup={spot:i for i,spot in enumerate(case.spot_ids)}
    selected=np.array([lookup[spot] for spot in table.index],dtype=int)
    targets[selected]=values; mask[selected]=True
    mask=np.frombuffer(mask.tobytes(),dtype=bool).reshape(mask.shape)
    missing=tuple(spot for spot in case.spot_ids if spot not in table.index)
    audit=dict(case_id=case.case_id,group_id=case.group_id,role=role,
               feature_rows=len(case.spot_ids),count_rows=len(table),missing_spot_ids=missing,
               observed_entries=int(mask.sum()),symbol_to_stable_id=dict(zip(symbols,gene_ids)),
               count_path=str(path),join='explicit cached-spot-ID left join',units='original native captured counts')
    return NativePanel(frozen(targets),mask,gene_ids,case.features.row_ids,audit)


def forward_program_scale(native_counts, mask, groups, gene_ids, source_control_mean):
    """F-only forward primal axis scaling, allowing zero/unsupported dimensions.

    All native genes stay in prediction/scoring. This map is not guaranteed
    invertible and must not be reused as an inverse/Jacobian conjugation.
    """
    counts,mask=np.asarray(native_counts,float),np.asarray(mask,bool)
    genes=tuple(gene_ids); groups=tuple(groups); source=np.asarray(source_control_mean,float)
    if counts.shape != mask.shape or counts.shape != (len(groups),len(genes)) or source.shape != (len(genes),):
        raise ValueError('forward geometry coordinate shapes')
    if not np.isfinite(counts[mask]).all() or (counts[mask]<0).any() or not np.isfinite(source).all() or (source<0).any():
        raise ValueError('finite nonnegative observed F counts and source controls required')
    unique=tuple(dict.fromkeys(groups))
    if not unique:
        raise ValueError('nonempty fitting groups required')
    means=[]
    for group in unique:
        rows=np.array([g==group for g in groups])
        means.append([float(counts[rows,j][mask[rows,j]].mean()) if mask[rows,j].any() else np.nan
                      for j in range(len(genes))])
    native=np.mean(np.asarray(means),axis=0)
    diagonal=np.zeros(len(genes)); unsupported={}
    for j,gene in enumerate(genes):
        if not np.isfinite(native[j]):
            unsupported[gene]='no_observed_native_entry_in_a_fitting_group'
        elif source[j] == 0:
            unsupported[gene]='zero_source_control_mean'
        else:
            diagonal[j]=native[j]/source[j]
            if native[j] == 0:
                unsupported[gene]='zero_native_fitting_mean'
    return frozen(diagonal),dict(gene_ids=genes,fit_groups=unique,
                                 native_means=[float(v) if np.isfinite(v) else None for v in native],
                                 source_control_means=source.tolist(),unsupported_dimensions=unsupported,
                                 rule='forward primal supported dimensions only; no inverse; all native genes retained')
