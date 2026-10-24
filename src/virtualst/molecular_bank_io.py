"""Measured count intake and explicit reference-to-native coordinate transport.

No acquisition, biological response fitting or inferred capture correction.
Reference conditions are paired group distributions, never paired single cells.
"""
from dataclasses import dataclass, asdict, field
from pathlib import Path
import json
import numpy as np
from .molecular_native_measure import MolecularBank
from .stagewise_native_risk.core import frozen


@dataclass(frozen=True)
class CountTable:
    values: np.ndarray
    row_ids: tuple
    gene_ids: tuple
    groups: tuple
    conditions: tuple
    states: tuple
    source_id: str
    matrix_location: str
    units: str = 'raw_counts'
    intake_audit: dict = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, 'values', frozen(self.values))
        for name in ('row_ids', 'gene_ids', 'groups', 'conditions', 'states'):
            ids = tuple(getattr(self, name))
            if any(not isinstance(v, str) or not v for v in ids):
                raise ValueError('nonempty string identities required: ' + name)
            object.__setattr__(self, name, ids)
        if (self.values.shape != (len(self.row_ids), len(self.gene_ids))
                or any(len(getattr(self, name)) != len(self.row_ids) for name in ('groups','conditions','states'))
                or len(set(self.row_ids)) != len(self.row_ids) or len(set(self.gene_ids)) != len(self.gene_ids)):
            raise ValueError('count matrix identity/shape')
        if (self.units != 'raw_counts' or not np.isfinite(self.values).all()
                or (self.values < 0).any() or not np.equal(self.values, np.floor(self.values)).all()):
            raise ValueError('explicit finite nonnegative integer raw_counts required; no normalized/contrast fallback')
        if not self.source_id or not self.matrix_location:
            raise ValueError('source and matrix identity required')


def read_10x_mtx(counts_path, genes_path, barcodes_path, annotation_path, *, source_id,
                 condition_label, barcode_column, group_column, state_column,
                 annotation_condition_column=None, gene_ids=None, max_dense_entries=1_000_000,
                 annotation_index_is_barcode=False, annotation_filters=None,
                 barcode_map=None, barcode_map_id=None):
    """Read local genes-by-cells MTX and explicitly join annotations by barcode.

    Gene TSV first column is the stable gene ID; second symbol is not substituted.
    Annotation columns and condition labels must be obtained from actual metadata.
    The caller may supply a predeclared panel before sparse-to-dense conversion.
    """
    import pandas as pd
    from scipy.io import mmread
    from scipy import sparse
    genes = pd.read_csv(genes_path, sep='\t', header=None, dtype=str)[0].tolist()
    barcodes = pd.read_csv(barcodes_path, sep='\t', header=None, dtype=str)[0].tolist()
    annotations = pd.read_csv(annotation_path, sep='\t', dtype=str,
                              index_col=0 if annotation_index_is_barcode else None)
    if annotation_index_is_barcode:
        if barcode_column in annotations.columns:
            raise ValueError('declared barcode index conflicts with an annotation column')
        annotations[barcode_column] = annotations.index.astype(str)
    if annotation_condition_column is not None:
        annotations = annotations[annotations[annotation_condition_column] == condition_label]
    if annotations[barcode_column].isna().any() or annotations[barcode_column].duplicated().any():
        raise ValueError('annotation barcode identity is missing/ambiguous within condition')
    annotations = annotations.set_index(barcode_column)
    if len(set(genes)) != len(genes) or len(set(barcodes)) != len(barcodes):
        raise ValueError('duplicate stable gene/barcode')
    joined_barcodes = barcodes
    if barcode_map is not None:
        if (not barcode_map_id or set(barcode_map) != set(barcodes)
                or len(set(barcode_map.values())) != len(barcodes)):
            raise ValueError('declared complete bijective barcode map and identity required')
        joined_barcodes = [barcode_map[b] for b in barcodes]
    if not set(joined_barcodes).issubset(annotations.index):
        raise ValueError('matrix barcodes lack explicit annotation join')
    joined = annotations.loc[joined_barcodes]
    keep = np.ones(len(barcodes), dtype=bool)
    for column, value in (annotation_filters or {}).items():
        keep &= joined[column].to_numpy() == value
    selected_barcodes = [b for b,k in zip(barcodes,keep) if k]
    if not selected_barcodes:
        raise ValueError('no cells satisfy declared metadata-only filters')
    joined = joined.iloc[np.flatnonzero(keep)]
    matrix = mmread(counts_path)
    if matrix.shape != (len(genes), len(barcodes)):
        raise ValueError('MTX gene/barcode shape mismatch')
    stored = matrix.data if sparse.issparse(matrix) else np.asarray(matrix).ravel()
    if (not np.isfinite(stored).all() or (stored < 0).any()
            or not np.equal(stored, np.floor(stored)).all()):
        raise ValueError('source matrix stored values must be finite nonnegative integer raw counts')
    intake_audit = dict(source_matrix_shape=list(matrix.shape), source_stored_entries=int(stored.size),
                        source_dtype=str(stored.dtype),
                        source_storage='sparse' if sparse.issparse(matrix) else 'dense',
                        source_value_checks='finite_nonnegative_integer',
                        scope='all parsed stored values; any implicit sparse zeros remain zeros; no second parse')
    selected = genes if gene_ids is None else list(gene_ids)
    indices = [genes.index(g) for g in selected]
    if len(indices) * len(selected_barcodes) > max_dense_entries:
        raise ValueError('explicit smaller panel/intake scope required before dense materialization')
    matrix = matrix.tocsr()[indices][:,keep].T if sparse.issparse(matrix) else np.asarray(matrix)[indices][:,keep].T
    values = matrix.toarray() if sparse.issparse(matrix) else matrix
    if joined[[group_column, state_column]].isna().any().any():
        raise ValueError('missing declared group/state annotation')
    intake_audit.update(selected_cells=len(selected_barcodes), selected_genes=len(selected),
                        barcode_map_id=barcode_map_id, condition_label=condition_label)
    return CountTable(values, tuple(condition_label + ':' + b for b in selected_barcodes), tuple(selected),
                      tuple(joined[group_column]), (condition_label,) * len(selected_barcodes), tuple(joined[state_column]),
                      source_id, str(Path(counts_path)) + ':genes_by_cells'
                      + ('' if barcode_map is None else '|barcode_map=' + str(barcode_map_id)),
                      intake_audit=intake_audit)


def read_h5ad_counts(path, *, matrix_location, group_column, condition_column, state_column, source_id,
                     gene_column=None, max_file_bytes=8_000_000):
    """Tiny local H5AD intake with an explicit raw-count location; never guesses X.

    Larger acquired files require a separately scoped extraction route. This
    helper deliberately does not promise backed-layer streaming semantics.
    """
    import anndata
    from scipy import sparse
    path = Path(path)
    if path.stat().st_size > max_file_bytes:
        raise ValueError('larger H5AD needs a separately scoped local extraction')
    adata = anndata.read_h5ad(path)
    if matrix_location == 'X':
        matrix, var = adata.X, adata.var
    elif matrix_location == 'raw/X':
        if adata.raw is None:
            raise ValueError('declared raw/X absent')
        matrix, var = adata.raw.X, adata.raw.var
    elif matrix_location.startswith('layers/'):
        key = matrix_location.split('/', 1)[1]
        if key not in adata.layers:
            raise ValueError('declared count layer absent')
        matrix, var = adata.layers[key], adata.var
    else:
        raise ValueError('explicit X,raw/X or layers/name required')
    values = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
    columns = adata.obs[[group_column, condition_column, state_column]]
    if columns.isna().any().any():
        raise ValueError('missing declared observation identity')
    genes = tuple(str(g) for g in (var.index if gene_column is None else var[gene_column]))
    return CountTable(values, tuple(str(r) for r in adata.obs_names), genes,
                      tuple(columns[group_column].astype(str)), tuple(columns[condition_column].astype(str)),
                      tuple(columns[state_column].astype(str)), source_id, str(path) + ':' + matrix_location)


def concatenate_counts(tables):
    first = tables[0]
    if any(t.gene_ids != first.gene_ids or t.source_id != first.source_id for t in tables):
        raise ValueError('common source and exact ordered panel required')
    return CountTable(np.concatenate([t.values for t in tables]),
                      tuple(v for t in tables for v in t.row_ids), first.gene_ids,
                      tuple(v for t in tables for v in t.groups), tuple(v for t in tables for v in t.conditions),
                      tuple(v for t in tables for v in t.states), first.source_id,
                      '|'.join(t.matrix_location for t in tables),
                      intake_audit={'parts':[t.intake_audit for t in tables]})


@dataclass(frozen=True)
class ReferenceScale:
    factor: float
    fit_groups: tuple
    control_label: str
    gene_ids: tuple
    control_totals: dict
    source_id: str
    target_total: float


def fit_reference_scale(table, fit_groups, control_label, target_total=1e4):
    """One global control-derived scale, fixed for ALL groups and conditions."""
    fit_groups = tuple(fit_groups)
    if not fit_groups or len(set(fit_groups)) != len(fit_groups):
        raise ValueError('nonempty unique fitting group IDs required')
    totals = {}
    for group in fit_groups:
        rows = np.array([g == group and c == control_label for g,c in zip(table.groups,table.conditions)])
        if not rows.any():
            raise ValueError('fitting group lacks measured control: ' + group)
        totals[group] = float(table.values[rows].sum(1).mean())
    mean_total = float(np.mean(list(totals.values()))) if totals else 0.
    if mean_total <= 0 or not np.isfinite(target_total) or target_total <= 0:
        raise ValueError('positive fitting-control total and target scale required')
    return ReferenceScale(target_total / mean_total, fit_groups, control_label, table.gene_ids,
                          totals, table.source_id, target_total)


@dataclass(frozen=True)
class ReferenceBank:
    bank: MolecularBank
    state_groups: tuple
    cell_counts: np.ndarray
    reference_weights: np.ndarray
    scale: ReferenceScale

    @property
    def control_profile(self):
        return self.reference_weights @ self.bank.values[self.bank.query_ids.index(self.bank.basal_query)]

    @property
    def contrasts(self):
        """Signed query-minus-control changes in reference coordinates, not raw counts."""
        return frozen(self.bank.values - self.bank.values[self.bank.query_ids.index(self.bank.basal_query)][None])


def build_reference_bank(table, scale, groups, states, queries):
    """Measured group-by-lineage condition means; no fictional cell pairing."""
    if table.source_id != scale.source_id or table.gene_ids != scale.gene_ids:
        raise ValueError('reference scale source/panel mismatch')
    groups, states, queries = tuple(groups), tuple(states), tuple(queries)
    if scale.control_label not in queries or not groups or not states:
        raise ValueError('control query and nonempty declared groups/states required')
    values = np.empty((len(queries), len(groups)*len(states), len(table.gene_ids)))
    counts = np.zeros(values.shape[:2], dtype=int)
    state_groups, state_ids = [], []
    for k,(group,state) in enumerate((g,s) for g in groups for s in states):
        state_groups.append(group)
        state_ids.append(group + '::' + state)
        for p,query in enumerate(queries):
            rows = np.array([g == group and c == query and s == state for g,c,s in zip(table.groups,table.conditions,table.states)])
            if not rows.any():
                raise ValueError('missing measured group/state/condition: ' + repr((group,state,query)))
            values[p,k] = table.values[rows].mean(0) * scale.factor
            counts[p,k] = int(rows.sum())
    bank = MolecularBank(values, queries, tuple(state_ids), table.gene_ids,
                         table.source_id + '|measured_group_state_means',
                         'common fitting-control reference scale; absolute profiles, not contrasts', scale.control_label)
    return ReferenceBank(bank, tuple(state_groups), counts, frozen(np.full(len(state_ids),1/len(state_ids))), scale)


@dataclass(frozen=True)
class NativeBridge:
    gene_ids: tuple
    scale: np.ndarray
    fit_groups: tuple
    source_fit_groups: tuple
    source_id: str
    dropped_genes: dict
    native_means: np.ndarray
    source_control_means: np.ndarray

    def __post_init__(self):
        for name in ('scale','native_means','source_control_means'):
            object.__setattr__(self, name, frozen(getattr(self,name)))

    def to_native_profiles(self, values):
        values = np.asarray(values, float)
        if values.shape[-1] != len(self.gene_ids):
            raise ValueError('bridge ordered common gene panel required')
        return values * self.scale

    def to_source_profiles(self, values):
        values = np.asarray(values, float)
        if values.shape[-1] != len(self.gene_ids):
            raise ValueError('bridge ordered common gene panel required')
        return values / self.scale

    def transform_linear(self, matrix):
        matrix = np.asarray(matrix, float)
        if matrix.shape != (len(self.gene_ids),len(self.gene_ids)):
            raise ValueError('same ordered input/output gene panel required')
        return matrix * self.scale[None,:] / self.scale[:,None]

    def transform_jacobian(self, jacobian):
        jacobian = np.asarray(jacobian, float)
        if jacobian.shape[-2:] != (len(self.gene_ids),len(self.gene_ids)):
            raise ValueError('same ordered input/output gene panel required')
        return jacobian * self.scale[None,:] / self.scale[:,None]

    def transform_bank(self, bank):
        indices = [bank.gene_ids.index(g) for g in self.gene_ids]
        return MolecularBank(bank.values[:,:,indices] * self.scale, bank.query_ids, bank.state_ids,
                             self.gene_ids, bank.source_id + '|native_moment_coordinates',
                             'fitting-native captured-count coordinates; empirical transport', bank.basal_query)

    def save(self, path):
        data = asdict(self)
        for name in ('scale','native_means','source_control_means'):
            data[name] = data[name].tolist()
        path = Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')

    @classmethod
    def load(cls,path):
        data=json.loads(Path(path).read_text(encoding='utf8'))
        for name in ('gene_ids','fit_groups','source_fit_groups'):
            data[name]=tuple(data[name])
        return cls(**data)


def fit_native_bridge(native_counts, mask, native_groups, gene_ids, fit_groups, reference_bank):
    """Fit positive diagonal moment transport on declared F groups only.

    This aligns fitted means; it does not identify assay capture or biology.
    Missing/zero-mean genes are excluded explicitly, never silently floored.
    """
    counts, mask = np.asarray(native_counts,float), np.asarray(mask,bool)
    gene_ids, fit_groups = tuple(gene_ids), tuple(fit_groups)
    if not fit_groups or len(set(fit_groups)) != len(fit_groups) or len(set(gene_ids)) != len(gene_ids):
        raise ValueError('unique gene and nonempty fitting group identities required')
    if counts.shape != mask.shape or counts.shape != (len(native_groups),len(gene_ids)):
        raise ValueError('native count/mask identities')
    if not set(reference_bank.state_groups).issubset(reference_bank.scale.fit_groups):
        raise ValueError('native calibration reference includes nonfitting groups')
    eligible_rows = np.array([g in fit_groups for g in native_groups])
    values = counts[eligible_rows[:,None] & mask]
    if not np.isfinite(values).all() or (values < 0).any() or not np.equal(values,np.floor(values)).all():
        raise ValueError('native fitting values must be raw observed counts')
    source = reference_bank.control_profile
    selected, native_means, source_means, dropped = [], [], [], {}
    for j,gene in enumerate(gene_ids):
        if gene not in reference_bank.bank.gene_ids:
            dropped[gene]='absent_source_gene'; continue
        means=[]
        for group in fit_groups:
            rows=np.array([g==group for g in native_groups]) & mask[:,j]
            if rows.any():
                means.append(float(counts[rows,j].mean()))
        if len(means)!=len(fit_groups) or not means:
            dropped[gene]='missing_in_fitting_group'; continue
        nm, sm=float(np.mean(means)), float(source[reference_bank.bank.gene_ids.index(gene)])
        if nm<=0 or sm<=0:
            dropped[gene]='nonpositive_fitting_or_source_mean'; continue
        selected.append(gene); native_means.append(nm); source_means.append(sm)
    if not selected:
        raise ValueError('no positive common fitted genes for invertible coordinate bridge')
    return NativeBridge(tuple(selected), np.asarray(native_means)/source_means, fit_groups,
                        reference_bank.scale.fit_groups, reference_bank.scale.source_id, dropped,
                        np.asarray(native_means), np.asarray(source_means))


@dataclass(frozen=True)
class ContrastProgram:
    """Population intervention displacement geometry, not a response Jacobian.

    The axis is a primal gene-expression change. Its held-amplitude projection
    is a subspace diagnostic, never a forecast of an unmeasured donor response.
    """
    mean_contrast: np.ndarray
    gene_ids: tuple
    fit_groups: tuple
    source_id: str
    units: str
    transport_id: str = 'identity'

    def __post_init__(self):
        object.__setattr__(self, 'mean_contrast', frozen(self.mean_contrast))
        object.__setattr__(self, 'gene_ids', tuple(self.gene_ids))
        object.__setattr__(self, 'fit_groups', tuple(self.fit_groups))
        if self.mean_contrast.shape != (len(self.gene_ids),) or not np.isfinite(self.mean_contrast).all():
            raise ValueError('finite program in the ordered gene coordinates required')

    @property
    def identifiable_direction(self):
        return bool(np.linalg.norm(self.mean_contrast) > 0)

    @property
    def direction(self):
        norm = float(np.linalg.norm(self.mean_contrast))
        return frozen(self.mean_contrast / norm if norm > 0 else np.zeros_like(self.mean_contrast))

    def metric(self, kappa=1.):
        if not np.isfinite(kappa) or kappa < 0:
            raise ValueError('nonnegative finite program weight required')
        u = self.direction
        return frozen(np.eye(len(u)) + kappa * len(u) * np.outer(u,u))

    def project(self, contrast):
        """Oracle held-amplitude projection for geometry assessment only."""
        contrast = np.asarray(contrast,float)
        if contrast.shape[-1] != len(self.gene_ids):
            raise ValueError('program gene order/shape')
        u = self.direction
        return np.expand_dims(contrast @ u,-1) * u

    def transport_primal(self, gene_ids, diagonal, output_units, mapping_id):
        """Map v to vD then normalize in destination Euclidean count geometry.

        Caller supplies D for these exact source coordinates. This is distinct
        from pulling back a fixed source scalar observable via D^-1 u.
        """
        diagonal = np.asarray(diagonal,float)
        if (tuple(gene_ids) != self.gene_ids or diagonal.shape != self.mean_contrast.shape
                or not np.isfinite(diagonal).all() or (diagonal <= 0).any()
                or not output_units or not mapping_id):
            raise ValueError('explicit positive ordered coordinate map required')
        return ContrastProgram(self.mean_contrast * diagonal, self.gene_ids, self.fit_groups,
                               self.source_id, output_units, mapping_id)

    def save(self,path):
        data=asdict(self)
        data['mean_contrast']=data['mean_contrast'].tolist()
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')

    @classmethod
    def load(cls,path):
        return cls(**json.loads(Path(path).read_text(encoding='utf8')))


def fit_contrast_program(control, stimulated, groups, gene_ids, fit_groups, source_id,
                         units='original_mean_umi'):
    """Equal-donor mean intervention contrast on declared fitting rows only.

    Inputs are already measured donor/state means. Cells are not additional
    inference units, and no basal-to-stimulated individual regression is fit.
    """
    control, stimulated = np.asarray(control,float), np.asarray(stimulated,float)
    groups, gene_ids, fit_groups = tuple(groups), tuple(gene_ids), tuple(fit_groups)
    if (control.shape != stimulated.shape or control.shape != (len(groups),len(gene_ids))
            or len(set(groups)) != len(groups) or len(set(gene_ids)) != len(gene_ids)
            or not fit_groups or len(set(fit_groups)) != len(fit_groups)
            or not set(fit_groups).issubset(groups) or not source_id or not units):
        raise ValueError('unique donor/profile identities and explicit fitting boundary required')
    rows = [groups.index(g) for g in fit_groups]
    if (not np.isfinite(control[rows]).all() or not np.isfinite(stimulated[rows]).all()
            or (control[rows] < 0).any() or (stimulated[rows] < 0).any()):
        raise ValueError('finite nonnegative fitting donor mean profiles required')
    return ContrastProgram((stimulated[rows]-control[rows]).mean(0),gene_ids,fit_groups,source_id,units)
