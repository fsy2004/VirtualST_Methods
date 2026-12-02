"""Native assay counts, exact row provenance and training-only gene panels."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse


@dataclass(frozen=True)
class NativeAssay:
    slide: object
    counts: sparse.csr_matrix
    genes: np.ndarray
    depth: np.ndarray
    missing_spots: tuple[str, ...] = ()

    @property
    def patient(self):
        return self.slide.patient

    @property
    def name(self):
        return self.slide.name


def _ensembl(ids):
    return np.array([str(g).split(".")[0] if str(g).startswith("ENSG") else str(g) for g in ids])


def read_native(slide):
    missing = ()
    if slide.cohort in ("STNet", "HER2ST"):
        data = pd.read_csv(slide.assay, sep="\t", index_col=0)
        if not data.index.is_unique:
            raise ValueError(f"{slide.name}: duplicate source spot")
        if slide.cohort == "HER2ST":
            missing = tuple(i for i in slide.ids if i not in data.index)
            if not data.index.isin(slide.ids).all():
                raise ValueError(f"{slide.name}: source spots lack registered H&E")
            aligned = data.reindex(slide.ids, fill_value=0)
        else:
            aligned = data.loc[slide.ids]
        counts = sparse.csr_matrix(aligned.to_numpy())
        genes = _ensembl(data.columns)
    elif slide.cohort == "P08":
        import h5py

        with h5py.File(slide.assay, "r") as f:
            matrix = f["matrix"]
            if not np.array_equal(matrix["barcodes"][:].astype(str), slide.ids):
                raise ValueError(f"{slide.name}: 10x barcode order changed")
            col = matrix["features"]
            expr = col["feature_type"][:].astype(str) == "Gene Expression"
            counts = sparse.csc_matrix((matrix["data"][:], matrix["indices"][:], matrix["indptr"][:]),
                                       shape=tuple(matrix["shape"][:])).T.tocsr()[:, expr]
            genes = _ensembl(col["id"][:].astype(str)[expr])
    elif slide.cohort == "Meylan":
        import anndata as ad

        table = ad.read_zarr(slide.assay)
        if not np.array_equal(table.obs_names.to_numpy(), slide.ids):
            raise ValueError(f"{slide.name}: assay barcode order changed")
        counts = table.layers["csc_counts"].tocsr()
        genes = _ensembl(table.var["gene_id_raw"].to_numpy())
        if not np.array_equal(np.asarray(counts.sum(1)).ravel(), table.obs.total_counts):
            raise ValueError(f"{slide.name}: native library does not agree with source")
    else:
        raise ValueError(slide.cohort)
    if len(genes) != counts.shape[1] or len(slide.ids) != counts.shape[0]:
        raise ValueError(f"{slide.name}: invalid native assay shape")
    if not (np.isfinite(counts.data).all() and np.all(counts.data >= 0)
            and np.all(counts.data == np.floor(counts.data))):
        raise ValueError(f"{slide.name}: native counts must be nonnegative integers")
    counts = counts.astype(np.int32)
    counts.eliminate_zeros()
    if len(set(genes)) != len(genes):
        # Multiple columns whose versioned IDs resolve to the same Ensembl gene.
        genes, inverse = np.unique(genes, return_inverse=True)
        mapping = sparse.csr_matrix((np.ones(len(inverse), dtype=np.int32),
                                     (np.arange(len(inverse)), inverse)),
                                    shape=(len(inverse), len(genes)))
        counts = (counts @ mapping).tocsr()
    depth = np.asarray(counts.sum(axis=1, dtype=np.int64)).ravel()
    return NativeAssay(slide, counts, genes, depth, missing)


def _materialize(job):
    slide, out = job
    path = out / slide.cohort / slide.name
    path.mkdir(parents=True, exist_ok=True)
    receipt = path / "meta.npz"
    if receipt.exists():
        with np.load(receipt, allow_pickle=False) as data:
            if np.array_equal(data["ids"], slide.ids) and (path / "counts.npz").is_file():
                return slide.name
        raise ValueError(f"{slide.name}: native cache row identity mismatch")
    assay = read_native(slide)
    sparse.save_npz(path / "counts.npz", assay.counts, compressed=False)
    np.savez(path / "meta.tmp.npz", ids=slide.ids, genes=assay.genes, depth=assay.depth,
             missing_spots=np.asarray(assay.missing_spots, dtype=str))
    (path / "meta.tmp.npz").replace(receipt)
    return slide.name


def prepare_assays(slides, out, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name in pool.map(_materialize, ((slide, out) for slide in slides)):
            print(f"native assay aligned: {name}", flush=True)


def load_assay(slide, root):
    path = root / slide.cohort / slide.name
    with np.load(path / "meta.npz", allow_pickle=False) as data:
        if not np.array_equal(slide.ids, data["ids"]):
            raise ValueError(f"{slide.name}: native cache row identity mismatch")
        missing = tuple(data["missing_spots"]) if "missing_spots" in data.files else ()
        return NativeAssay(slide, sparse.load_npz(path / "counts.npz"), data["genes"], data["depth"], missing)


def gene_positions(assay, panel):
    lookup = {gene: index for index, gene in enumerate(assay.genes)}
    index = np.array([lookup.get(gene, -1) for gene in panel])
    return index[index >= 0], index >= 0


def log_sparse(assay, columns):
    x = assay.counts[:, columns].astype(np.float32).tocsr()
    x.data *= np.repeat((1e4 / np.maximum(assay.depth, 1)).astype(np.float32), np.diff(x.indptr))
    np.log1p(x.data, out=x.data)
    return x


def rank_hvg(assays):
    common = sorted(set.intersection(*(set(s.genes) for s in assays)))
    by_patient = {}
    for assay in assays:
        columns, _ = gene_positions(assay, common)
        x = log_sparse(assay, columns)
        variance = np.asarray(x.power(2).mean(0) - np.square(x.mean(0))).ravel()
        by_patient.setdefault(assay.patient, []).append(variance)
    score = np.mean([np.mean(values, axis=0) for values in by_patient.values()], axis=0)
    if np.count_nonzero(score > 0) < 250:
        raise ValueError("Fewer than 250 variable genes on the training donors")
    return np.asarray(common)[np.argsort(-score, kind="stable")[:250]].tolist()


def target(assay, panel):
    columns, available = gene_positions(assay, panel)
    truth = log_sparse(assay, columns).toarray()
    return truth, available


def assay_audit(assay):
    return {
        "slide": assay.name, "patient": assay.patient, "shape": list(assay.counts.shape),
        "zero_fraction": 1 - assay.counts.nnz / np.prod(assay.counts.shape),
        "max_count": int(assay.counts.max()),
        "zero_library_spots": int((assay.depth == 0).sum()) - len(assay.missing_spots),
        "missing_native_assay_spots": list(assay.missing_spots),
        "library_size_quantiles": np.quantile(assay.depth, [0, .01, .5, .99, 1]).tolist(),
    }
