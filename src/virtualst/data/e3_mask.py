"""Raw E3 reader. Load only structurally allowed molecular columns into the fit."""
import csv
import gzip
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


def canonical_members(label, crosswalk):
    """Crosswalk values are complete sets of canonical Ensembl gene IDs."""
    if label in crosswalk:
        genes = frozenset(crosswalk[label])
        if not genes or any(not re.fullmatch(r"ENSG\d+", gene) for gene in genes):
            raise ValueError(f"Invalid canonical mapping for {label}")
        return genes
    if re.fullmatch(r"ENSG\d+(?:\.\d+)?", label):
        return frozenset([label.split(".")[0]])
    match = re.fullmatch(r"__ambiguous\[([^\[\]]+)\]", label)
    if match:
        return frozenset().union(*(canonical_members(part, crosswalk) for part in match[1].split("+")))
    raise ValueError(f"Unresolved feature identifier {label}")


def allowed_slots(native, withheld_ids, crosswalk, gene_expression=None):
    """Use immutable feature annotations exclusively to choose native slots."""
    if not withheld_ids or any(not re.fullmatch(r"ENSG\d+", g) for g in withheld_ids):
        raise ValueError("A nonempty canonical held-ID set is required")
    if len(native) != len(set(native)):
        raise ValueError("Duplicate native feature names need an explicit probe crosswalk")
    expression = set(native) if gene_expression is None else set(gene_expression)
    if expression.difference(native):
        raise ValueError("Unrecognized native gene-expression features")
    slots, members = [], []
    for i, label in enumerate(native):
        if label in expression:
            match = canonical_members(label, crosswalk)
            if match.isdisjoint(withheld_ids):
                slots.append(i)
                members.append(match)
    if not slots:
        raise ValueError("No seen gene-expression slots")
    return slots,members


def read_allowed_csr(raw, native, withheld_ids, crosswalk, gene_expression=None):
    """Rows are native sites. Supply raw native counts and a fixed feature-type whitelist only."""
    if not sparse.issparse(raw) or raw.shape[1] != len(native):
        raise ValueError("Raw sparse assay and native feature inventory are misaligned")
    slots,members = allowed_slots(native,withheld_ids,crosswalk,gene_expression)
    counts = raw.tocsr()[:, slots].copy()
    if not np.isfinite(counts.data).all() or (counts.data < 0).any() or (counts.data != np.floor(counts.data)).any():
        raise ValueError("Malformed retained raw counts")
    counts = counts.astype(np.int64)
    counts.sum_duplicates()
    depth = np.asarray(counts.sum(axis=1, dtype=np.int64)).ravel()
    return members,counts,depth


def read_allowed(path, withheld_ids, crosswalk, gene_expression=None):
    """Return native kept slots and their sums; callers fit every nuisance from here."""
    opener = gzip.open if Path(path).suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        native = next(csv.reader(stream, delimiter="\t"))[1:]
    slots,members = allowed_slots(native,withheld_ids,crosswalk,gene_expression)
    table = pd.read_csv(path, sep="\t", usecols=[0, *(i + 1 for i in slots)], index_col=0)
    values = table.to_numpy()
    if not table.index.is_unique or not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
        raise ValueError("Malformed untransformed count table")
    counts = values.astype(np.int64)
    depth = counts.sum(axis=1, dtype=np.int64)
    return table.index.to_numpy(str), members, counts, depth


def benchmark_masks(xenium_ids, atlas_abundance, seed=7307):
    """Frozen human biological ID sets. The atlas table is independent of spatial RNA."""
    entries = tuple(xenium_ids)
    if len(entries) != 313:
        raise ValueError("reconcile the 280+33 biological target slots before creating primary folds")
    x = frozenset(g for entry in entries for g in ((entry,) if isinstance(entry, str) else entry))
    pool = sorted(set(atlas_abundance) - x, key=lambda g: (atlas_abundance[g], g))
    if (not x or len(pool) < 1000 or not all(np.isfinite(atlas_abundance[g]) for g in pool)
            or any(not re.fullmatch(r"ENSG\d+", g) for g in (*pool, *x))):
        raise ValueError("frozen biological IDs or held-gene inventory incomplete")
    rng = np.random.default_rng(seed)
    folds = [set() for _ in range(5)]
    for stratum in np.array_split(np.asarray(pool), 5):
        selected = rng.permutation(stratum)[:200].reshape(40, 5)
        for fold, ids in zip(folds, selected.T):
            fold.update(ids.tolist())
    return [(frozenset(u), x | u) for u in folds]
