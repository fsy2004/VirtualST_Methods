"""Manifest-backed, read-only Stage 1 data loading and sample audit."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]

@dataclass
class Slide:
    name: str
    patient: str
    genes: tuple[str, ...]
    counts: np.ndarray
    embeddings: np.ndarray
    xy: np.ndarray
    spot_ids: np.ndarray
    library: np.ndarray
    audit: dict
    paired: np.ndarray | None = None

    def paired_rows(self, array):
        return array if self.paired is None else array[self.paired]

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def require(condition, label):
    if not condition:
        raise ValueError(label)

def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def xy_source(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        require(next(reader)[1:] == ["X", "Y"], f"{path}: coordinate header")
        return {key: [float(x), float(y)] for key, x, y in reader}

def coordinate_checks(name, ids, xy, grid, embeddings, image):
    n = len(ids)
    require(xy.shape == grid.shape == (n, 2), f"{name}: coordinate shape")
    require(embeddings.shape == (n, 768), f"{name}: embedding shape")
    parsed = np.array([[int(token) for token in spot.split("x")] for spot in ids])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        with Image.open(image) as source:
            extent = np.asarray(source.size)
    arrays = {"xy": xy, "grid": grid, "embeddings": embeddings}
    audit = {
        "nan": {k: int(np.isnan(a).sum()) for k, a in arrays.items()},
        "infinite": {k: int(np.isinf(a).sum()) for k, a in arrays.items()},
        "duplicate_spot_ids": n - len(set(ids)),
        "duplicate_xy": n - len(np.unique(xy, axis=0)),
        "duplicate_grid": n - len(np.unique(grid, axis=0)),
        "grid_id_mismatches": int(np.any(parsed != grid, axis=1).sum()),
        "xy_out_of_bounds": int(np.any((xy < 0) | (xy >= extent), axis=1).sum()),
        "image_size_xy": extent.tolist(),
        "xy_min": xy.min(axis=0).tolist(), "xy_max": xy.max(axis=0).tolist(),
        "grid_min": grid.min(axis=0).tolist(), "grid_max": grid.max(axis=0).tolist(),
    }
    for key in ("duplicate_spot_ids", "duplicate_xy", "duplicate_grid", "grid_id_mismatches",
                "xy_out_of_bounds"):
        require(audit[key] == 0, f"{name}: {key} = {audit[key]}")
    require(not any(audit["nan"].values()) and not any(audit["infinite"].values()),
            f"{name}: non-finite coordinates or embeddings")
    return audit

def load_stnet(root=ROOT, sections=None):
    spec = read_json(root / "DATA_MANIFEST.json")["datasets"]["STNet"]
    folder, embed_dir = (root / spec[k] for k in ("counts_dir", "kaiko_embeddings_dir"))
    meta = {p.parent.name: p for p in folder.glob("*/counts.json")}
    caches = {p.parent.name for p in folder.glob("*/counts.npy")}
    embeds = {p.stem for p in embed_dir.glob("*.npz")}
    require(set(meta) == caches == embeds and len(meta) == spec["slides_expected"],
            "STNet: count and embedding inventories differ")
    slides = []
    for name in sorted(meta if sections is None else sections):
        row = read_json(meta[name])
        count_file = meta[name].with_suffix(".npy")
        y = np.load(count_file, mmap_mode="r", allow_pickle=False)
        with np.load(embed_dir / f"{name}.npz", allow_pickle=False) as d:
            patient, section = str(d["patient_id"].item()), str(d["section_id"].item())
            ids, xy, grid, x, centers = (d[k] for k in
                                        ("spot_ids", "xy", "grid_row_col", "embeddings", "center_xy"))
            weight = json.loads(d["provenance_json"].item())["model_weight_local_sha256"]
        genes = tuple(row["gene_ids"])
        require((name, patient) == (section, row["patient"]) == (row["section"], name.split("_")[0]),
                f"{name}: patient/section identifiers")
        require(ids.tolist() == row["retained_spot_ids"], f"{name}: ordered count/embedding rows")
        require(y.shape == (len(ids), len(genes)) == tuple(row["shape"])
                and y.dtype == np.uint32 and len(set(genes)) == len(genes),
                f"{name}: count shape, dtype or gene IDs")
        require(count_file.stat().st_size == row["npy_bytes"]
                and sha256(count_file) == row["npy_sha256"], f"{name}: count payload checksum")
        src = {r["role"]: root / r["destination"] for r in row["raw_source_files"]}
        audit = coordinate_checks(name, ids, xy, grid, x, src["histology_image"])
        coords = xy_source(src["spot_coordinates"])
        raw_xy = np.array([coords[key] for key in ids])
        offset = float(np.max(np.abs(xy - raw_xy)))
        require(offset <= 1e-6 and np.array_equal(centers, np.rint(xy)),
                f"{name}: stored pixel coordinate or rounded center differs from source")
        audit.update(raw_xy_max_abs_difference=offset, ordered_spot_ids_match=True,
                     count_payload_sha256=row["npy_sha256"], encoder_weight_sha256=weight)
        slides.append(Slide(name, patient, genes, y, x, xy, ids, y.sum(axis=1, dtype=np.int64), audit))

    if sections is None:
        require(len({s.patient for s in slides}) == spec["patients_expected"], "STNet: patient count")
    return slides

def read_tsv_counts(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        genes = tuple(next(reader)[1:])
        rows, ids = [], []
        for spot, *values in reader:
            counts = np.asarray(values, dtype=np.int64)
            require(len(counts) == len(genes) and np.all((counts >= 0) & (counts <= np.iinfo(np.uint32).max)),
                    f"{path}: invalid counts at {spot}")
            ids.append(spot)
            rows.append(counts.astype(np.uint32))
    require(len(genes) == len(set(genes)) and len(ids) == len(set(ids)), f"{path}: duplicate identifiers")
    return genes, ids, np.stack(rows)

def load_her2st(root=ROOT):
    manifest = read_json(root / "DATA_MANIFEST.json")["datasets"]
    spec = manifest["HER2ST"]
    raw_st = root / manifest["STNet"]["raw_dir"]
    embed_dir = root / spec["kaiko_embeddings_dir"]
    receipt = read_json(embed_dir / "receipt.json")
    receipts = {r["section"]: r for r in receipt["sections"]}
    sections = spec["sections_expected"]
    require(set(sections) == {p.stem for p in embed_dir.glob("*.npz")} == set(receipts),
            "HER2ST: embedding inventory")
    by_hash = {sha256(p): p.name for p in sorted(raw_st.glob("HE_*.jpg"))}
    modeled = {p.stem for p in (root / manifest["STNet"]["kaiko_embeddings_dir"]).glob("*.npz")}
    slides = []
    for name in sections:
        folder = root / spec["b1_raw_dir"] if name == "B1" else root / spec["raw_sections_dir"] / name
        image, = folder.glob("*.jpg")
        genes, count_ids, y = read_tsv_counts(folder / f"{name}.tsv.gz")
        if name != "B1":
            require(read_json(folder / f"{name}_gene_header.json") == list(genes)
                    and read_json(folder / f"{name}_spot_ids.json") == count_ids,
                    f"{name}: TSV versus source index")
        embed_file = embed_dir / f"{name}.npz"
        with np.load(embed_file, allow_pickle=False) as d:
            ids, xy, grid, x = (d[k] for k in ("spot_ids", "pixel_xy", "grid_xy", "embeddings"))
        record, image_hash = receipts[name], sha256(image)
        require(len(ids) == record["sites"] and image_hash == record["image_sha256"]
                and sha256(embed_file) == record["array_sha256"], f"{name}: frozen-array/image checksum")
        audit = coordinate_checks(name, ids, xy, grid, x, image)
        audit["encoder_weight_sha256"] = receipt["weight_sha256"]
        source_checks = ["grid IDs, image bounds, frozen-array and image SHA-256"]
        if name == "B1":
            selection = folder / "B1_selection.tsv"
            require(sha256(selection) == record["selection_sha256"], "B1: selection checksum")
            with selection.open(encoding="utf-8", newline="") as stream:
                selected = {f"{r['x']}x{r['y']}": [float(r["pixel_x"]), float(r["pixel_y"])]
                            for r in csv.DictReader(stream, delimiter="\t") if r["selected"] == "1"}
            require(set(ids) == set(selected) and np.array_equal(xy, [selected[k] for k in ids]),
                    "B1: frozen coordinates differ from selection data")
            source_checks.append("independent selection TSV")
        count_lookup = {key: i for i, key in enumerate(count_ids)}
        paired = np.array([key in count_lookup for key in ids])
        missing = sorted(set(count_ids) - set(ids))
        require(not missing, f"{name}: TSV spots without embeddings: {missing}")
        donor = re.search(r"\d{4,}", image.name).group()
        donor_matches = sorted(p.name for p in raw_st.glob(f"HE_*{donor}_*.jpg"))
        match = by_hash.get(image_hash)
        require(not donor_matches or match in donor_matches, f"{name}: ambiguous specimen crosswalk")
        st_slide = None
        if match:
            st_slide = re.sub(r"^BT", "BC", Path(match).stem[3:])
            raw_geo = xy_source(raw_st / f"spots_{Path(match).stem[3:]}.csv.gz")
            joint = np.array([key in raw_geo for key in ids])
            require(joint.any(), f"{name}: identical image without shared coordinate IDs")
            audit["raw_stnet_shared_spots"] = int(joint.sum())
            audit["raw_stnet_xy_max_abs_difference"] = float(
                np.max(np.abs(xy[joint] - np.array([raw_geo[key] for key in ids[joint]]))))
            source_checks.append("STNet raw matched-image coordinates by spot ID")
        audit.update(raw_count_spots=len(count_ids), embedding_spots=len(ids),
                     count_only_ids=missing, embedding_only_ids=ids[~paired].tolist(),
                     tsv_and_embedding_identical_order=count_ids == ids.tolist(),
                     coordinate_evidence=source_checks, source_image=image.name, image_sha256=image_hash,
                     local_donor_code=donor, stnet_same_donor_images=donor_matches,
                     stnet_identical_image=match, stnet_patient=f"BC{donor}" if donor_matches else None,
                     stnet_slide=st_slide, stnet_slide_in_model_cache=st_slide in modeled)
        y = y[[count_lookup[k] for k in ids[paired]]]
        slides.append(Slide(name, donor, genes, y, x, xy, ids,
                            y.sum(axis=1, dtype=np.int64), audit, paired))
    return slides

def distribution(x):
    low, q01, med, q99, high = np.quantile(x, [0, .01, .5, .99, 1]).tolist()
    return dict(min=low, p01=q01, median=med, p99=q99, max=high,
                mean=float(np.mean(x)), fold_range=high / low if low else None)

def target(counts, library, scale):
    y = counts.astype(np.float64)
    if scale == "log1p_cpm":
        y *= (10_000 / np.maximum(library, 1))[:, None]
    if scale != "raw":
        np.log1p(y, out=y)
    return y

def audit_cohort(slides):
    summaries, patients = {}, {}
    entries = zeros = high = 0
    for s in slides:
        y = s.counts
        z, h = y.size - np.count_nonzero(y), np.count_nonzero(y >= 10)
        entries, zeros, high = entries + y.size, zeros + z, high + h
        summaries[s.name] = dict(s.audit, patient=s.patient, spots=len(y), genes=len(s.genes),
                                 zero_fraction=z / y.size, count_max=int(y.max()), count_ge_10=h / y.size,
                                 count_nan=0, count_inf=0, library=distribution(s.library),
                                 zero_library_spots=int(np.count_nonzero(s.library == 0)))
        patients.setdefault(s.patient, []).append(s)
    by_patient = {
        p: dict(slides=[s.name for s in ss], spots=sum(len(s.library) for s in ss),
                library=distribution(np.concatenate([s.library for s in ss])),
                slide_mean_library=distribution([np.mean(s.library) for s in ss]),
                slide_median_library=distribution([np.median(s.library) for s in ss]))
        for p, ss in sorted(patients.items())
    }
    union = set.union(*(set(s.genes) for s in slides))
    ensembl = sum(bool(re.fullmatch(r"ENSG[0-9]{11}(\.[0-9]+)?", g)) for g in union)
    return dict(slides=summaries, patients=by_patient, spots=sum(r["spots"] for r in by_patient.values()),
                union_genes=len(union), ensembl_ids=ensembl, symbol_like_ids=len(union) - ensembl,
                example_gene_ids=list(slides[0].genes[:8]), common_genes=len(set.intersection(*(set(s.genes) for s in slides))),
                zero_fraction=zeros / entries, count_ge_10=high / entries,
                library=distribution(np.concatenate([s.library for s in slides])),
                patient_mean_library=distribution([r["library"]["mean"] for r in by_patient.values()]),
                patient_median_library=distribution([r["library"]["median"] for r in by_patient.values()]),
                slide_mean_library=distribution([r["library"]["mean"] for r in summaries.values()]))

class GeneMoments:
    """Slide-wise sufficient statistics indexed by the exact observed gene IDs."""

    def __init__(self, slides, libraries=None):
        self.names = np.array(sorted(set.union(*(set(s.genes) for s in slides))))
        shape = (len(slides), len(self.names))
        self.observed = np.zeros(shape, dtype=bool)
        self.raw, self.raw2, self.log, self.log2 = (np.zeros(shape) for _ in range(4))
        self.spots = np.array([len(s.library) for s in slides])
        self.columns = [{g: j for j, g in enumerate(s.genes)} for s in slides]
        for i, s in enumerate(slides):
            columns = np.searchsorted(self.names, s.genes)
            self.observed[i, columns] = True
            for start in range(0, len(columns), 512):
                block = slice(start, start + 512)
                idx = columns[block]
                raw = s.counts[:, block].astype(np.float64)
                self.raw[i, idx] = raw.sum(axis=0)
                self.raw2[i, idx] = np.einsum("ij,ij->j", raw, raw)
                if libraries is not None:
                    y = target(raw, libraries[i], "log1p_cpm")
                    self.log[i, idx] = y.sum(axis=0)
                    self.log2[i, idx] = np.einsum("ij,ij->j", y, y)

    def rank(self, train, panel):
        from virtualst.baselines.models import select_genes

        n = self.spots[train].sum()
        if panel == "top250_mean":
            score = self.raw[train].sum(axis=0) / n
        else:
            mean = self.log[train].sum(axis=0) / n
            score = self.log2[train].sum(axis=0) / n - mean**2
        return select_genes(self.names, self.observed, score, train)

    def heavy_tail(self):
        total, squares = self.raw.sum(axis=0), self.raw2.sum(axis=0)
        out = {}
        for label, n in (("observed_only", self.spots @ self.observed),
                         ("union_zero_fill", self.spots.sum()),
                         ("common_genes", self.spots.sum())):
            var = np.maximum(squares / n - (total / n)**2, 0)
            if label == "common_genes":
                var = var[self.observed.all(axis=0)]
            var = np.sort(var)[::-1]
            out[label] = {f"top_{int(p * 100)}pct_variance_share":
                          float(var[:int(np.ceil(p * len(var)))].sum() / var.sum())
                          for p in (.01, .05)}
        return out
