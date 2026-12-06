import csv
import gzip
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import pandas as pd
from scipy import sparse, io

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from virtualst.data.e3_mask import canonical_members, read_allowed

HERE = Path(os.environ["ATLAS_FIXTURE_WORK"])
DATA = json.loads((ROOT / "DATA_MANIFEST.json").read_text())["datasets"]
REF = ROOT / DATA["molecular_reference"]["geo_gse96583_batch2"]
ST = DATA["STNet"]
SIDS = ("BC23209_C1", "BC23268_C1", "BC23269_C1", "BC23270_D2", "BC23272_D2")
SEED = 7307
np.set_printoptions(precision=6, suppress=True)


def atlas():
    genes = pd.read_csv(REF / "GSE96583_batch2.genes.tsv.gz", sep="\t", header=None)[0].to_numpy(str)
    assert len(set(genes)) == len(genes)
    metadata = pd.read_csv(REF / "GSE96583_batch2.total.tsne.df.tsv.gz", sep="\t", index_col=0)
    mapping = pd.read_csv(REF / "declared_stim_barcode_map.tsv", sep="\t").set_index("raw_barcode")
    levels = sorted(set(metadata.cell.dropna()))
    donors = sorted(set(metadata.ind.dropna()))
    result, labels, total_cells, singlets = [], [], 0, 0
    for sample, suffix, condition in [("GSM2560248", "2.1", "ctrl"), ("GSM2560249", "2.2", "stim")]:
        names = pd.read_csv(REF / f"{sample}_barcodes.tsv.gz", sep="\t", header=None)[0].to_numpy(str)
        mapped = names if condition == "ctrl" else mapping.loc[names, "annotation_barcode"].to_numpy(str)
        cells = metadata.loc[mapped]
        with gzip.open(REF / f"{sample}_{suffix}.mtx.gz", "rb") as f:
            raw = io.mmread(f).tocsr()
        assert raw.shape == (len(genes), len(cells)) and (cells.stim == condition).all() and cells.index.is_unique
        total_cells += len(cells)
        keep = ((cells.multiplets == "singlet") & cells.cell.notna() & cells.ind.notna()).to_numpy()
        singlets += keep.sum()
        rows = np.array([donors.index(d) * len(levels) + levels.index(c) for d,c in zip(cells.ind[keep],cells.cell[keep])])
        m = sparse.csr_matrix((np.ones(keep.sum()), (rows, np.flatnonzero(keep))),
                              shape=(len(levels) * len(donors), len(cells)))
        profiles = (m @ raw.T).toarray()
        assert (profiles.sum(1)>0).all()
        result.append(profiles)
        labels += [(condition, d, c) for d in donors for c in levels]
    profiles = np.concatenate(result)
    return genes, profiles, labels, {"cells": int(total_cells), "singlets": int(singlets),
            "donors": len(donors), "cell_types": levels, "pseudobulk_rows":len(labels),
            "gene_count":len(genes), "zero_fraction_pseudobulk": float((profiles == 0).mean())}


def slice_site_file(sid, held, n=96):
    rawfile = ROOT / ST["raw_dir"] / f"{sid}_stdata.tsv.gz"
    imagefile = ROOT / ST["kaiko_embeddings_dir"] / f"{sid}.npz"
    with np.load(imagefile) as z:
        ids = z["spot_ids"].astype(str)
        rng = np.random.default_rng(SEED)
        chosen = np.sort(rng.choice(len(ids), min(n, len(ids)), replace=False))
        legal = set(ids[chosen])
        images = dict(zip(ids[chosen], z["embeddings"][chosen]))
    paths = [HERE/f"{sid}_{variant}.tsv" for variant in ("original", "mutant")]
    aliases = {}
    with gzip.open(rawfile, "rt") as src, paths[0].open("w",newline="") as ref, paths[1].open("w",newline="") as mutant:
        header = src.readline().rstrip("\n\r").split("\t")
        changed = [i for i,g in enumerate(header[1:],1) if not canonical_members(g,{}).isdisjoint(held)]
        assert changed
        renamed = header.copy()
        for i in changed:
            alias = f"probe_{i}_{sid}"
            aliases[alias] = canonical_members(header[i], {})
            renamed[i] = alias
        ref.write("\t".join(header) + "\n")
        mutant.write("\t".join(renamed) + "\n")
        native_depth, removed, composites, matched = [], [], 0, []
        for i in changed:
            composites += int(header[i].startswith("__ambiguous"))
        for line in src:
            if line.split("\t",1)[0] not in legal:
                continue
            slot = line.rstrip("\n\r").split("\t")
            native = np.fromstring(line.split("\t",1)[1], sep="\t")
            native_depth.append(native.sum())
            removed.append(native[np.array(changed)-1].sum())
            matched.append(slot[0])
            ref.write(line)
            for i in changed:
                slot[i] = str(100000 + i + len(matched))
            mutant.write("\t".join(slot) + "\n")
    assert len(matched) == len(legal) and set(matched) == legal
    assert np.sum(removed)>0
    return paths, aliases, np.stack([images[x] for x in matched]), dict(
        slide=sid, sites=len(legal), cached_image_sites=len(ids), raw_slots=len(header)-1, perturbed_slots=len(changed),
        perturbed_composites=composites, native_depth_quantiles=np.quantile(native_depth,[0,.5,1]).tolist(),
        removed_total=int(sum(removed)), min_native_depth_spot=matched[np.argmin(native_depth)],
        max_native_depth_spot=matched[np.argmax(native_depth)])


def inspect_section(sid, held):
    paths, aliases, he, rec = slice_site_file(sid,held)
    raw = [read_allowed(p,held,aliases) for p in paths]
    rows, members, counts, depth = raw[0]
    assert np.array_equal(rows, raw[1][0]) and members == raw[1][1]
    assert np.array_equal(counts,raw[1][2]) and np.array_equal(depth,raw[1][3])
    positives = depth>0
    rec.update(seen_slots=len(members), seen_depth_quantiles=np.quantile(depth,[0,.5,1]).tolist(),
               seen_zero_fraction=float((counts==0).mean()), seen_zero_depth=int((~positives).sum()))
    models = {next(iter(gs)):i for i,gs in enumerate(members) if len(gs)==1}
    assert len(models)==sum(len(gs)==1 for gs in members)
    if sid in SIDS[:3]:
        normalized=np.log1p(counts*(1e4/np.maximum(depth[:,None],1)))
        variance = {g:float(normalized[positives,i].var()) for g,i in models.items()}
    else:
        variance={}
    return (paths,aliases,rows,models,he,variance), rec


def read_inputs():
    genes, pb, labels, ab = atlas()
    supported = np.flatnonzero(pb.sum(0)>0)
    picked = np.random.default_rng(SEED).choice(supported, size=200, replace=False)
    # Two explicit canaries exercise the real composite grammar, independently of expression.
    held = set(genes[picked]) | {"ENSG00000001630", "ENSG00000004059"}
    atlas_id = {g:i for i,g in enumerate(genes)}
    records = [inspect_section(sid,held) for sid in SIDS[:3]]
    sources, recs = map(list,zip(*records))
    common = sorted(set.intersection(set(genes[supported]),*(set(a[3]) for a in sources[:3])))
    seen = sorted(common,key=lambda g:(-sum(a[5][g] for a in sources[:3]),g))[:512]
    test = sorted(held)
    return genes, pb, labels, atlas_id, seen, test, sources, {"pbmc":ab,"stnet":recs,"held_ids":len(held),"hvg":len(seen)}


if __name__ == "__main__":
    *_, receipt = read_inputs()
    print(json.dumps(receipt,indent=2))
