"""RNA-blind native HER2ST geometry and fixed boundary-report operators.

Source selection order is authoritative. Edges are [plus, minus] node indices;
cross-boundary edges are connective tissue minus invasive cancer. No RNA
number, gene value, learned mask, polygon, scanner mpp or capture area is used.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

PIN = "85df7411b987a7dec3feff9718b869a7a82091ec"
SECTIONS = ("A1", "B1", "C1", "D1", "E1", "F1", "G2", "H1")
IMAGE_NAMES = {
    "A1": "9769_C1_HE_small.jpg", "B1": "BT10737_C1_HE.jpg",
    "C1": "5714_HE_BT_C1.jpg", "D1": "10426_HE_BT_C1.jpg",
    "E1": "HE_BT23567_D2.jpg", "F1": "HE_BT23810_D2.jpg",
    "G2": "HE_BT23903_C2a.jpg", "H1": "HE_BT24044_D2.jpg",
}
TUMOR = "invasive cancer"
STROMA = "connective tissue"
KNOWN_COMPARTMENTS = frozenset((TUMOR, STROMA, "adipose tissue", "breast glands",
                                "cancer in situ", "immune infiltrate"))


def source_paths(repo_root: str | Path, section: str) -> dict[str, Path | None]:
    """Return explicit local source paths, including the older B1 layout."""
    if section not in SECTIONS:
        raise ValueError(f"Unregistered section: {section}")
    root = Path(repo_root).resolve()
    if section == "B1":
        native = root / "data/HER2ST" / PIN / section
        selection = native / "B1_selection.tsv"
        labels = root / "work/research_20260929/endpoint/her2st_B1_labeled_coordinates.tsv"
        ids = None
    else:
        native = root / "work/research_20260929/her2st_cohort_inputs" / section
        metadata = root / "work/research_20260930/her2st_metadata/data"
        selection = metadata / "ST-spotfiles" / f"{section}_selection.tsv"
        labels = metadata / "ST-pat/lbl" / f"{section}_labeled_coordinates.tsv"
        ids = native / f"{section}_spot_ids.json"
    return {"he_image": native / IMAGE_NAMES[section], "selection": selection,
            "labels": labels, "count_ids_metadata": ids,
            "count_file": native / f"{section}.tsv.gz"}


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def _label_coordinate(value: str) -> float:
    # Literal source NA is unavailable geometry, never an inferred location.
    return float("nan") if value.strip().lower() in ("na", "nan", "") else float(value)


def _count_ids(paths: dict[str, Path | None]) -> list[str]:
    metadata = paths["count_ids_metadata"]
    if metadata is not None:
        return json.loads(metadata.read_text(encoding="utf-8-sig"))
    # B1 predates the ID-only metadata cache. Decode the first field only.
    # The numeric payload stays uninterpreted bytes; no float/int conversion.
    with gzip.open(paths["count_file"], "rb") as stream:
        next(stream)
        return [row.split(b"\t", 1)[0].decode("utf-8") for row in stream]


def incidence(edges: np.ndarray, n_nodes: int) -> np.ndarray:
    out = np.zeros((len(edges), n_nodes), dtype=np.float64)
    if len(edges):
        out[np.arange(len(edges)), edges[:, 0]] = 1
        out[np.arange(len(edges)), edges[:, 1]] = -1
    return out


def _affine(source: np.ndarray, target: np.ndarray) -> dict[str, Any]:
    design = np.column_stack((source, np.ones(len(source))))
    coefficients, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    errors = np.linalg.norm(design @ coefficients - target, axis=1)
    return {"coefficients": coefficients, "rank": int(rank),
            "max_error_pixels": float(errors.max()),
            "rms_error_pixels": float(np.sqrt(np.mean(errors ** 2)))}


def build_geometry(section: str, selections: list[dict[str, str]],
                   labels: list[dict[str, str]], count_ids: list[str]) -> dict[str, Any]:
    """Build geometry only; count IDs are used solely for truth availability."""
    if not selections:
        raise ValueError("No selected geometry")
    by_grid: dict[tuple[int, int], dict[str, str]] = {}
    unmatched = []
    for row_number, row in enumerate(labels, start=2):
        xy = np.asarray([_label_coordinate(row["x"]), _label_coordinate(row["y"])])
        if not np.isfinite(xy).all():
            unmatched.append({"source_row": row_number, "reason": "nonfinite_grid",
                              "original_row": dict(row)})
            continue
        key = tuple(int(v) for v in np.rint(xy))
        if key in by_grid:
            raise ValueError(f"Duplicate finite label grid: {key}")
        by_grid[key] = row
    grid = []
    pixels = []
    adjusted = []
    compartments = []
    annotation_pixels = []
    spot_ids = []
    for row in selections:
        xy = np.asarray([float(row["x"]), float(row["y"])])
        if not np.isfinite(xy).all() or not np.array_equal(xy, np.rint(xy)):
            raise ValueError("Selection grid must be finite exact integer indices")
        if row["selected"] != "1":
            raise ValueError("Unselected source row in registered selection")
        key = tuple(int(v) for v in xy)
        if key not in by_grid:
            raise ValueError(f"Selected site lacks finite morphology label: {key}")
        label = by_grid[key]
        grid.append(key)
        pixels.append([float(row["pixel_x"]), float(row["pixel_y"])])
        adjusted.append([float(row["new_x"]), float(row["new_y"])])
        annotation_pixels.append([float(label["pixel_x"]), float(label["pixel_y"])])
        compartments.append(label["label"])
        spot_ids.append(f"{key[0]}x{key[1]}")
    if len(set(spot_ids)) != len(spot_ids):
        raise ValueError("Duplicate selected grid")
    if len(set(count_ids)) != len(count_ids):
        raise ValueError("Duplicate count-row ID")
    index = {key: i for i, key in enumerate(grid)}
    finite_label_only = sorted(set(by_grid) - set(index))
    for key in finite_label_only:
        unmatched.append({"reason": "finite_label_without_selection", "grid_xy": key,
                          "original_row": dict(by_grid[key])})
    count_only = sorted(set(count_ids) - set(spot_ids))
    if count_only:
        raise ValueError(f"Count IDs outside registered geometry: {count_only}")
    count_id_set = set(count_ids)
    count_present = np.asarray([s in count_id_set for s in spot_ids], dtype=bool)
    grid_array = np.asarray(grid, dtype=np.int64)
    pixel_array = np.asarray(pixels, dtype=np.float64)
    adjusted_array = np.asarray(adjusted, dtype=np.float64)
    annotation_array = np.asarray(annotation_pixels, dtype=np.float64)
    if not (np.isfinite(pixel_array).all() and np.isfinite(adjusted_array).all()
            and np.isfinite(annotation_array).all()):
        raise ValueError("Selected pixel/adjusted coordinates are nonfinite")
    boundary, within, cardinal = [], [], []
    for i, key in enumerate(grid):
        for step in ((1, 0), (0, 1)):
            j = index.get((key[0] + step[0], key[1] + step[1]))
            if j is None:
                continue
            cardinal.append((i, j))
            left, right = compartments[i], compartments[j]
            if {left, right} == {TUMOR, STROMA}:
                boundary.append((i, j) if left == STROMA else (j, i))
            elif left == right and left in KNOWN_COMPARTMENTS:
                within.append((min(i, j), max(i, j)))
    boundary = sorted(boundary)
    within = sorted(within)
    edges = np.asarray(boundary + within, dtype=np.int64).reshape(-1, 2)
    cardinal_array = np.asarray(cardinal, dtype=np.int64).reshape(-1, 2)
    B = incidence(edges, len(grid))
    # Every edge is one nominal native pitch; positive weights have mean
    # weighted degree 1 over all retained nodes, including isolated nodes.
    omega = np.full(len(edges), len(grid) / (2 * len(edges))) if len(edges) else np.empty(0)
    distances = np.linalg.norm(pixel_array[cardinal_array[:, 0]] -
                               pixel_array[cardinal_array[:, 1]], axis=1)
    boundary_nodes = {node for edge in boundary for node in edge}
    # Components of the graph induced by boundary endpoints: within-class
    # cardinal links connect consecutive pieces of the same interface.
    neighbors = {node: set() for node in boundary_nodes}
    for i, j in boundary + within:
        if i in boundary_nodes and j in boundary_nodes:
            neighbors[i].add(j)
            neighbors[j].add(i)
    components = []
    remaining = set(boundary_nodes)
    while remaining:
        seed = min(remaining)
        seen, stack = {seed}, [seed]
        while stack:
            node = stack.pop()
            for adjacent in sorted(neighbors[node]):
                if adjacent not in seen:
                    seen.add(adjacent)
                    stack.append(adjacent)
        remaining.difference_update(seen)
        members = [e for e, pair in enumerate(boundary) if pair[0] in seen]
        components.append(members)
    components.sort(key=lambda members: min(members))
    queries = []

    def add_query(query_id: str, family: str, members: list[int]) -> None:
        gamma = np.zeros(len(edges))
        if members:
            gamma[members] = 1 / len(members)
        row = gamma @ B
        support = np.flatnonzero(row != 0)
        missing = [spot_ids[i] for i in support if not count_present[i]]
        queries.append({"query_id": query_id, "family": family,
                        "edge_indices": np.asarray(members, dtype=np.int64),
                        "gamma": gamma, "row": row,
                        "support_indices": support,
                        "plus_support_spot_ids": [spot_ids[i] for i in support if row[i] > 0],
                        "minus_support_spot_ids": [spot_ids[i] for i in support if row[i] < 0],
                        "missing_truth_spot_ids": missing,
                        "geometry_available": bool(members),
                        "truth_available": bool(members) and not missing,
                        "unavailable_reason": ("no_cardinal_tumor_connective_boundary" if not members
                                               else "missing_count_row_on_fixed_support" if missing else None)})

    add_query(f"{section}:boundary:all", "primary_all_boundary", list(range(len(boundary))))
    for k, members in enumerate(components, 1):
        add_query(f"{section}:boundary:component:{k:03d}", "secondary_component", members)
    for e in range(len(boundary)):
        add_query(f"{section}:boundary:edge:{e:04d}", "fitting_augmentation_single_edge", [e])
    return {"section": section, "spot_ids": spot_ids, "grid_xy": grid_array,
            "grid_adjusted_xy": adjusted_array, "pixel_xy": pixel_array,
            "annotation_pixel_xy": annotation_array, "compartments": compartments,
            "count_row_present": count_present, "unmatched_label_rows": unmatched,
            "finite_label_only_grid": finite_label_only, "count_only_spot_ids": count_only,
            "selection_without_count_row": [s for s, present in zip(spot_ids, count_present) if not present],
            "edges": edges, "B": B, "omega": omega,
            "edge_distance_pixels": np.linalg.norm(pixel_array[edges[:, 0]] - pixel_array[edges[:, 1]], axis=1),
            "edge_distance_native_grid_steps": np.ones(len(edges), dtype=np.int64),
            "edge_nominal_center_distance_um": np.full(len(edges), 200.0),
            "edge_distance_adjusted_grid": np.linalg.norm(adjusted_array[edges[:, 0]] - adjusted_array[edges[:, 1]], axis=1),
            "boundary_edge_indices": np.arange(len(boundary), dtype=np.int64),
            "within_edge_indices": np.arange(len(boundary), len(edges), dtype=np.int64),
            "cardinal_edges": cardinal_array, "boundary_components": components,
            "query_definitions": queries,
            "query_ids": [q["query_id"] for q in queries],
            "query_gamma": np.stack([q["gamma"] for q in queries]),
            "query_rows": np.stack([q["row"] for q in queries]),
            "query_truth_available": np.asarray([q["truth_available"] for q in queries]),
            "mapping_audit": {"adjusted_grid_to_image": _affine(adjusted_array, pixel_array),
                              "integer_grid_to_image": _affine(grid_array, pixel_array),
                              "annotation_pixels_to_image": _affine(annotation_array, pixel_array)},
            "native_pitch_um": 200.0, "nominal_edge_center_distance_um": 200.0,
            "median_native_cardinal_distance_pixels": (float(np.median(distances)) if len(distances) else None),
            "cardinal_distance_pixel_range": ([float(distances.min()), float(distances.max())] if len(distances) else None),
            "microscope_mpp": None, "capture_diameter_um": None,
            "physical_capture_area": None}


def load_geometry(repo_root: str | Path, section: str) -> dict[str, Any]:
    paths = source_paths(repo_root, section)
    result = build_geometry(section, _read_tsv(paths["selection"]),
                            _read_tsv(paths["labels"]), _count_ids(paths))
    result["source_paths"] = paths
    return result


def jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    return value


def file_identity(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    data = path.read_bytes()
    return {"path": path.as_posix(), "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}
