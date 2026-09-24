"""Bounded, exact source-ID inner join for one ST-Net Mendeley v5 section.

The official HEST STReader at 3ddb5eaf5bd2a8133e0c0e8015816489a3d99dc3
inner-joins spot-coordinate and count IDs and treats X/Y as full-resolution
pixel column/row. Its 200 um grid pitch and 100 um capture diameter are nominal
inputs to an estimated scale, not scanner calibration. This adapter does not
rotate, rescale, fit a model, or establish physical registration or efficacy.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import warnings
from typing import Iterator

import numpy as np
from PIL import Image


_ROLES = ("count_matrix", "histology_image", "spot_coordinates")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_GRID_ID = re.compile(r"([0-9]+)x([0-9]+)\Z")
_PLAIN_INTEGRAL = re.compile(r"(?:0|[1-9][0-9]*)(?:\.0+)?\Z")
_MAX_COUNT = np.iinfo(np.int64).max


@dataclass(frozen=True)
class Spot:
    source_id: str
    grid_row: int
    grid_col: int
    x: float  # Raw full-resolution image column; no rounding here.
    y: float  # Raw full-resolution image row; no rounding here.


@dataclass(frozen=True)
class SectionData:
    section: str
    source_patient_label: str
    gene_ids: tuple[str, ...]
    spots: tuple[Spot, ...]  # Exact coordinate/count ID intersection, coordinate-file order.
    counts: np.ndarray  # Joined spot x gene, same order; read-only.
    excluded_count_ids: tuple[str, ...]  # Count rows lacking coordinates.
    repository_root: Path
    image_path: Path
    image_width: int
    image_height: int
    max_image_pixels: int
    manifest_sha256: str
    catalog_manifest_sha256: str | None
    source_files: tuple[dict, ...]
    excluded_coordinate_ids: tuple[str, ...] = ()  # Coordinate rows without count IDs.


@dataclass(frozen=True)
class Crop:
    source_id: str
    x: float
    y: float
    center_col: int
    center_row: int
    padding_left_top_right_bottom: tuple[int, int, int, int]
    image: Image.Image


def _positive_int(value: object, label: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _read_manifest(path: Path) -> tuple[dict, str]:
    path = path.resolve(strict=True)
    if path.stat().st_size > 4 * 1024**2:
        raise ValueError("manifest exceeds 4 MiB")
    raw = path.read_bytes()
    manifest = json.loads(raw)
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be a JSON object")
    if manifest.get("schema") == "virtualst.public_structural_probe.v1":
        if not isinstance(manifest.get("files"), list):
            raise ValueError("probe manifest has no file list")
    elif manifest.get("schema_version") == 1 and isinstance(manifest.get("core_files"), list):
        pass
    else:
        raise ValueError("unsupported public ST-Net manifest")
    return manifest, sha256(raw).hexdigest()


def _descriptors(manifest: dict, section: str) -> dict[str, dict]:
    files = manifest.get("files", manifest.get("core_files"))
    if not isinstance(files, list):
        raise ValueError("manifest file list is missing")
    if manifest.get("schema") == "virtualst.public_structural_probe.v1":
        # Historical B12 `selection` is explanatory prose, not a machine ID.
        # The three file descriptors carry the binding section identity.
        if ({item.get("section") for item in files if isinstance(item, dict)} != {section}
                or len(files) != len(_ROLES)):
            raise ValueError("probe file sections differ from requested section")
        if manifest.get("selected_section") is not None and manifest["selected_section"] != section:
            raise ValueError("explicit selected_section differs from requested section")
    chosen: dict[str, dict] = {}
    patient_labels = set()
    for item in files:
        if not isinstance(item, dict) or item.get("section") != section:
            continue
        role = item.get("role")
        if role not in _ROLES or role in chosen:
            raise ValueError("duplicate or unsupported section file role")
        chosen[role] = item
        patient_labels.add(item.get("source_patient_label"))
    if set(chosen) != set(_ROLES) or len(patient_labels) != 1 or not next(iter(patient_labels)):
        raise ValueError("section needs three roles and one source patient label")
    if manifest.get("schema") == "virtualst.public_structural_probe.v1":
        expected_total = sum(_positive_int(d.get("bytes"), "declared bytes") for d in chosen.values())
        if manifest.get("expected_total_bytes") != expected_total:
            raise ValueError("probe total byte declaration mismatch")
    return chosen


def _verified_path(descriptor: dict, root: Path) -> Path:
    name = descriptor.get("destination")
    if not isinstance(name, str) or not name:
        raise ValueError("source destination is missing")
    relative = Path(name)
    if relative.is_absolute() or relative.drive or ".." in relative.parts:
        raise ValueError("source destination must be relative inside repository")
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file() or path.name != descriptor.get("filename"):
        raise ValueError("source destination escapes repository or has wrong filename")
    size = _positive_int(descriptor.get("bytes"), "declared bytes")
    digest = descriptor.get("sha256")
    if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
        raise ValueError("source SHA-256 declaration is invalid")
    if path.stat().st_size != size:
        raise ValueError(f"source byte length mismatch: {relative}")
    hasher = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024**2), b""):
            hasher.update(chunk)
    if hasher.hexdigest() != digest:
        raise ValueError(f"source SHA-256 mismatch: {relative}")
    return path


def _read_image_header(path: Path, max_image_pixels: int) -> tuple[int, int]:
    # PIL emits a warning above its default advisory limit before callers can
    # inspect the header; the explicit per-call ceiling below is authoritative.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        with Image.open(path) as image:
            width, height = image.size
            if width < 1 or height < 1 or width * height > max_image_pixels:
                raise ValueError("image exceeds explicit decode pixel ceiling")
            if image.mode != "RGB":
                raise ValueError("histology image must be RGB; no implicit conversion")
            if image.getexif().get(274, 1) != 1:
                raise ValueError("EXIF orientation requires explicit source registration audit")
    return width, height


def _read_coordinates(path: Path, width: int, height: int, max_coordinate_rows: int) -> tuple[Spot, ...]:
    # Width/height are checked on joined spots after count IDs are known. A
    # coordinate-only source row cannot invalidate the retained inner join.
    spots: list[Spot] = []
    seen: set[str] = set()
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
        rows = csv.reader(handle)
        header = next(rows, None)
        if header is None or len(header) != 3 or header[1:] != ["X", "Y"]:
            raise ValueError("coordinate header must have source ID, X and Y")
        for line, row in enumerate(rows, 2):
            if len(spots) >= max_coordinate_rows:
                raise ValueError("coordinate row ceiling exceeded")
            if len(row) != 3:
                raise ValueError(f"coordinate row width mismatch at line {line}")
            source_id = row[0]
            match = _GRID_ID.fullmatch(source_id)
            if match is None or source_id in seen:
                raise ValueError(f"duplicate or invalid coordinate source ID at line {line}")
            seen.add(source_id)
            try:
                x, y = float(row[1]), float(row[2])
            except ValueError as exc:
                raise ValueError(f"invalid coordinate at line {line}") from exc
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError(f"nonfinite coordinate at line {line}")
            spots.append(Spot(source_id, int(match[1]), int(match[2]), x, y))
    if not spots:
        raise ValueError("coordinate table has no spots")
    return tuple(spots)


def _read_counts(
    path: Path, spots: tuple[Spot, ...], max_genes: int,
    max_count_rows: int, max_selected_count_bytes: int,
) -> tuple[tuple[str, ...], tuple[Spot, ...], np.ndarray, tuple[str, ...], tuple[str, ...]]:
    coordinate_ids = {spot.source_id for spot in spots}
    count_ids: list[str] = []
    seen: set[str] = set()
    # The first pass examines IDs and row widths only. This gives an exact
    # inner-join shape before allocation; no missing coordinate receives data.
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
        rows = csv.reader(handle, delimiter="\t")
        header = next(rows, None)
        if header is None or len(header) < 2:
            raise ValueError("count table has no genes")
        gene_ids = tuple(header[1:])
        if len(gene_ids) > max_genes:
            raise ValueError("gene ceiling exceeded")
        if any(not gene for gene in gene_ids) or len(set(gene_ids)) != len(gene_ids):
            raise ValueError("empty or duplicate gene names")
        for line, row in enumerate(rows, 2):
            if len(count_ids) >= max_count_rows:
                raise ValueError("count row ceiling exceeded")
            if len(row) != len(header):
                raise ValueError(f"count row width mismatch at line {line}")
            source_id = row[0]
            if _GRID_ID.fullmatch(source_id) is None:
                raise ValueError(f"invalid count source ID at line {line}")
            if source_id in seen:
                raise ValueError(f"duplicate count source ID at line {line}")
            seen.add(source_id)
            count_ids.append(source_id)
    joined_spots = tuple(spot for spot in spots if spot.source_id in seen)
    if not joined_spots:
        raise ValueError("empty exact coordinate/count ID intersection")
    excluded_coordinates = tuple(spot.source_id for spot in spots if spot.source_id not in seen)
    excluded_counts = tuple(source_id for source_id in count_ids if source_id not in coordinate_ids)
    bytes_required = len(joined_spots) * len(gene_ids) * np.dtype("int64").itemsize
    if bytes_required > max_selected_count_bytes:
        raise ValueError("selected count matrix byte ceiling exceeded")
    selected = np.empty((len(joined_spots), len(gene_ids)), dtype=np.int64)
    lookup = {spot.source_id: i for i, spot in enumerate(joined_spots)}
    # Validate counts for every source row, including count-only rows. Preserve
    # their explicit exclusion, without nearest-neighbor or rounded-ID repair.
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
        rows = csv.reader(handle, delimiter="\t")
        if next(rows, None) != header:
            raise ValueError("count matrix header changed between ID and value passes")
        for line, (expected_id, row) in enumerate(zip(count_ids, rows, strict=True), 2):
            if len(row) != len(header) or row[0] != expected_id:
                raise ValueError(f"count matrix IDs changed between passes at line {line}")
            try:
                numbers = np.fromiter((_parse_count(value) for value in row[1:]), dtype=np.int64,
                                      count=len(gene_ids))
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"counts must be finite nonnegative exact integers at line {line}") from exc
            position = lookup.get(expected_id)
            if position is not None:
                selected[position] = numbers
    selected.setflags(write=False)
    return gene_ids, joined_spots, selected, excluded_coordinates, excluded_counts


def _parse_count(value: str) -> int:
    """Parse integer-valued source text without float rounding of large counts."""
    if _PLAIN_INTEGRAL.fullmatch(value):
        number = int(value.split(".", 1)[0])
    else:
        try:
            decimal = Decimal(value)
        except InvalidOperation as exc:
            raise ValueError("invalid count text") from exc
        if not decimal.is_finite() or decimal < 0 or decimal != decimal.to_integral_value():
            raise ValueError("count is nonfinite, negative or fractional")
        if decimal > _MAX_COUNT:
            raise ValueError("count exceeds int64")
        number = int(decimal)
    if number > _MAX_COUNT:
        raise ValueError("count exceeds int64")
    return number


def load_section(
    manifest_path: str | Path,
    section: str,
    *,
    repository_root: str | Path,
    catalog_manifest_path: str | Path | None = None,
    max_image_pixels: int = 100_000_000,
    max_selected_count_bytes: int = 128 * 1024**2,
    max_genes: int = 50_000,
    max_count_rows: int = 10_000,
    max_coordinate_rows: int = 10_000,
) -> SectionData:
    """Validate hashes and load one section; retain only exact matched count rows.

    `catalog_manifest_path` can bind a one-section B12 probe to the B11 source
    catalog. Coordinate order, float XY and exact source-ID equality are kept.
    """
    if not isinstance(section, str) or not section:
        raise ValueError("section must be a nonempty source identifier")
    for label, value in (("max_image_pixels", max_image_pixels),
                         ("max_selected_count_bytes", max_selected_count_bytes),
                         ("max_genes", max_genes), ("max_count_rows", max_count_rows),
                         ("max_coordinate_rows", max_coordinate_rows)):
        _positive_int(value, label)
    root = Path(repository_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("repository_root must be a directory")
    manifest, manifest_hash = _read_manifest(Path(manifest_path))
    descriptors = _descriptors(manifest, section)
    catalog_hash = None
    if catalog_manifest_path is not None:
        catalog, catalog_hash = _read_manifest(Path(catalog_manifest_path))
        catalog_descriptors = _descriptors(catalog, section)
        for role in _ROLES:
            keys = ("source_patient_label", "section", "role", "filename", "bytes", "sha256", "destination")
            if tuple(descriptors[role].get(k) for k in keys) != tuple(catalog_descriptors[role].get(k) for k in keys):
                raise ValueError(f"probe and catalog disagree for {role}")
        if manifest.get("source_url") != catalog.get("source_url"):
            raise ValueError("probe and catalog source URLs disagree")
    paths = {role: _verified_path(descriptors[role], root) for role in _ROLES}
    width, height = _read_image_header(paths["histology_image"], max_image_pixels)
    spots = _read_coordinates(paths["spot_coordinates"], width, height, max_coordinate_rows)
    gene_ids, joined_spots, counts, excluded_coordinates, excluded_counts = _read_counts(
        paths["count_matrix"], spots, max_genes, max_count_rows, max_selected_count_bytes)
    if any(not (0 <= spot.x < width and 0 <= spot.y < height) for spot in joined_spots):
        raise ValueError("joined coordinate outside raw image bounds")
    _verified_path(descriptors["count_matrix"], root)  # Detect mutation across the two gzip passes.
    return SectionData(
        section=section,
        source_patient_label=descriptors["count_matrix"]["source_patient_label"],
        gene_ids=gene_ids,
        spots=joined_spots,
        counts=counts,
        excluded_coordinate_ids=excluded_coordinates,
        excluded_count_ids=excluded_counts,
        repository_root=root,
        image_path=paths["histology_image"],
        image_width=width,
        image_height=height,
        max_image_pixels=max_image_pixels,
        manifest_sha256=manifest_hash,
        catalog_manifest_sha256=catalog_hash,
        source_files=tuple(dict(descriptors[role]) for role in _ROLES),
    )


def _patch_shape(patch_size: int | tuple[int, int]) -> tuple[int, int]:
    if type(patch_size) is int:
        width = height = _positive_int(patch_size, "patch_size")
    elif isinstance(patch_size, tuple) and len(patch_size) == 2:
        width = _positive_int(patch_size[0], "patch width")
        height = _positive_int(patch_size[1], "patch height")
    else:
        raise ValueError("patch_size must be an integer or (width, height)")
    if width * height > 1_000_000:
        raise ValueError("patch exceeds one-million-pixel ceiling")
    return width, height


def iter_crops(data: SectionData, patch_size: int | tuple[int, int], *,
               border: str = "reject", pad_rgb: tuple[int, int, int] = (0, 0, 0)) -> Iterator[Crop]:
    """Yield raw-orientation RGB crops, one at a time, without rescaling.

    Python `round` gives ties-to-even pixel centers. The original floating XY
    remains in each Crop. A padded crop reports every missing border pixel.
    """
    width, height = _patch_shape(patch_size)
    if border not in ("reject", "pad"):
        raise ValueError("border must be 'reject' or 'pad'")
    if (not isinstance(pad_rgb, tuple) or len(pad_rgb) != 3 or
            any(type(channel) is not int or not 0 <= channel <= 255 for channel in pad_rgb)):
        raise ValueError("pad_rgb must be an RGB byte tuple")
    if data.image_width * data.image_height > data.max_image_pixels:
        raise ValueError("image exceeds explicit decode pixel ceiling")
    boxes = []
    for spot in data.spots:
        center_col, center_row = round(spot.x), round(spot.y)
        if not (0 <= center_col < data.image_width and 0 <= center_row < data.image_height):
            raise ValueError(f"rounded pixel center outside image for source ID {spot.source_id}")
        left, top = center_col - width // 2, center_row - height // 2
        right, bottom = left + width, top + height
        padding = (max(0, -left), max(0, -top),
                   max(0, right - data.image_width), max(0, bottom - data.image_height))
        if border == "reject" and any(padding):
            raise ValueError(f"crop crosses image border for source ID {spot.source_id}")
        boxes.append((spot, center_col, center_row, (left, top, right, bottom), padding))
    image_descriptor = next(d for d in data.source_files if d["role"] == "histology_image")
    if _verified_path(image_descriptor, data.repository_root) != data.image_path:
        raise ValueError("image destination changed since section load")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        with Image.open(data.image_path) as image:
            if (image.size != (data.image_width, data.image_height) or image.mode != "RGB"
                    or image.getexif().get(274, 1) != 1):
                raise ValueError("image header or orientation changed since section load")
            for spot, center_col, center_row, (left, top, right, bottom), padding in boxes:
                if any(padding):
                    patch = Image.new("RGB", (width, height), pad_rgb)
                    valid = image.crop((max(0, left), max(0, top),
                                        min(data.image_width, right), min(data.image_height, bottom)))
                    patch.paste(valid, (padding[0], padding[1]))
                else:
                    patch = image.crop((left, top, right, bottom))
                yield Crop(spot.source_id, spot.x, spot.y, center_col, center_row, padding, patch)


def audit_grid_scale(data: SectionData, *, nominal_pitch_um: float = 200.0) -> dict:
    """Fit source grid indices to supplied XY; report nominal-pitch estimate only."""
    if not math.isfinite(nominal_pitch_um) or nominal_pitch_um <= 0:
        raise ValueError("nominal_pitch_um must be finite and positive")
    if len(data.spots) < 3:
        raise ValueError("at least three grid spots are needed for affine audit")
    grid = np.asarray([(1, s.grid_row, s.grid_col) for s in data.spots], dtype=np.float64)
    xy = np.asarray([(s.x, s.y) for s in data.spots], dtype=np.float64)
    coefficients, _, rank, _ = np.linalg.lstsq(grid, xy, rcond=None)
    if rank != 3:
        raise ValueError("grid coordinates cannot identify a two-axis affine map")
    row_vector = coefficients[1]
    col_vector = coefficients[2]
    row_pitch, col_pitch = float(np.linalg.norm(row_vector)), float(np.linalg.norm(col_vector))
    if row_pitch <= 0 or col_pitch <= 0:
        raise ValueError("grid affine vectors have zero pitch")
    residual_norm = np.linalg.norm(xy - grid @ coefficients, axis=1)
    cosine = float(np.clip(np.dot(row_vector, col_vector) / (row_pitch * col_pitch), -1, 1))
    return {
        "method": "least_squares_affine_grid_to_supplied_full_resolution_XY",
        "spot_count": len(data.spots),
        "intercept_xy_px": coefficients[0].tolist(),
        "grid_row_step_xy_px": row_vector.tolist(),
        "grid_col_step_xy_px": col_vector.tolist(),
        "grid_row_pitch_px": row_pitch,
        "grid_col_pitch_px": col_pitch,
        "axis_angle_deg": math.degrees(math.acos(cosine)),
        "anisotropy_ratio": max(row_pitch, col_pitch) / min(row_pitch, col_pitch),
        "residual_rms_px": float(np.sqrt(np.mean(residual_norm**2))),
        "residual_max_px": float(np.max(residual_norm)),
        "nominal_grid_pitch_um": float(nominal_pitch_um),
        "mpp_row_estimated_from_nominal_pitch": nominal_pitch_um / row_pitch,
        "mpp_col_estimated_from_nominal_pitch": nominal_pitch_um / col_pitch,
        "mpp_estimated_from_nominal_pitch": nominal_pitch_um / math.sqrt(row_pitch * col_pitch),
        "interpretation": "nominal grid-pitch estimate; not calibrated scanner microns per pixel or proof of image registration",
    }
