"""New card-gated native data contract for the aligned-relation screen.

No legacy scientific imports, validators, readers or fits. Construction and
build_contract consume metadata only. Payload access needs a separate NEW card.
Image mappings deliberately contain neither truth nor a report operator.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from copy import deepcopy
import csv
import gzip
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
import platform
from types import MappingProxyType

import numpy as np

SECTIONS = ("A1", "B1", "C1", "D1", "E1", "F1", "G2", "H1")
NATIVE_N = dict(zip(SECTIONS, (348, 295, 177, 309, 587, 691, 467, 613)))
SOURCE_VERSION = "85df7411b987a7dec3feff9718b869a7a82091ec"
ROW_CONFIG = "f79d1d9ee24a6a930b56527cc422a537c6f3f2ee4b3b9296078a4e5103df94c9"
TARGET = {"markers": ["CD3D", "TRAC"], "denominator": "ENTIRE_PUBLISHED_SECTION_FEATURE_CATALOG",
          "arithmetic": "reportunits=5000*(CD3D+TRAC)/total; y=reportunits/5000",
          "validity": "finite_both_markers_and_total_gt_1", "invalid": "NaN",
          "source_version": SOURCE_VERSION}
IMAGE_KEYS = frozenset(("patient", "native_ids", "embeddings", "he_metadata", "grid_coordinates"))
TRUTH_KEYS = frozenset(("patient", "native_ids", "y_fraction", "valid"))
BASELINE_SOURCES = ("src/m1_relative_risk_data.py", "src/m1_soft_reference_data.py",
                    "src/m1_soft_reference_learner.py")


class DataContractError(ValueError):
    """Identity, role, schema or target has failed closed."""


class PayloadNotReleased(RuntimeError):
    """No actual payload may open without the new release."""


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def software_versions():
    return {"python": platform.python_version(), "numpy": np.__version__}


def roles():
    return [{"held": p, "tuner": "B1" if p == "A1" else "A1",
             "inner": [q for q in SECTIONS if q not in (p, "B1" if p == "A1" else "A1")],
             "outer": [q for q in SECTIONS if q != p]} for p in SECTIONS]


def _pin(value):
    return {"path": value["path"], "bytes": value["bytes"],
            "sha256": value.get("sha256", value.get("declared_identity", {}).get("sha256"))}


def build_contract(metadata, versions):
    """Pure assembly from the audited input report; no file, import or fit call."""
    images = {r["patient"]: r for r in metadata["image_inputs"]}
    rnas = {r["patient"]: r for r in metadata["RNA_pointer_metadata"]}
    pins = metadata["text_and_opaque_pins"]
    inputs = {}
    for p in SECTIONS:
        im, rn = images[p], rnas[p]
        old = rn["historical_measurement_metadata"]
        inputs[p] = {"native_N": metadata["native_N"][p],
                     "catalog_size": old["published_feature_catalog_size"],
                     "encoder": _pin(im["encoder"]), "geometry": _pin(im["frozen_geometry"]),
                     "rna": _pin(rn["pointer_only"]), "operator_sha256": im["operator_sha256_declared"],
                     "observation": deepcopy(old)}
    row = {}
    for r in metadata["baseline_catalog"]:
        if r["held"]:
            p = r["recipient"]
            row[p] = {"fitting": r["fitting"], "recipient": p, "npz": _pin(r["NPZ_identity"]),
                      "json": _pin(r["JSON_identity"]), "source_config_key": ROW_CONFIG,
                      "source_order_lineage": "PINNED_ORIGINAL_ENCODER_GEOMETRY_ORDER"}
    return {"schema": 1, "kind": "ALIGNED_RELATION_DATA_CONTRACT_V1", "synthetic": False,
            "sections": list(SECTIONS), "roles": deepcopy(metadata["roles"]),
            "software_versions": dict(versions), "target": deepcopy(TARGET), "inputs": inputs,
            "source_locks": {p: pins[p]["sha256"] for p in BASELINE_SOURCES},
            "baseline_source_config": {"key": ROW_CONFIG, "policy": ["ROW_RESIDUAL", .5, .01]},
            "row": row, "measurement": _pin(pins[
                "experiments/M1_RELATIVE_RISK_CORRECTION_REAL_V2/run01/measurement.json"])}


def _path(root, relative):
    p = Path(relative)
    if p.is_absolute() or ".." in p.parts:
        raise DataContractError("source path must be relative and confined")
    result = (root / p).resolve()
    if not result.is_relative_to(root):
        raise DataContractError("source escapes root")
    return result


def payload_pins(contract):
    out = {}
    for v in contract["inputs"].values():
        for name in ("encoder", "geometry", "rna"):
            pin = v[name]
            if pin["path"] in out and out[pin["path"]] != pin:
                raise DataContractError("inconsistent duplicate source identity")
            out[pin["path"]] = pin
    for v in contract["row"].values():
        for name in ("npz", "json"):
            pin = v[name]
            if pin["path"] in out and out[pin["path"]] != pin:
                raise DataContractError("inconsistent duplicate ROW identity")
            out[pin["path"]] = pin
    out[contract["measurement"]["path"]] = contract["measurement"]
    return out


def validate_contract(contract, root):
    """Opaque metadata validation only; does not hash/open any payload."""
    root = Path(root).resolve()
    if (contract.get("schema") != 1 or contract.get("kind") != "ALIGNED_RELATION_DATA_CONTRACT_V1"
            or contract.get("sections") != list(SECTIONS) or contract.get("roles") != roles()
            or contract.get("target") != TARGET or set(contract.get("inputs", {})) != set(SECTIONS)
            or set(contract.get("row", {})) != set(SECTIONS)
            or contract.get("software_versions") != software_versions()
            or type(contract.get("synthetic")) is not bool):
        raise DataContractError("new contract sections/roles/target/software identity")
    if contract.get("baseline_source_config") != {"key": ROW_CONFIG, "policy": ["ROW_RESIDUAL", .5, .01]}:
        raise DataContractError("immutable ROW configuration")
    if set(contract.get("source_locks", {})) != set(BASELINE_SOURCES):
        raise DataContractError("immutable ROW source lineage required")
    for p, role in zip(SECTIONS, roles()):
        v, r = contract["inputs"][p], contract["row"][p]
        if (type(v["native_N"]) is not int or v["native_N"] < 1 or
                (not contract["synthetic"] and v["native_N"] != NATIVE_N[p]) or
                type(v["catalog_size"]) is not int or v["catalog_size"] < 2 or
                r["fitting"] != role["outer"] or r["recipient"] != p or
                r["source_config_key"] != ROW_CONFIG or
                r["source_order_lineage"] != "PINNED_ORIGINAL_ENCODER_GEOMETRY_ORDER"):
            raise DataContractError("native count/catalog/ROW exact outer role")
        obs = v["observation"]
        if (obs["count_source_sha256"] != v["rna"]["sha256"] or
                obs["published_feature_catalog_size"] != v["catalog_size"] or
                obs["operator_sha256"] != v["operator_sha256"] or type(obs["available"]) is not bool):
            raise DataContractError("source/catalog/operator observation join")
        if not contract["synthetic"] and obs["available"] != (p not in ("C1", "H1")):
            raise DataContractError("frozen C1/H1 primary availability")
    for pin in payload_pins(contract).values():
        _path(root, pin["path"])
        if (type(pin["bytes"]) is not int or pin["bytes"] < 1 or
                not isinstance(pin["sha256"], str) or len(pin["sha256"]) != 64 or
                any(c not in "0123456789abcdef" for c in pin["sha256"])):
            raise DataContractError("opaque source identity schema")
        if contract["synthetic"] and not pin["path"].replace("\\", "/").startswith("work/aligned_relation_data_v1/"):
            raise DataContractError("synthetic fixture must stay in assigned ignored work")
    if not contract["synthetic"]:
        key = canonical_sha({"policy": ["ROW_RESIDUAL", .5, .01], "sources": {
            Path(k).name: v for k, v in contract["source_locks"].items()}})
        if key != ROW_CONFIG:
            raise DataContractError("ROW source hashes/config identity")
    return canonical_sha(contract)


def _ro(value):
    result = np.array(value, copy=True)
    result.setflags(write=False)
    return result


def _ids(value, n):
    if (len(value) != n or any(not isinstance(x, (str, np.str_)) or not str(x) for x in value)
            or len(set(map(str, value))) != n):
        raise DataContractError("unique immutable native IDs required")
    return tuple(map(str, value))


class AlignedRelationData:
    """Lazy image/role-separated truth/ROW reader with explicit cost journal.

    A source failure poisons that source for this instance; no implicit retry.
    Truth may be decoded once per section, but every return checks its explicit
    F_fit/tuner/evaluator purpose and records its exact recipient/role.
    """
    def __init__(self, root, contract, release=None, ledger=None):
        self.root = Path(root).resolve()
        self._contract = deepcopy(dict(contract))
        self.contract_sha256 = validate_contract(self._contract, self.root)
        self.ledger = ledger if ledger is not None else {}
        self.ledger.setdefault("counters", {})
        self.ledger.setdefault("events", [])
        self._release = deepcopy(release)
        self._images, self._geometry, self._reports = {}, {}, {}
        self._truth_cache, self._row_cache, self._failed = {}, {}, set()
        self._measurement = None
        self._authorized = False

    def _inc(self, key, value=1):
        c = self.ledger["counters"]
        c[key] = c.get(key, 0) + value

    def _event(self, **record):
        self.ledger["events"].append(record)

    def _authorize(self):
        if self._authorized:
            return
        if self._release is None:
            raise PayloadNotReleased("new card release absent; no payload has opened")
        synthetic = self._contract["synthetic"]
        kind = "ALIGNED_RELATION_SYNTHETIC_IO_RELEASE_V1" if synthetic else "ALIGNED_RELATION_NEW_CARD_RELEASE_V1"
        if self._release.get("kind") != kind:
            raise PayloadNotReleased("new release kind mismatch")
        pin = self._release["card"]
        if synthetic and not pin["path"].replace("\\", "/").startswith("work/aligned_relation_data_v1/"):
            raise PayloadNotReleased("synthetic release card location")
        card = self._json(pin, "new_card_metadata")
        if (card.get("payload_release") is not True or card.get("data_contract_sha256") != self.contract_sha256
                or card.get("software_versions") != software_versions()
                or card.get("kind") != kind
                or card.get("input_locks") != {p: v["sha256"] for p, v in payload_pins(self._contract).items()}):
            raise PayloadNotReleased("new card data/software/input locks mismatch")
        source = Path(__file__).resolve()
        content = source.read_bytes()
        self._inc("source_lock_files")
        self._inc("source_lock_bytes", len(content))
        if card.get("source_locks", {}).get("src/m1_aligned_relation_data_v1.py") != hashlib.sha256(content).hexdigest():
            raise PayloadNotReleased("new reader source not frozen in card")
        if not synthetic:
            for rel, expected in self._contract["source_locks"].items():
                b = _path(self.root, rel).read_bytes()
                self._inc("source_lock_files")
                self._inc("source_lock_bytes", len(b))
                if hashlib.sha256(b).hexdigest() != expected or card["source_locks"].get(rel) != expected:
                    raise PayloadNotReleased("immutable ROW source lineage changed")
        self._authorized = True
        self._event(kind="release", synthetic=synthetic, card_sha256=pin["sha256"], contract_sha256=self.contract_sha256)

    def _bytes(self, pin, purpose):
        rel = pin["path"]
        if rel in self._failed:
            raise DataContractError("preserved failed source; no retry")
        self._inc("reader_open_attempts")
        try:
            with _path(self.root, rel).open("rb") as f:
                b = f.read()
            self._inc("reader_files")
            self._inc("reader_bytes", len(b))
            if len(b) != pin["bytes"] or hashlib.sha256(b).hexdigest() != pin["sha256"]:
                raise DataContractError("source byte identity changed:" + rel)
            self._event(kind="read", purpose=purpose, path=rel, bytes=len(b), sha256=pin["sha256"])
            return b
        except Exception as exc:
            self._failed.add(rel)
            self._inc("reader_failures")
            self._event(kind="read_failure", purpose=purpose, path=rel, error=type(exc).__name__)
            raise

    def _json(self, pin, purpose):
        try:
            v = json.loads(self._bytes(pin, purpose).decode("utf-8-sig"))
            self._inc("json_parses")
            def count(x):
                if isinstance(x, dict):
                    return len(x) + sum(count(y) for y in x.values())
                if isinstance(x, list):
                    return sum(count(y) for y in x)
                return 0
            self._inc("json_keys_parsed", count(v))
            return v
        except Exception:
            self._failed.add(pin["path"])
            raise

    def _npz(self, pin, keys, exact=False):
        try:
            b = self._bytes(pin, "NPZ")
            with np.load(BytesIO(b), allow_pickle=False) as a:
                self._inc("npz_containers")
                self._inc("npz_keys_discovered", len(a.files))
                if not set(keys).issubset(a.files) or (exact and set(keys) != set(a.files)):
                    raise DataContractError("NPZ key schema")
                out = {key: a[key] for key in keys}
            for key, v in out.items():
                self._inc("npz_arrays_read")
                self._inc("npz_array_bytes", v.nbytes)
                self._inc("npz_array_rows", len(v) if v.ndim else 1)
                self._inc("npz_array_columns", v.shape[1] if v.ndim > 1 else 1)
                self._event(kind="array", path=pin["path"], key=key, shape=list(v.shape), dtype=str(v.dtype), bytes=v.nbytes)
            return out
        except Exception:
            self._failed.add(pin["path"])
            raise

    def image(self, patient):
        if patient not in SECTIONS:
            raise DataContractError("undeclared image patient")
        self._authorize()
        if patient in self._images:
            self._inc("image_cache_hits")
            return self._images[patient]
        entry = self._contract["inputs"][patient]
        n = entry["native_N"]
        g = self._json(entry["geometry"], "frozen_geometry")
        a = self._npz(entry["encoder"], ("embeddings", "spot_ids", "grid_xy", "pixel_xy"), exact=True)
        ids = _ids(g["spot_ids"], n)
        x, grid, pixel = a["embeddings"], a["grid_xy"], a["pixel_xy"]
        if (not self._contract["synthetic"] and g.get("section") != patient):
            raise DataContractError("geometry section identity")
        if (x.shape != (n, 768) or not np.issubdtype(x.dtype, np.floating) or not np.isfinite(x).all()
                or _ids(a["spot_ids"], n) != ids or grid.shape != (n, 2)
                or pixel.shape != (n, 2) or not np.isfinite(grid).all() or not np.isfinite(pixel).all()
                or not np.array_equal(grid, g["grid_xy"])
                or not np.allclose(pixel, g["pixel_xy"], rtol=0, atol=1e-12)):
            raise DataContractError("frozen native image/geometry shape/order/coordinates")
        labels, present = g["compartments"], g["count_row_present"]
        if (len(labels) != n or len(present) != n or any(type(v) is not str for v in labels)
                or any(type(v) is not bool for v in present)):
            raise DataContractError("frozen native compartment/count-ID schema")
        tumor = np.asarray(labels) == "invasive cancer"
        stroma = np.asarray(labels) == "connective tissue"
        neighbors, seeds, seen = [[] for _ in range(n)], set(), set()
        for edge in g["cardinal_edges"]:
            if (not isinstance(edge, list) or len(edge) != 2 or any(type(i) is not int or i < 0 or i >= n for i in edge)
                    or edge[0] == edge[1] or tuple(sorted(edge)) in seen):
                raise DataContractError("frozen native cardinal edge schema")
            i, j = edge
            seen.add(tuple(sorted(edge)))
            if np.abs(grid[i] - grid[j]).sum() != 1:
                raise DataContractError("noncardinal native edge")
            if tumor[i] and tumor[j]:
                neighbors[i].append(j)
                neighbors[j].append(i)
            if tumor[i] and stroma[j]: seeds.add(i)
            if tumor[j] and stroma[i]: seeds.add(j)
        depth = np.full(n, -1, dtype=np.int64)
        queue = deque(sorted(seeds))
        for i in seeds: depth[i] = 0
        while queue:
            i = queue.popleft()
            for j in neighbors[i]:
                if depth[j] < 0:
                    depth[j] = depth[i] + 1
                    queue.append(j)
        anchored = tumor & (depth >= 0)
        measured = anchored & np.asarray(present, bool)
        relative = np.zeros(n)
        dmax = int(depth[anchored].max()) if anchored.any() else 0
        if dmax > 0: relative[anchored] = depth[anchored] / dmax
        operator = None
        if seeds and np.any((depth == 0) & measured) and np.any((depth > 0) & measured):
            centered = relative[measured] - relative[measured].mean()
            ss = float(centered @ centered)
            if ss > 0:
                operator = np.zeros(n)
                operator[measured] = centered / ss
        ophash = None if operator is None else hashlib.sha256(operator.astype("<f8").tobytes()).hexdigest()
        if ophash != entry["operator_sha256"]:
            raise DataContractError("frozen full-support operator identity")
        image = MappingProxyType({"patient": patient, "native_ids": ids, "embeddings": _ro(x.astype(float)),
                                  "he_metadata": _ro(np.column_stack((relative, anchored, tumor, stroma))),
                                  "grid_coordinates": _ro(grid.astype(float))})
        self._images[patient], self._geometry[patient] = image, g
        self._reports[patient] = None if operator is None else _ro(operator)
        self._inc("image_patients_loaded")
        self._inc("image_native_rows", n)
        self._event(kind="native_order", patient=patient, native_ids_sha256=canonical_sha(list(ids)), rows=n)
        return image

    def _truth(self, patient, purpose, F_fit=()):
        image = self.image(patient)
        self._inc("truth_requests")
        self._event(kind="truth_access", purpose=purpose, patient=patient, F_fit=list(F_fit),
                    source_sha256=self._contract["inputs"][patient]["rna"]["sha256"])
        if patient in self._truth_cache:
            self._inc("truth_cache_hits")
            return self._truth_cache[patient]
        entry = self._contract["inputs"][patient]
        b = self._bytes(entry["rna"], "RNA_" + purpose)
        try:
            decoded = gzip.decompress(b) if entry["rna"]["path"].endswith(".gz") else b
            self._inc("csv_decoded_bytes", len(decoded))
            rows = csv.reader(StringIO(decoded.decode("utf-8-sig")), delimiter="\t", strict=True)
            header = next(rows)
            genes = header[1:]
            if (len(genes) != entry["catalog_size"] or len(set(genes)) != len(genes)
                    or any(not g for g in genes) or not all(g in genes for g in ("CD3D", "TRAC"))):
                raise DataContractError("entire published feature catalog/marker headers")
            self._inc("csv_header_columns", len(genes))
            marker_cols = [genes.index(g) for g in ("CD3D", "TRAC")]
            ids = image["native_ids"]
            index = {s: i for i, s in enumerate(ids)}
            marker = np.full((len(ids), 2), np.nan)
            total = np.full(len(ids), np.nan)
            present = np.zeros(len(ids), bool)
            source_ids = []
            for row in rows:
                self._inc("csv_rows")
                self._inc("csv_cells_parsed", len(row) - 1)
                if len(row) != len(header) or row[0] not in index or present[index[row[0]]]:
                    raise DataContractError("count row width/ID/duplicate identity")
                values = np.asarray(row[1:], dtype=float)
                if np.any(np.isfinite(values) & ((values < 0) | (values != np.rint(values)))):
                    raise DataContractError("published counts require nonnegative integers")
                i = index[row[0]]
                total[i] = values.sum()  # Entire source-order catalog BEFORE marker extraction.
                self._inc("csv_denominator_cells_summed", len(values))
                marker[i] = values[marker_cols]
                present[i] = True
                source_ids.append(row[0])
            if not np.array_equal(present, self._geometry[patient]["count_row_present"]):
                raise DataContractError("fixed count-ID metadata changed")
            valid = np.isfinite(marker).all(axis=1) & np.isfinite(total) & (total > 1)
            pair = marker.sum(axis=1)
            if np.any(valid & ((pair < 0) | (pair > total))):
                raise DataContractError("marker count exceeds whole catalog total")
            reportunits = np.full(len(ids), np.nan)
            reportunits[valid] = 5000. * pair[valid] / total[valid]
            y = reportunits / 5000.  # Keep frozen two-stage floating arithmetic.
            variance = np.full(len(ids), np.nan)
            variance[valid] = 5000.**2 * pair[valid] * (total[valid] - pair[valid]) / (
                total[valid]**2 * (total[valid] - 1))
            self._validate_measured_target(patient, reportunits, variance)
            truth = MappingProxyType({"patient": patient, "native_ids": ids, "y_fraction": _ro(y), "valid": _ro(valid)})
            self._truth_cache[patient] = truth
            self._inc("truth_patients_decoded")
            self._inc("truth_native_rows", len(ids))
            self._event(kind="truth_decode", patient=patient, purpose=purpose, rows=len(ids),
                        catalog_columns=len(genes), source_count_order_sha256=canonical_sha(source_ids),
                        native_order_sha256=canonical_sha(list(ids)), valid_rows=int(valid.sum()))
            return truth
        except Exception:
            self._failed.add(entry["rna"]["path"])
            raise

    def fit_truth(self, F_fit):
        if isinstance(F_fit, (str, bytes)):
            raise DataContractError("exact F_fit sequence required")
        F = tuple(F_fit)
        allowed = {tuple(r[k]) for r in roles() for k in ("inner", "outer")}
        if F not in allowed:
            raise DataContractError("fitting truth access outside exact innerF6/outerF7")
        return {p: self._truth(p, "F_fit", F) for p in F}

    def tuner_truth(self, held):
        if held not in SECTIONS: raise DataContractError("undeclared held role")
        role = roles()[SECTIONS.index(held)]
        return self._truth(role["tuner"], "tuner", tuple(role["inner"]))

    def evaluation_truth(self, held):
        if held not in SECTIONS: raise DataContractError("undeclared evaluation role")
        return self._truth(held, "outer_evaluation", tuple(roles()[SECTIONS.index(held)]["outer"]))

    def report(self, patient):
        self.image(patient)
        if self._measurement is None:
            self._measurement = self._json(self._contract["measurement"], "saved_measurement_metadata")
        obs = self._measurement[patient]
        expected = self._contract["inputs"][patient]["observation"]
        for key in ("count_source_sha256", "published_feature_catalog_size", "operator_sha256", "available", "reason"):
            if obs.get(key) != expected.get(key):
                raise DataContractError("exact frozen measurement source/availability join")
        return MappingProxyType({"patient": patient, "operator": self._reports[patient],
                                 "available": obs["available"], "observation": deepcopy(obs)})

    def _validate_measured_target(self, patient, reportunits, variance):
        """Evaluator-only source arithmetic; never put z/v/operator in truth."""
        r = self.report(patient)
        a, obs = r["operator"], r["observation"]
        if a is None:
            if obs["available"] or obs.get("reason") != "no_tumor_connective_anchor":
                raise DataContractError("frozen absent image operator/measurement availability")
            self._event(kind="measured_target_join", patient=patient, available=False, reason=obs.get("reason"))
            return
        need = a != 0
        available = bool(np.isfinite(reportunits[need]).all() and np.isfinite(variance[need]).all())
        if available != obs["available"]:
            raise DataContractError("fixed required-support measured availability changed")
        if available:
            beta = float(a[need] @ reportunits[need])
            var = float((a[need]**2) @ variance[need])
            if beta != obs["relative_depth_gradient"] or var != obs["conditional_independent_sampling_variance_estimate"]:
                raise DataContractError("original arithmetic frozen measured target/variance changed")
            self._event(kind="measured_target_join", patient=patient, available=True,
                        beta=beta, variance=var, arithmetic="a[need]@reportunits[need]; original source order")
        elif obs.get("reason") != "invalid_required_marker_or_library":
            raise DataContractError("fixed required-support unavailability reason changed")

    def row_field(self, held):
        image = self.image(held)
        if held in self._row_cache:
            self._inc("row_cache_hits")
            return self._row_cache[held]
        entry = self._contract["row"][held]
        meta = self._json(entry["json"], "audited_ROW_outer_metadata")
        if meta.get("diagnostics", {}).get("status") != "CONVERGED":
            raise DataContractError("audited ROW packet not converged")
        field = self._npz(entry["npz"], ("field",))["field"]
        if (field.dtype != np.dtype("float64") or field.shape != (len(image["native_ids"]),)
                or not np.isfinite(field).all() or np.any(field < 0) or np.any(field > 1)):
            raise DataContractError("audited ROW complete clipped native field")
        self._row_cache[held] = _ro(field)
        self._inc("row_outer_fields_loaded")
        self._event(kind="ROW_reuse", held=held, F_fit=entry["fitting"], target=self._contract["target"],
                    source_config_key=ROW_CONFIG, native_order_sha256=canonical_sha(list(image["native_ids"])),
                    order_coverage="FROZEN_SOURCE_LINEAGE; packet does not independently save IDs")
        return self._row_cache[held]

    def stats(self):
        return deepcopy({**self.ledger, "contract_sha256": self.contract_sha256,
                         "failed_sources": sorted(self._failed), "scientific_fits": 0,
                         "numerical_real_payload_availability": "UNKNOWN_UNTIL_NEW_RELEASE_AND_READ"})
