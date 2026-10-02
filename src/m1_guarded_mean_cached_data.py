"""Source-locked lazy saved-statistic reader for the new guarded-mean run.

This module never fits preprocessing, creates a baseline, or reads molecular
truth. Real payload loading belongs to a separately frozen prospective runner.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from io import BytesIO
from pathlib import Path
from types import MappingProxyType
import hashlib
import json
import math
import re

import numpy as np

from src.m1_relative_risk_learner_v2 import FeatureMap, FittingPreparation
from src.m1_soft_reference_learner import ImagePatient

SECTIONS = ("A1", "B1", "C1", "D1", "E1", "F1", "G2", "H1")
VALID_REPORTS = ("A1", "B1", "D1", "E1", "F1", "G2")
RUN = "experiments/M1_RELATIVE_RISK_CORRECTION_REAL_V2/run01/"
REPORT_DIR = "workstreams/method_innovation/post_relative_risk_20261002/"
HISTORICAL_CARD = "experiments/M1_RELATIVE_RISK_CORRECTION_REAL_V2/card_v001.json"
STATUS = "CONDITIONAL_CACHE_CONTRACT_ACCEPTED_NEW_ADAPTER_ONLY_NO_REAL_NUMERIC_RELEASE"
POLICY = {"arm": "ROW_RESIDUAL", "tau": .5, "ridge": .01}
BASELINE_SOURCES = ("src/m1_relative_risk_data.py",
                    "src/m1_soft_reference_data.py",
                    "src/m1_soft_reference_learner.py")


class CacheContractError(ValueError):
    """The declared saved identity, schema, or role did not match."""


class CacheNotLoaded(RuntimeError):
    """An explicit load() is required before numeric cache consumption."""


def _digest(value):
    return hashlib.sha256(value).hexdigest()


def _compact(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _roles():
    return [{"held": p, "tuner": "B1" if p == "A1" else "A1",
             "inner": [x for x in SECTIONS if x not in (p, "B1" if p == "A1" else "A1")],
             "outer": [x for x in SECTIONS if x != p]} for p in SECTIONS]


def _F(value):
    if isinstance(value, (str, bytes)):
        raise CacheContractError("F must be an exact sorted patient sequence")
    key = tuple(value)
    if (not key or any(not isinstance(p, str) for p in key)
            or key != tuple(sorted(set(key))) or not set(key).issubset(SECTIONS)):
        raise CacheContractError("noncanonical or substituted F")
    return key


def _readonly(value):
    result = np.array(value, copy=True)
    result.setflags(write=False)
    return result


def _bounded_field(value, n):
    if (value.dtype != np.dtype("float64") or value.shape != (n,)
            or not np.isfinite(value).all() or np.any(value < 0) or np.any(value > 1)):
        raise CacheContractError("baseline must be complete float64 clipped native[N]")
    return _readonly(value)


def _geometry_image_only(g, n):
    """The saved auditor's BFS/reduction order, with schema guards."""
    if (len(g["compartments"]) != n or len(g["count_row_present"]) != n
            or any(type(x) is not bool for x in g["count_row_present"])
            or any(not isinstance(x, str) for x in g["compartments"])):
        raise CacheContractError("geometry compartments/count-ID schema")
    labels = np.asarray(g["compartments"])
    tumor = labels == "invasive cancer"
    stroma = labels == "connective tissue"
    present = np.asarray(g["count_row_present"], bool)
    neighbors = [[] for _ in range(n)]
    seeds = set()
    seen = set()
    for edge in g["cardinal_edges"]:
        if (not isinstance(edge, list) or len(edge) != 2
                or any(type(x) is not int or x < 0 or x >= n for x in edge)
                or edge[0] == edge[1] or tuple(sorted(edge)) in seen):
            raise CacheContractError("native cardinal edge identity")
        i, j = edge
        seen.add(tuple(sorted(edge)))
        if tumor[i] and tumor[j]:
            neighbors[i].append(j)
            neighbors[j].append(i)
        if tumor[i] and stroma[j]:
            seeds.add(i)
        if tumor[j] and stroma[i]:
            seeds.add(j)
    depth = np.full(n, -1, dtype=np.int64)
    q = deque(sorted(seeds))
    for i in seeds:
        depth[i] = 0
    while q:
        i = q.popleft()
        for j in neighbors[i]:
            if depth[j] < 0:
                depth[j] = depth[i] + 1
                q.append(j)
    anchored = tumor & (depth >= 0)
    measured = anchored & present
    dmax = int(depth[anchored].max()) if np.any(anchored) else 0
    relative = np.full(n, np.nan)
    if dmax > 0:
        relative[anchored] = depth[anchored] / dmax
    elif np.any(anchored):
        relative[anchored] = 0.
    operator = None
    if seeds and np.any((depth == 0) & measured) and np.any((depth > 0) & measured):
        centered = relative[measured] - relative[measured].mean()
        ss = float(centered @ centered)
        if ss > 0:
            operator = np.zeros(n)
            operator[measured] = centered / ss
    return relative, anchored, tumor, stroma, present, operator


class CachedProvider:
    """Metadata initialization; explicit image load; lazy exact-F numeric reads.

    A caller must separately freeze the contract bytes and this source in its
    NEW card. Passing a Mapping records its canonical hash; passing a path also
    records its exact raw-byte hash. Neither is permission to invoke a run.
    """
    def __init__(self, root, contract):
        self.root = Path(root).resolve()
        self._counters = {k: 0 for k in (
            "byte_read_attempts", "byte_read_successes", "bytes_read",
            "JSON_read_attempts", "JSON_read_successes", "geometry_JSON_reads",
            "NPZ_open_attempts", "NPZ_open_successes", "array_key_read_attempts",
            "array_key_read_successes", "image_attempts", "images_loaded",
            "prepare_attempts", "preparations_loaded", "preparation_decomposition_attempts",
            "preparation_decomposition_successes", "baseline_attempts", "baselines_loaded",
            "load_calls", "cache_hits")}
        self.byte_journal, self.JSON_journal, self.NPZ_journal = [], [], []
        self.image_journal, self.preparation_journal, self.baseline_journal = [], [], []
        self._loaded = False
        self._load_failed = False
        self._images, self._preparations, self._baselines = {}, {}, {}
        self._failed_preparations, self._failed_baselines = set(), set()
        self._measurement = None
        self._joins = {}
        if isinstance(contract, Mapping):
            content = _compact(dict(contract)).encode()
            raw_hash = None
        else:
            path = self._contained(contract)
            content = path.read_bytes()  # contract metadata only
            raw_hash = _digest(content)
        self._contract = json.loads(content)
        self.contract_sha256 = raw_hash
        self.contract_canonical_sha256 = _digest(_compact(self._contract).encode())
        self._validate_catalog()
        report_rel = REPORT_DIR + "CACHE_REUSE_FEASIBILITY_v001.json"
        report = self._json(report_rel, self._contract["report_pins"]["CACHE_REUSE_FEASIBILITY_v001.json"])
        card_pin = report["JSON_exposure_pins"][HISTORICAL_CARD]
        historic = self._json(HISTORICAL_CARD, card_pin)
        self._operator_hashes = dict(historic["operator_sha256"])
        if set(self._operator_hashes) != set(SECTIONS) or self._operator_hashes["H1"] is not None:
            raise CacheContractError("historical fixed operator metadata")
        sources = {}
        for rel in BASELINE_SOURCES + ("src/m1_relative_risk_learner_v2.py",):
            pin = report["source_exposure_pins"][rel]
            self._bytes(rel, pin)
            if historic["source_locks"].get(rel) != pin["sha256"]:
                raise CacheContractError("historic nuisance/class source changed")
            sources[rel] = pin["sha256"]
        # Imported classes must be the same immutable implementation as the
        # frozen source; a same-name module from another checkout is rejected.
        import src.m1_relative_risk_learner_v2 as relative_module
        import src.m1_soft_reference_learner as soft_module
        for module, rel in ((relative_module, "src/m1_relative_risk_learner_v2.py"),
                            (soft_module, "src/m1_soft_reference_learner.py")):
            if _digest(Path(module.__file__).read_bytes()) != sources[rel]:
                raise CacheContractError("imported class source identity")
        key = _digest(_compact({"policy": ["ROW_RESIDUAL", .5, .01],
                               "sources": {Path(k).name: sources[k] for k in BASELINE_SOURCES}}).encode())
        if key != self._contract["baseline_source_config"]["key"]:
            raise CacheContractError("baseline source/config key")
        self._source_config_key = key
        for p, row in self._image_catalog.items():
            if historic["embedding_sha256"].get(p) != row["encoder"]["sha256"]:
                raise CacheContractError("historic encoder identity")
        self._check_nuisance_journal(self._json(RUN + "baseline_journal.json"))
        self._observations = MappingProxyType(dict(self._contract["observations"]))
        self._joins.update(source_config_key=key, sources=sources,
                           historical_card_sha256=card_pin["sha256"],
                           report_sha256=self._contract["report_pins"]["CACHE_REUSE_FEASIBILITY_v001.json"]["sha256"])

    def _contained(self, value):
        path = Path(value)
        path = (self.root / path).resolve() if not path.is_absolute() else path.resolve()
        if not path.is_relative_to(self.root):
            raise CacheContractError("path outside sole root")
        return path

    def _pin(self, value):
        if (not isinstance(value, Mapping) or type(value.get("bytes")) is not int
                or value["bytes"] < 0 or not isinstance(value.get("sha256"), str)
                or re.fullmatch("[0-9a-f]{64}", value["sha256"]) is None):
            raise CacheContractError("malformed byte lock")
        return value

    def _validate_catalog(self):
        c = self._contract
        if c.get("schema") != 1 or c.get("status") != STATUS or c.get("roles") != _roles():
            raise CacheContractError("accepted contract/fixed roles required")
        if c.get("prospective_numeric_opens") != {
                "statistics_NPZ": 15, "baseline_NPZ": 16, "encoder_NPZ": 8,
                "unique_total_NPZ": 39, "geometry_JSON": 8}:
            raise CacheContractError("39-input finite cache identity")
        if c.get("baseline_source_config", {}).get("policy") != POLICY or c.get("target_contract", {}).get("scale") != 5000:
            raise CacheContractError("baseline policy/report scale")
        if (set(c.get("native_N", {})) != set(SECTIONS)
                or any(type(n) is not int or n < 1 for n in c["native_N"].values())
                or set(c.get("observations", {})) != set(SECTIONS)):
            raise CacheContractError("patient/N/observation identity")
        for p, value in c["observations"].items():
            if p in VALID_REPORTS:
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise CacheContractError("exact finite scored beta required")
            elif value is not None:
                raise CacheContractError("C/H must remain unavailable")
        self._locks = {}
        for rel, pin in c["input_locks"].items():
            normalized = self._contained(rel).relative_to(self.root).as_posix()
            if normalized != rel or normalized in self._locks:
                raise CacheContractError("noncanonical/duplicate input lock")
            self._locks[rel] = dict(self._pin(pin))
        expected_stats = {_F(row[k]) for row in _roles() for k in ("inner", "outer")}
        self._stat_catalog = {}
        for row in c["statistics_catalog"]:
            key = _F(row["fitting"])
            stem = RUN + "statistics_" + _digest("|".join(key).encode())[:16]
            if key in self._stat_catalog or row["json"] != stem + ".json" or row["npz"] != stem + ".npz":
                raise CacheContractError("statistic full-F/filename identity")
            if row["report_patients"] != [p for p in key if p in VALID_REPORTS]:
                raise CacheContractError("report row order/availability")
            self._stat_catalog[key] = row
        if set(self._stat_catalog) != expected_stats or len(self._stat_catalog) != 15:
            raise CacheContractError("complete15 statistic roles")
        expected_pairs = {(_F(row[k]), row["tuner"] if k == "inner" else row["held"])
                          for row in _roles() for k in ("inner", "outer")}
        self._baseline_catalog = {}
        for row in c["required_baseline_catalog"]:
            key = (_F(row["fitting"]), row["recipient"])
            stem = RUN + "baseline_prediction_" + _digest(repr(key).encode())[:20]
            if (key in self._baseline_catalog or key[1] in key[0]
                    or row["json"] != stem + ".json" or row["npz"] != stem + ".npz"):
                raise CacheContractError("baseline full-F/recipient identity")
            self._baseline_catalog[key] = row
        if set(self._baseline_catalog) != expected_pairs or len(expected_pairs) != 16:
            raise CacheContractError("complete16 deployment baseline pairs")
        self._image_catalog = {}
        for row in c["image_only_sources"]:
            p = row["patient"]
            if p in self._image_catalog or p not in SECTIONS or row["complete_native_N"] != c["native_N"][p]:
                raise CacheContractError("eight complete native image roles")
            for entry in (row["encoder"], row["geometry_ID_JSON"]):
                rel = self._contained(entry["path"]).relative_to(self.root).as_posix()
                if rel not in self._locks or self._locks[rel]["sha256"] != entry["sha256"]:
                    raise CacheContractError("image source lock")
            self._image_catalog[p] = row
        if set(self._image_catalog) != set(SECTIONS):
            raise CacheContractError("missing/extra native image")
        needed = [row[k] for row in self._stat_catalog.values() for k in ("json", "npz")]
        needed += [row[k] for row in self._baseline_catalog.values() for k in ("json", "npz")]
        needed += [self._contained(row[k]["path"]).relative_to(self.root).as_posix()
                   for row in self._image_catalog.values() for k in ("encoder", "geometry_ID_JSON")]
        needed += [RUN + "baseline_journal.json", RUN + "measurement.json"]
        if any(rel not in self._locks for rel in needed) or len(set(needed)) != len(needed):
            raise CacheContractError("missing/colliding role locks")

    def _bytes(self, value, pin=None):
        path = self._contained(value)
        rel = path.relative_to(self.root).as_posix()
        expected = self._pin(self._locks[rel] if pin is None else pin)
        row = {"path": rel, "status": "STARTED", "expected": dict(expected)}
        self.byte_journal.append(row)
        self._counters["byte_read_attempts"] += 1
        try:
            content = path.read_bytes()
            self._counters["bytes_read"] += len(content)
            actual = {"bytes": len(content), "sha256": _digest(content)}
            row["actual"] = actual
            if actual != dict(expected):
                raise CacheContractError("saved byte identity:" + rel)
            self._counters["byte_read_successes"] += 1
            row["status"] = "ACCEPTED"
            return content
        except Exception as exc:
            row.update(status="FAILED", error=repr(exc))
            raise

    def _json(self, value, pin=None, geometry=False):
        row = {"path": str(value), "status": "STARTED", "geometry": geometry}
        self.JSON_journal.append(row)
        self._counters["JSON_read_attempts"] += 1
        if geometry:
            self._counters["geometry_JSON_reads"] += 1
        try:
            payload = json.loads(self._bytes(value, pin))
            if not isinstance(payload, dict):
                raise CacheContractError("JSON object required")
            self._counters["JSON_read_successes"] += 1
            row["status"] = "ACCEPTED"
            return payload
        except Exception as exc:
            row.update(status="FAILED", error=repr(exc))
            raise

    def _npz(self, value, keys):
        # Parser sees these exact verified bytes, avoiding hash/open path races.
        content = self._bytes(value)
        row = {"path": str(value), "status": "STARTED", "keys": []}
        self.NPZ_journal.append(row)
        self._counters["NPZ_open_attempts"] += 1
        try:
            with np.load(BytesIO(content), allow_pickle=False) as source:
                if any(k not in source.files for k in keys):
                    raise CacheContractError("required NPZ keys missing")
                values = {}
                for k in keys:
                    self._counters["array_key_read_attempts"] += 1
                    row["keys"].append({"key": k, "status": "STARTED"})
                    values[k] = source[k]
                    if values[k].dtype.hasobject:
                        raise CacheContractError("object arrays forbidden")
                    self._counters["array_key_read_successes"] += 1
                    row["keys"][-1]["status"] = "ACCEPTED"
                self._counters["NPZ_open_successes"] += 1
                row["status"] = "ACCEPTED"
                return values
        except Exception as exc:
            row.update(status="FAILED", error=repr(exc))
            raise

    def _check_nuisance_journal(self, journal):
        fitting = set(self._stat_catalog)
        fitting |= {tuple(x for x in F if x != p) for F in self._stat_catalog for p in F}
        strict = {(tuple(x for x in F if x != p), p) for F in self._stat_catalog for p in F}
        held = {(_F(row["outer"]), row["held"]) for row in _roles()}
        for kind, expected, accepted in (("preparations", fitting, "RETURNED"),
                                        ("fits", fitting, "ACCEPTED"),
                                        ("predictions", strict | held, "ACCEPTED")):
            rows = journal[kind]
            actual = set()
            hits = 0
            receipts = []
            self._joins.setdefault("strict_nuisance_requests", {})[kind] = receipts
            for index, row in enumerate(rows):
                receipt = {name: row.get(name) for name in (
                    "operation", "fitting", "recipient", "fitting_sha256",
                    "source_config_key", "policy", "status", "called", "prediction_status")}
                receipt.update(index=index, validation="STARTED")
                receipts.append(receipt)
                F = _F(row["fitting"])
                key = (F, row["recipient"]) if kind == "predictions" else F
                if (key not in expected or row["source_config_key"] != self._source_config_key
                        or row["policy"] != POLICY
                        or row["fitting_sha256"] != _digest(_compact(list(F)).encode())):
                    raise CacheContractError("strict nuisance/source/role journal")
                if kind == "predictions" and row["status"] == "CACHE_HIT":
                    if key not in actual or row.get("called") is not False:
                        raise CacheContractError("unknown, premature, or called cache hit")
                    hits += 1
                    receipt["validation"] = "ACCEPTED_CACHE_HIT_AFTER_PRIOR_PACKET"
                    continue
                if key in actual or row["status"] != accepted or row.get("called") is not True:
                    raise CacheContractError("duplicate, failed, or uncalled nuisance request")
                if kind == "fits" and row.get("model_status") != "CONVERGED":
                    raise CacheContractError("baseline fit not converged")
                if kind == "predictions" and row.get("prediction_status") != "CONVERGED":
                    raise CacheContractError("baseline prediction not converged")
                actual.add(key)
                receipt["validation"] = "ACCEPTED_UNIQUE"
            required_requests = 114 if kind == "predictions" else 57
            if (actual != expected or len(rows) != required_requests
                    or hits != (8 if kind == "predictions" else 0)):
                raise CacheContractError("incomplete strict nuisance journal")
        self._joins["strict_nuisance_counts"] = {"fitting": len(fitting), "crossfit_pairs": len(strict),
                                                "all_prediction_pairs": len(strict | held),
                                                "preparation_requests": 57, "fit_requests": 57,
                                                "prediction_requests": 114,
                                                "prediction_cache_hits": 8}

    @property
    def observations(self):
        return self._observations

    @property
    def images(self):
        self._require_loaded()
        return MappingProxyType(self._images)

    @property
    def preparations(self):
        return MappingProxyType(self._preparations)

    @property
    def baselines(self):
        return MappingProxyType(self._baselines)

    def _require_loaded(self):
        if not self._loaded or self._load_failed:
            raise CacheNotLoaded("explicit successful load() required")

    def load(self):
        self._counters["load_calls"] += 1
        if self._load_failed:
            raise CacheContractError("failed image load is preserved; no automatic retry")
        if self._loaded:
            self._counters["cache_hits"] += 1
            return self
        try:
            for p in SECTIONS:
                self._images[p] = self._image(p)
            self._loaded = True
            return self
        except Exception:
            self._load_failed = True
            raise

    def _image(self, p):
        row = {"patient": p, "status": "STARTED"}
        self.image_journal.append(row)
        self._counters["image_attempts"] += 1
        try:
            entry = self._image_catalog[p]
            n = self._contract["native_N"][p]
            arrays = self._npz(entry["encoder"]["path"],
                               ("embeddings", "spot_ids", "grid_xy", "pixel_xy"))
            g = self._json(entry["geometry_ID_JSON"]["path"], geometry=True)
            ids, grid, pixel = arrays["spot_ids"], arrays["grid_xy"], arrays["pixel_xy"]
            if (g["section"] != p or ids.shape != (n,) or ids.dtype.kind not in "US"
                    or len(set(ids.tolist())) != n or list(ids) != g["spot_ids"]
                    or grid.shape != (n, 2) or pixel.shape != (n, 2)
                    or not np.isfinite(grid).all() or not np.isfinite(pixel).all()
                    or not np.array_equal(grid, g["grid_xy"])
                    or not np.allclose(pixel, g["pixel_xy"], rtol=0, atol=1e-12)
                    or arrays["embeddings"].shape != (n, 768)
                    or arrays["embeddings"].dtype.kind != "f"
                    or not np.isfinite(arrays["embeddings"]).all()):
                raise CacheContractError("complete native image ID/order/coordinate/embedding schema")
            relative, anchored, tumor, stroma, present, a = _geometry_image_only(g, n)
            ophash = None if a is None else _digest(a.astype("<f8").tobytes())
            if ophash != self._operator_hashes[p]:
                raise CacheContractError("fixed full-support report operator changed")
            image = ImagePatient(p, arrays["embeddings"].astype(float), relative,
                                 anchored, tumor, stroma, present, a)
            row.update(status="ACCEPTED", rows=n, operator_sha256=ophash,
                       ordered_ID_sha256=_digest(_compact(ids.tolist()).encode()))
            self._counters["images_loaded"] += 1
            return image
        except Exception as exc:
            row.update(status="FAILED", error=repr(exc))
            raise

    def prepare(self, fitting):
        row = {"fitting": list(fitting) if not isinstance(fitting, str) else fitting, "status": "STARTED"}
        self.preparation_journal.append(row)
        self._counters["prepare_attempts"] += 1
        key = None
        try:
            self._require_loaded()
            key = _F(fitting)
            if key not in self._stat_catalog:
                raise CacheContractError("undeclared correction F")
            if key in self._failed_preparations:
                raise CacheContractError("failed preparation preserved; no retry")
            if key in self._preparations:
                self._counters["cache_hits"] += 1
                row["status"] = "CACHE_HIT"
                return self._preparations[key]
            entry = self._stat_catalog[key]
            metadata = self._json(entry["json"])
            expected = {k: entry[k] for k in ("report_patients", "native_counts", "sigma", "c_F", "N0")}
            expected["patients"] = list(key)
            if metadata != expected or any(v > self._contract["native_N"][p]
                                            for p, v in zip(key, metadata["native_counts"])):
                raise CacheContractError("frozen F/scales/report order/native row metadata")
            arrays = self._npz(entry["npz"], ("H", "h", "T", "r", "feature_mean", "feature_sd"))
            m = len(entry["report_patients"])
            shapes = {"H": (773, 773), "h": (773,), "T": (m, 773), "r": (m,),
                      "feature_mean": (773,), "feature_sd": (773,)}
            if any(arrays[k].dtype != np.dtype("float64") or arrays[k].shape != shape
                   or not np.isfinite(arrays[k]).all() for k, shape in shapes.items()):
                raise CacheContractError("frozen float64 full773 statistic schema")
            fmap = FeatureMap(key, arrays["feature_mean"], arrays["feature_sd"])
            self._counters["preparation_decomposition_attempts"] += 1
            prep = FittingPreparation(fmap, metadata["sigma"], metadata["c_F"],
                                     arrays["H"], arrays["h"], metadata["N0"],
                                     arrays["T"], arrays["r"], key,
                                     tuple(metadata["report_patients"]), tuple(metadata["native_counts"]))
            self._counters["preparation_decomposition_successes"] += 1
            self._preparations[key] = prep
            self._counters["preparations_loaded"] += 1
            row["status"] = "ACCEPTED"
            return prep
        except Exception as exc:
            if key in self._stat_catalog and key not in self._preparations:
                self._failed_preparations.add(key)
            row.update(status="FAILED", error=repr(exc))
            raise

    def baseline(self, fitting, recipient):
        row = {"fitting": list(fitting) if not isinstance(fitting, str) else fitting,
               "recipient": recipient, "status": "STARTED"}
        self.baseline_journal.append(row)
        self._counters["baseline_attempts"] += 1
        key = None
        try:
            self._require_loaded()
            F = _F(fitting)
            key = (F, recipient)
            if recipient in F or key not in self._baseline_catalog:
                raise CacheContractError("recipient inF or undeclared deployment pair")
            if key in self._failed_baselines:
                raise CacheContractError("failed baseline preserved; no retry")
            if key in self._baselines:
                self._counters["cache_hits"] += 1
                row["status"] = "CACHE_HIT"
                return self._baselines[key]
            entry = self._baseline_catalog[key]
            metadata = self._json(entry["json"])
            if metadata.get("diagnostics", {}).get("status") != "CONVERGED":
                raise CacheContractError("complete baseline source packet not converged")
            array = self._npz(entry["npz"], ("field",))["field"]
            result = _bounded_field(array, self._contract["native_N"][recipient])
            self._baselines[key] = result
            self._counters["baselines_loaded"] += 1
            row["status"] = "ACCEPTED"
            return result
        except Exception as exc:
            if key in self._baseline_catalog and key not in self._baselines:
                self._failed_baselines.add(key)
            row.update(status="FAILED", error=repr(exc))
            raise

    @property
    def measurement_metadata(self):
        self._require_loaded()
        if self._measurement is None:
            self._measurement = self._json(RUN + "measurement.json")
        # Return a detached scalar/diagnostic metadata copy, never a FitTruth.
        return json.loads(_compact(self._measurement))

    def stats(self):
        return dict(self._counters, loaded=self._loaded, load_failed=self._load_failed,
                    unique_preparations=len(self._preparations),
                    unique_baselines=len(self._baselines), supervised_fits=0,
                    baseline_refits=0, PCA_fits=0, feature_map_fits=0,
                    RNA_reads=0, fit_callbacks=0,
                    historical_prediction_requests=self._joins.get("strict_nuisance_counts", {}).get("prediction_requests", 0),
                    historical_prediction_cache_hits=self._joins.get("strict_nuisance_counts", {}).get("prediction_cache_hits", 0))

    def snapshot(self):
        return {"contract_sha256": self.contract_sha256,
                "contract_canonical_sha256": self.contract_canonical_sha256,
                "source_joins": json.loads(_compact(self._joins)),
                "statistics_roles": [list(F) for F in sorted(self._stat_catalog)],
                "baseline_roles": [{"fitting": list(F), "recipient": p} for F, p in sorted(self._baseline_catalog)],
                "observations": dict(self.observations), "native_N": dict(self._contract["native_N"]),
                "stats": self.stats(), "journals": {
                    "bytes": list(self.byte_journal), "JSON": list(self.JSON_journal),
                    "NPZ": list(self.NPZ_journal), "images": list(self.image_journal),
                    "preparations": list(self.preparation_journal), "baselines": list(self.baseline_journal)}}
