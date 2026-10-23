"""Independent saved-only F4/H4 grouped v004 audit. Preparation is not execution.

Run ONLY after ROOT confirms that this exact actual invocation is terminal.
This program imports the standard library only. It never imports a project,
opens original observations/weights, invokes a model, polls a PID, or writes a
file. JSON on stdout is a new audit receipt, not a replacement for raw errors.
"""
import argparse
from array import array
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import sys


REPO = Path("C:/Users/fsy/Desktop/VirtualST_Methods")
SCHEMA = "virtualst.image_study.local.plan.v001"
CAPS = {"total_seconds": 7200, "max_process_RSS_bytes": 3758096384,
        "max_gpu_allocator_bytes": 4294967296, "max_output_bytes": 8589934592}
PHASES = ["runtime_and_source_admission", "source_authentication_H_geometry",
          "cold_factory_and_shared_prefix", "F_only_assay_authentication_and_panel"] + [
          "grouped_fresh_factory_and_weight_binding"] * 6 + [
          "final_source_verification_and_import_inventory"]
EXECUTION_SCRIPTS = {
    "tools/research_hub_20261016/profile_image_study_local_v003.py": {
        "bytes": 54498, "sha256": "9624d92c110743896eb9f8dc263d6d3154a3753555b93f05d1183d0776c23201"},
    "tools/research_hub_20261016/supervise_image_study_local_v003.py": {
        "bytes": 30983, "sha256": "6c07fd7eea8fd5c16584c45f51a19cccde0d853586676a15aa846c0cbc8de13a"}}
FIT_IDS = ["A1", "B1", "C1", "D1"]
HELD_IDS = ["E1", "F1", "G2", "H1"]
ARMS = {"dynamic": ("dynamic", 4, False), "fixed_smallK": ("fixed", 4, False),
        "fixed_wideK": ("fixed", 7, False), "local_dynamic": ("local", 4, False),
        "flexible_context_direct": ("direct", 4, False),
        "frozen_image_direct": ("direct", 4, True)}
PRIMARY = "frozen_image_direct"
SUPPORTS = {"A1": 348, "B1": 295, "C1": 177, "D1": 309}
MAX_JSON = 16 * 1024**2
PUBLIC_PACKAGES = ("image_context_measure_v002", "native_context_measure_v001",
                   "native_response_optimized_v001", "he_st_tokens_v001")


def truth_axis_mask_contract(assay_support_ids, expected_support_ids, assay_gene_ids,
                             panel_genes, counts, observed):
    """Check requested-order missing-gene columns without original numeric reads."""
    rows, width = len(expected_support_ids), len(panel_genes)
    support_order_exact = list(assay_support_ids) == list(expected_support_ids)
    original_gene_unique = len(assay_gene_ids) == len(set(assay_gene_ids))
    original_genes = set(assay_gene_ids)
    absent = [i for i, gene in enumerate(panel_genes) if gene not in original_genes]
    shape_valid = len(counts) == len(observed) == rows * width
    missing_columns_valid = shape_valid and all(
        math.isnan(counts[row * width + col]) and observed[row * width + col] == False
        for col in absent for row in range(rows))
    return dict(valid=support_order_exact and original_gene_unique and missing_columns_valid,
                support_order_exact=support_order_exact, original_gene_unique=original_gene_unique,
                shape_valid=shape_valid, missing_columns_valid=missing_columns_valid,
                missing_genes=[panel_genes[i] for i in absent],
                missing_zero_based_indices=absent, rows=rows)

def strict_json(raw):
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result:
                raise ValueError("Duplicate JSON key: " + key)
            result[key] = value
        return result
    def reject(value):
        raise ValueError("Nonfinite JSON constant: " + value)
    return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=pairs,
                      parse_constant=reject)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("utf-8")


def plain(path, *, inside=None):
    path = Path(path).absolute()
    for part in (path, *path.parents):
        if part.is_symlink() or (hasattr(part, "is_junction") and part.is_junction()):
            raise ValueError("Link/junction path rejected: " + str(path))
    resolved = path.resolve(strict=True)
    if path != resolved:
        raise ValueError("Noncanonical path rejected: " + str(path))
    if inside is not None and not resolved.is_relative_to(inside):
        raise ValueError("Path escapes audited root")
    return resolved


def sha(path):
    path = plain(path)
    if not path.is_file():
        raise ValueError("Regular file required")
    before = path.stat()
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
            size += len(chunk)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or size != before.st_size:
        raise ValueError("File changed while hashing")
    return {"bytes": size, "sha256": digest.hexdigest()}


def pin_rows(rows):
    if type(rows) is not list or not rows:
        raise ValueError("Nonempty pin array required")
    result = {}
    for row in rows:
        if (type(row) is not dict or set(row) != {"path", "bytes", "sha256"}
                or type(row["path"]) is not str or not row["path"]
                or type(row["bytes"]) is not int or row["bytes"] < 0
                or re.fullmatch("[0-9a-f]{64}", row["sha256"] or "") is None
                or row["path"] in result):
            raise ValueError("Closed unique pin schema required")
        result[row["path"]] = {k: row[k] for k in ("bytes", "sha256")}
    return result


def npy_header(path, cap):
    """Parse only canonical simple numeric NPY1/2 headers, with no AST/eval.

    The saved writers use NumPy's sorted, simple-descriptor header dictionary.
    Structured/object/string/complex/NPY3 and noncanonical headers are rejected.
    """
    path = plain(path)
    size = path.stat().st_size
    if size > cap or size < 10:
        raise ValueError("NPY file byte cap")
    with path.open("rb") as stream:
        if stream.read(6) != b"\x93NUMPY":
            raise ValueError("NPY magic")
        version = tuple(stream.read(2))
        if version == (1, 0):
            length = struct.unpack("<H", stream.read(2))[0]
        elif version == (2, 0):
            length = struct.unpack("<I", stream.read(4))[0]
        else:
            raise ValueError("Only NPY1/2 are supported")
        if not 1 <= length <= 65536:
            raise ValueError("Bounded NPY header required")
        raw = stream.read(length)
        if len(raw) != length or not raw.endswith(b"\n"):
            raise ValueError("Truncated NPY header")
        text = raw.decode("latin1")
        pattern = (r"\{\s*['\"]descr['\"]\s*:\s*['\"]([<>=|][fiub][1248])['\"]\s*,\s*"
                   r"['\"]fortran_order['\"]\s*:\s*(True|False)\s*,\s*"
                   r"['\"]shape['\"]\s*:\s*\(([^()]*)\)\s*,?\s*\}\s*")
        match = re.fullmatch(pattern, text)
        if match is None:
            raise ValueError("Unsupported/noncanonical simple numeric NPY header")
        descr, fortran, dimensions = match.groups()
        if fortran != "False":
            raise ValueError("Fortran array rejected")
        if dimensions.strip():
            if re.fullmatch(r"\s*\d+\s*(?:,\s*\d+\s*)*,?\s*", dimensions) is None:
                raise ValueError("NPY integer shape required")
            shape = [int(x.strip()) for x in dimensions.split(",") if x.strip()]
        else:
            shape = []
        if len(shape) > 8 or any(x < 1 for x in shape):
            raise ValueError("Positive bounded NPY shape required")
        width = int(descr[-1])
        if (descr[1] == "f" and width not in (2, 4, 8)) or (descr[1] == "b" and width != 1):
            raise ValueError("NPY numeric width")
        offset = stream.tell()
        if offset + math.prod(shape) * width != size:
            raise ValueError("NPY payload length/trailing bytes")
    kind = {"f": "float", "i": "int", "u": "uint", "b": "bool"}[descr[1]]
    dtype = "bool" if kind == "bool" else kind + str(width * 8)
    return {"version": list(version), "shape": shape, "descr": descr,
            "dtype": dtype, "fortran_order": False, "header_bytes": offset,
            "payload_bytes": size-offset, "bytes": size}


def payload_hash(path, offset):
    digest = hashlib.sha256()
    with plain(path).open("rb") as stream:
        stream.seek(offset)
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def kaiko_layout():
    d = 768
    shapes = {"cls_token": [1, 1, d], "pos_embed": [1, 197, d],
              "patch_embed.proj.weight": [d, 3, 16, 16],
              "patch_embed.proj.bias": [d], "norm.weight": [d], "norm.bias": [d]}
    one = {"norm1.weight": [d], "norm1.bias": [d], "attn.qkv.weight": [3*d, d],
           "attn.qkv.bias": [3*d], "attn.proj.weight": [d, d], "attn.proj.bias": [d],
           "norm2.weight": [d], "norm2.bias": [d], "mlp.fc1.weight": [4*d, d],
           "mlp.fc1.bias": [4*d], "mlp.fc2.weight": [d, 4*d], "mlp.fc2.bias": [d]}
    for block in range(12):
        shapes.update({"blocks."+str(block)+"."+k: v for k, v in one.items()})
    return {k: {"shape": v, "dtype": "float32"} for k, v in shapes.items()}


def model_layout(programs=4):
    d, w, k, r, g = 1536, 16, programs, 2, 128
    shapes = {"encoder.0.weight": [w, d], "encoder.0.bias": [w],
              "amplitude.weight": [k, 3*w], "amplitude.bias": [k],
              "modulation.weight": [r, 3*w], "modulation.bias": [r],
              "V": [k, g], "S": [k, r], "D": [r, g],
              "direct.0.weight": [w, 3*w], "direct.0.bias": [w],
              "direct.2.weight": [g, w], "direct.2.bias": [g]}
    result = {"core."+name: {"shape": shape, "dtype": "float64"}
              for name, shape in shapes.items()}
    for name, record in kaiko_layout().items():
        if name.startswith("blocks.11."):
            result["tail.block."+name[len("blocks.11."):]] = record
        elif name.startswith("norm."):
            result["tail."+name] = record
    return result


def trainable_flags(mode, programs=4):
    result = {}
    for name in model_layout(programs):
        active = True
        if name.startswith("core."):
            leaf = name[5:]
            if leaf.startswith("direct."):
                active = mode == "direct"
            elif leaf.startswith(("amplitude.", "modulation.")) or leaf in ("V", "S", "D"):
                active = mode != "direct"
                if mode == "fixed" and (leaf.startswith("modulation.") or leaf in ("S", "D")):
                    active = False
        result[name] = active
    return result


def state_hash_files(entries):
    """Independent copy of the documented tensor-byte identity arithmetic."""
    digest = hashlib.sha256()
    for name, entry in sorted(entries.items()):
        path, header = entry
        digest.update(name.encode())
        digest.update(("torch."+header["dtype"]).encode())
        digest.update(str(tuple(header["shape"])).encode())
        with plain(path).open("rb") as stream:
            stream.seek(header["header_bytes"])
            for chunk in iter(lambda: stream.read(1024**2), b""):
                digest.update(chunk)
    return digest.hexdigest()


def read_values(path, *, boolean=False, expected_shape=None):
    header = npy_header(path, 512*1024**2)
    if expected_shape is not None and header["shape"] != expected_shape:
        raise ValueError("Saved panel shape differs from frozen support/gene axes before payload read")
    with plain(path).open("rb") as stream:
        stream.seek(header["header_bytes"])
        payload = stream.read()
    if boolean:
        if header["descr"] != "|b1" or any(value not in (0, 1) for value in payload):
            raise ValueError("Canonical boolean mask bytes 0/1 required")
        values = payload
    else:
        if header["dtype"] != "float64":
            raise ValueError("Saved panel numeric arrays must be float64")
        values = array("d")
        values.frombytes(payload)
        saved_order = "big" if header["descr"][0] == ">" else "little"
        if saved_order != sys.byteorder:
            values.byteswap()
    return header, values


class Audit:
    def __init__(self, args):
        self.args = args
        self.checks = []
        self.evidence = {}
        self.json_cache = {}
        self.complete = False
        self.repo = plain(args.repo)
        if self.repo != REPO.resolve(strict=True):
            raise ValueError("Sole repository mismatch")
        self.output = plain(args.output, inside=self.repo / "work/research_hub_20261016")

    def check(self, name, condition, detail=None, *, absent=False):
        if getattr(self, "current_arm", None):
            name = "arm."+self.current_arm+"."+name
        status = "PASS" if condition else ("INCONCLUSIVE" if absent else "FAIL")
        self.checks.append({"name": name, "status": status, "detail": detail})
        return condition

    def section(self, name, action):
        try:
            self.evidence[name] = action()
        except (Exception, MemoryError) as error:
            self.check(name+".readable", False,
                       {"error_type": type(error).__name__, "message": str(error)},
                       absent=isinstance(error, FileNotFoundError) or
                       (not self.complete and isinstance(error, (json.JSONDecodeError, UnicodeError))))

    def read_json(self, path):
        path = plain(path)
        if path in self.json_cache:
            return self.json_cache[path]
        if not path.is_file() or path.stat().st_size > MAX_JSON:
            raise ValueError("Small regular JSON required")
        value = strict_json(path.read_bytes())
        self.json_cache[path] = value
        return value

    def saved_json(self, relative):
        return self.read_json(plain(self.output/relative, inside=self.output))

    def card(self):
        path = plain(self.args.plan, inside=self.repo)
        self.plan_pin = dict(path=str(path), **sha(path))
        self.check("card.frozen_sha", self.plan_pin["sha256"] == self.args.plan_sha256, self.plan_pin)
        self.plan = self.read_json(path)
        p = self.plan
        expected = {"schema": SCHEMA, "mode": "grouped_effect", "training_steps": 8,
                    "fit_ids": FIT_IDS, "learning_rate": .003, "export_reserve_seconds": 600,
                    "seconds_per_arm": 900,
                    "graph_k": 8, "support_count": 1129, "device": "cuda:0", **CAPS}
        for key, wanted in expected.items():
            self.check("card."+key, p.get(key) == wanted, {"saved": p.get(key), "required": wanted})
        self.check("card.output", self.output == plain(self.repo/p["output_directory"]), str(self.output))
        self.check("card.model_config", p.get("model_config") == {
            "feature_dim": 1536, "programs": 4, "rank": 2, "width": 16, "mode": "dynamic", "seed": 41})
        self.check("card.genes", type(p.get("genes")) is list and len(p["genes"]) == len(set(p["genes"])) == 128)
        self.check("card.monitor", p.get("monitor") == {
            "sample_interval_seconds": .2, "disk_scan_interval_seconds": 5., "progress_interval_seconds": 20.})
        self.check("card.no_retry", p.get("no_retry") is True and p.get("no_cap_extension") is True)
        self.check("card.exact_v003_execution_scripts", pin_rows(p["execution_scripts"]) == EXECUTION_SCRIPTS)
        self.check("card.arms_and_primary", p.get("arms") == list(ARMS) and p.get("mandatory_arm_count") == 6
                   and p.get("primary_reference") == PRIMARY)
        endpoint = p.get("primary_endpoint", {})
        self.check("card.primary_endpoint", endpoint.get("name") == "source_patient_equal_mean_case_relative_raw_MSE_improvement"
                   and endpoint.get("minimum_strictly_greater_than") == .20 and endpoint.get("target_approximately") == .30
                   and endpoint.get("all_strong_controls_reported") is True and endpoint.get("no_strongest_internal_success_gate") is True)
        interface_pin = p["data_interfaces_pin"]
        interface_path = plain(self.repo/interface_pin["path"], inside=self.repo)
        self.check("card.interface_metadata_pin", sha(interface_path) == {k: interface_pin[k] for k in ("bytes", "sha256")})
        interfaces = self.read_json(interface_path)
        self.source_rows = {row["source"]["case_id"]: row["source"] for row in interfaces["cases"]}
        self.check("card.original_data_pin_descriptors", p.get("data_pins", {}).get("case_original_files") ==
                   {cid: self.source_rows[cid]["files"] for cid in FIT_IDS+HELD_IDS})
        split = p.get("split_pin", {})
        self.check("card.split_pin_canonical_record", split.get("encoding") == "sortedcompactJSONutf8"
                   and split.get("sha256") == hashlib.sha256(canonical(split.get("record"))).hexdigest()
                   and split.get("record", {}).get("fit_ids") == FIT_IDS
                   and split.get("record", {}).get("held_ids") == HELD_IDS
                   and split.get("record", {}).get("all8_adaptive") is True)
        self.fit_identity = {row["source"]["case_id"]: {
            "patient_id": row["source"]["patient_id"],
            "support_count": row["converted"]["support_count"]}
            for row in interfaces["cases"] if row["source"]["case_id"] in FIT_IDS}
        self.check("card.interface_F_supports", {key: value["support_count"] for key, value in self.fit_identity.items()} == SUPPORTS)
        metadata_pins = {}
        for key in ("source_intake", "executor_source_intake", "input_manifest", "panel_metadata_pin", "split_pin"):
            pin = p.get(key)
            if type(pin) is dict and {"path", "bytes", "sha256"} <= set(pin):
                member = plain(self.repo/pin["path"], inside=self.repo)
                if member.suffix.lower() != ".json":
                    raise ValueError("Only JSON scientific-input metadata may be authenticated by saved auditor")
                actual = sha(member)
                self.check("card.metadata_pin."+key, actual == {field: pin[field] for field in ("bytes", "sha256")})
                metadata_pins[key] = {"path": pin["path"], **actual}
        self.evidence["authenticated_input_metadata_pins_only"] = metadata_pins
        self.check("card.source_checkpoint", all(isinstance(p.get(k), str) and not p[k].startswith("PENDING")
                                                    for k in ("source_commit", "source_tree")),
                   {k: p.get(k) for k in ("source_commit", "source_tree")})
        return self.plan_pin

    def pinned_sources(self):
        p = self.plan
        groups = {}
        for key, count in (("source_pins", 37), ("execution_scripts", 2),
                           ("external_source_pins", 5), ("runtime_metadata_pins", 347)):
            pins = pin_rows(p[key])
            self.check(key+".count", len(pins) == count, len(pins))
            rows = []
            for name, expected in pins.items():
                path = Path(name) if Path(name).is_absolute() else self.repo/name
                # Card-only metadata/source members; never open a weight or original-data pin.
                actual = sha(path)
                self.check(key+".raw."+name, actual == expected)
                rows.append({"path": name, **actual})
            groups[key] = rows
        self.project_pins = {name: value for key in ("source_pins", "external_source_pins", "execution_scripts")
                             for name, value in pin_rows(p[key]).items() if name.startswith(("src/", "tools/"))}
        self.check("project_and_tool_closure.count", len(self.project_pins) == 42, len(self.project_pins))
        self.check("runtime.dependencies", len(p["runtime"]["dependencies"]) == 29)
        for label in ("before", "after"):
            filename = getattr(self.args, label+"_pins")
            if filename:
                document = self.read_json(filename)
                candidates = []
                def visit(value, location="$"):
                    if type(value) is list:
                        try:
                            pins = pin_rows(value)
                            opposite = "after" if label == "before" else "before"
                            if opposite not in location.casefold() and set(pins) & set(self.project_pins):
                                candidates.append((location, pins))
                        except (ValueError, TypeError):
                            pass
                        for index, child in enumerate(value):
                            visit(child, location+"["+str(index)+"]")
                    elif type(value) is dict:
                        for key, child in value.items():
                            visit(child, location+"."+key)
                visit(document)
                combined, collisions = {}, []
                for location, pins in candidates:
                    for name, pin in pins.items():
                        if name not in self.project_pins:
                            continue
                        if name in combined and combined[name] != pin:
                            collisions.append(name)
                        combined[name] = pin
                self.check("source_snapshot."+label, combined == self.project_pins and not collisions,
                           {"pin_arrays": [x[0] for x in candidates], "combined_project_tool_count": len(combined), "conflicting_pins": collisions})
                groups[label+"_snapshot_file"] = dict(path=str(plain(filename)), **sha(filename))
            else:
                self.check("source_snapshot."+label, False, "No independent ROOT pin snapshot supplied", absent=True)
        return {"groups": groups, "historical_scope": "ROOT before/after pin snapshots and returned admission stages; no continuous filesystem immutability claim"}

    def invocation(self):
        launch = self.saved_json("supervisor_launch.json")
        terminal = self.saved_json(self.args.terminal_name)
        self.launch, self.terminal = launch, terminal
        self.complete = terminal.get("complete") is True
        self.check("invocation.launch_id", launch.get("launch_id") == terminal.get("launch_id") == self.args.launch_id)
        self.check("invocation.schemas", launch.get("schema") == SCHEMA+".launch" and terminal.get("schema") == SCHEMA+".supervisor_terminal")
        self.check("invocation.card", launch.get("plan") == self.plan_pin)
        self.check("invocation.output", launch.get("output") == str(self.output))
        self.check("invocation.exact_v003_profile_and_python", launch.get("script") == str(self.repo/"tools/research_hub_20261016/profile_image_study_local_v003.py")
                   and launch.get("python") == self.plan["python"]["executable"])
        start, deadline = launch["started_monotonic"], launch["deadline_monotonic"]
        self.check("invocation.clock", deadline == start+7200 and terminal.get("started_monotonic") == start
                   and terminal.get("deadline_monotonic") == deadline)
        self.check("invocation.terminal_complete", self.complete, {"complete": self.complete,
                   "exit_code": terminal.get("exit_code"), "termination_reason": terminal.get("termination_reason")}, absent=not self.complete)
        if self.complete:
            self.check("invocation.success", terminal.get("exit_code") == 0 and terminal.get("termination_reason") is None
                       and terminal.get("supervisor_error") is None and terminal.get("child_failure") == "UNKNOWN")
        process = self.saved_json("child_process_identity.json")
        self.check("invocation.child_binding", process.get("launch_id") == self.args.launch_id
                   and process.get("pid") == launch.get("child_pid") == terminal.get("child_pid")
                   and process.get("create_time") == launch.get("child_create_time")
                   and process.get("supervisor_pid") == launch.get("supervisor_pid")
                   and process.get("supervisor_create_time") == launch.get("supervisor_create_time"))
        env = launch.get("environment_overrides", {})
        self.check("invocation.environment", all(env.get(k) == v for k, v in {
            "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}.items()))
        if self.args.invocation:
            manifest = self.read_json(self.args.invocation)
            self.evidence["root_invocation_manifest"] = {"file": dict(path=str(plain(self.args.invocation)), **sha(self.args.invocation)),
                                                        "receipt": manifest}
        return {"launch": launch, "terminal": terminal,
                "once_scope": "One ROOT-authorized launch_id/exclusive output; no PID polling or claim about unrelated invocations"}

    def resources(self):
        t = self.terminal
        child = self.saved_json("result.json") if (self.output/"result.json").exists() else self.saved_json("child_progress.json")
        self.child = child
        gauges = t["sampled_caps"]
        comparisons = {"sampled_aggregate_RSS_peak_bytes": CAPS["max_process_RSS_bytes"],
                       "sampled_output_disk_peak_bytes": CAPS["max_output_bytes"]}
        for key, cap in comparisons.items():
            value = gauges.get(key)
            known = type(value) is int and value >= 0
            self.check("resources."+key, known and value <= cap, {"sampled": value, "cap": cap}, absent=not known)
        peak = child.get("child_sampled_gauges", child.get("sampled_child_gauges", {}))
        for key in ("cuda_peak_allocated_bytes", "cuda_peak_reserved_bytes"):
            value = peak.get(key)
            known = type(value) is int and value >= 0
            self.check("resources."+key, known and value <= CAPS["max_gpu_allocator_bytes"],
                       {"allocator_peak": value, "cap": CAPS["max_gpu_allocator_bytes"]}, absent=not known)
        self.check("resources.sample_status", type(peak.get("samples")) is int and peak["samples"] > 0
                   and peak.get("sampling_failures") == 0, peak, absent=not self.complete)
        snapshots = t.get("process_snapshots", [])
        self.check("resources.process_samples_present", bool(snapshots), len(snapshots), absent=not snapshots)
        observed_peak = 0
        for sample in snapshots:
            sums = sum(row["RSS_bytes"] for row in sample["processes"])
            self.check("resources.snapshot_sum", sums == sample["aggregate_RSS_bytes"])
            observed_peak = max(observed_peak, sums)
        self.check("resources.snapshot_peak_bound", type(gauges.get("sampled_aggregate_RSS_peak_bytes")) is int
                   and observed_peak <= gauges["sampled_aggregate_RSS_peak_bytes"], observed_peak, absent=not snapshots)
        if self.complete:
            self.check("resources.pre_serialization_wall", 0 <= t["elapsed_seconds"] < 7200, t["elapsed_seconds"])
        if self.args.supervisor_events:
            event_path = plain(self.args.supervisor_events)
            if event_path.stat().st_size > 4*1024**2:
                raise ValueError("Supervisor events byte cap")
            events = []
            for line in event_path.read_bytes().splitlines():
                try:
                    event = strict_json(line)
                except (ValueError, UnicodeError):
                    continue
                if type(event) is dict and event.get("phase") == "HONLY_SUPERVISOR_TERMINAL":
                    events.append(event)
            self.check("resources.post_write_terminal_event_once", len(events) == 1, len(events), absent=not events)
            if len(events) == 1:
                event = events[0]
                admission = event.get("terminal_admission", {})
                if self.complete:
                    self.check("resources.post_write_wall_disk_admission", event.get("complete") is True
                        and admission.get("success") is True
                        and admission.get("post_write_verified_monotonic", math.inf) < self.launch["deadline_monotonic"]
                        and admission.get("post_write_output_bytes", math.inf)+admission.get("tail_stdout_reserved_bytes", math.inf) <= CAPS["max_output_bytes"], event)
            self.evidence["supervisor_terminal_events"] = events
            self.evidence["supervisor_events_file"] = dict(path=str(event_path), **sha(event_path))
        else:
            self.check("resources.post_write_wall_disk_admission", False,
                       "Terminal JSON elapsed is pre-serialization; no external final admission event supplied", absent=True)
        return {"supervisor_samples": gauges, "child_allocator_and_RSS_samples": peak,
                "measurement_scope": t.get("measurement_scope"),
                "limits": ["Sampled aggregate process-tree RSS; startup before sampling UNKNOWN",
                           "Allocator peaks are not total GPU/device or descendant memory",
                           "File lengths are not physical allocated disk; between-sample extrema UNKNOWN"]}

    def phases_and_work(self):
        child = self.child
        phases = child.get("phases", [])
        saved = []
        for path in sorted(self.output.glob("child_phase_*.json")):
            saved.append(self.read_json(path))
        stages = [x.get("stage") for x in saved]
        self.check("phases.saved_agree", phases == saved if "phases" in child else True)
        self.check("phases.expected_sequence", stages == PHASES if self.complete else stages == PHASES[:len(stages)], stages,
                   absent=not self.complete and stages != PHASES)
        self.check("phases.all_returned", all(x.get("returned") is True for x in saved),
                   [{"stage": x.get("stage"), "returned": x.get("returned")} for x in saved], absent=not self.complete)
        previous = -1.
        for phase in saved:
            elapsed = phase.get("cumulative_elapsed_seconds", -1)
            self.check("phases.monotonic_elapsed", type(elapsed) in (int, float) and elapsed >= previous)
            previous = elapsed
        actual = child.get("actual_work", {})
        nodes = actual.get("nodes", [])
        ids = [node.get("ledger_id") for node in nodes]
        self.check("work.unique_ledger_nodes", len(ids) == len(set(ids)))
        counts = actual.get("latest_native_counts", {})
        self.evidence["raw_latest_native_counts"] = counts
        self.evidence["raw_actual_work"] = actual
        self.evidence["raw_phase_receipts"] = saved
        if self.complete:
            self.check("work.joint_counts", counts.get("joint_attempts") == 48 and counts.get("joint_commits") == 48
                       and counts.get("joint_rollbacks", 0) == 0)
        loader = self.saved_json("actual_loader_binding.json")
        self.check("provenance.loader_binding", loader == self.plan["base_reference"])
        inventory = self.saved_json("actual_runtime_import_inventory.json")
        for name, row in self.plan["runtime"]["packages"].items():
            self.check("runtime.import_origin."+name, str(Path(inventory.get(name, "")).absolute()).casefold()
                       == str(Path(row["origin"]).absolute()).casefold())
        expected_project = {str(plain(self.repo/name)).casefold() for name in self.project_pins if name.startswith("src/")}
        seen_project = {str(Path(path).absolute()).casefold() for name, path in inventory.items()
                        if name == "virtualst" or name.startswith("virtualst.")}
        self.check("runtime.no_unpinned_project_import", seen_project <= expected_project,
                   {"imported_unique": len(seen_project), "unpinned": sorted(seen_project-expected_project)})
        if self.complete:
            self.check("runtime.project_closure40", len(seen_project) == 40, len(seen_project))
        return {"stages": stages, "actual_counts_policy": "Retain cumulative counters/unknown entries verbatim; do not sum snapshots, ancestors or gauges",
                "public_reload_evidence": "Six immutable public outer models and all24 sealed predictions through the source public load workflow; same-process evidence, no trainer-resume/fresh-process claim"}

    def study_contract(self):
        plan = self.saved_json("study/plan.json")
        self.study_plan = plan
        self.study_plan_pin = sha(self.output/"study/plan.json")
        wanted = {"fit_ids": FIT_IDS, "held_ids": HELD_IDS, "genes": self.plan["genes"],
                  "steps": 8, "lr": .003, "seconds_per_arm": 900, "seed": 41,
                  "primary_reference": PRIMARY, "data_pins": self.plan["data_pins"],
                  "panel_pin": self.plan["panel_metadata_pin"], "split_pin": self.plan["split_pin"]}
        self.check("study.plan_keys", set(plan) == set(wanted) | {"identity"})
        for key, value in wanted.items():
            self.check("study.plan."+key, plan.get(key) == value)
        identities = plan["identity"]
        self.check("study.identity_roster", set(identities) == set(FIT_IDS+HELD_IDS))
        for cid in FIT_IDS+HELD_IDS:
            item, source = identities[cid], self.source_rows[cid]
            self.check("study.identity."+cid, all(item.get(key) == source.get(key) for key in
                ("patient_id", "reported_patient_id", "source_id", "alias_ids")))
            supports = item.get("support_ids", [])
            self.check("study.support_ids."+cid, bool(supports) and len(supports) <= self.plan["limits"]["max_supports"]
                and len(supports) == len(set(supports))
                and all(type(value) is str and value for value in supports)
                and type(item.get("H_identity")) is str and re.fullmatch("[0-9a-f]{64}", item["H_identity"]) is not None)
            if cid in SUPPORTS:
                self.check("study.F_support_count."+cid, len(supports) == SUPPORTS[cid])
        fit_patients = {identities[c]["patient_id"] for c in FIT_IDS}
        held_patients = {identities[c]["patient_id"] for c in HELD_IDS}
        self.check("study.patient_split", not fit_patients & held_patients and len(fit_patients) == len(held_patients) == 4)
        return {"plan": plan, "pin": self.study_plan_pin,
                "scope": "All8 historical/adaptive cases; explicit source/reported patient/alias IDs retained; no untouched-holdout interpretation"}

    def fresh_factory_work(self):
        """Read saved phase/loader receipts; never open a weight or constructor."""
        phases = self.evidence.get("raw_phase_receipts", [])
        fresh = [phase for phase in phases if phase.get("stage") == "grouped_fresh_factory_and_weight_binding"]
        self.check("fresh_factory.phase_count", len(fresh) == 6, len(fresh), absent=not self.complete)
        actual = self.child.get("actual_work", {})
        counts = actual.get("latest_native_counts", {})
        for key in ("grouped_fresh_factory_attempts", "grouped_fresh_factory_returns"):
            self.check("fresh_factory.complete."+key, counts.get(key, 0) == 6, counts.get(key, 0), absent=not self.complete)
        native_nodes = [node for node in actual.get("nodes", []) if node.get("kind") == "public_native_Ledger"]
        self.check("fresh_factory.unique_native_event_owner", len(native_nodes) == 1, len(native_nodes), absent=not self.complete)
        native_events = native_nodes[0].get("events", []) if len(native_nodes) == 1 else []
        retained_events = [event for event in native_events if event.get("phase") == "retained_factory"]
        external = pin_rows(self.plan["external_source_pins"])
        reference = self.plan["base_reference"]
        vision = reference["runtime_path"]+"/timm/models/vision_transformer.py"
        expected_hashes = {
            vision: external[vision], reference["license_path"]: external[reference["license_path"]],
            reference["weight_path"]: {key: self.plan["weight_pin"][key] for key in ("bytes", "sha256")}}
        expected_parameter_count = sum(math.prod(record["shape"]) for record in kaiko_layout().values())
        details, matched_event_indices = [], []
        global_start = self.launch["started_monotonic"]
        for index, phase in enumerate(fresh):
            label = "fresh_factory.phase"+str(index+1)
            delta, io = phase.get("native_additive_delta", {}), phase.get("qualifier_IO_delta", {})
            for key in ("grouped_fresh_factory_attempts", "grouped_fresh_factory_returns",
                        "image_factory_attempts", "image_factory_returns", "retained_factory_attempts",
                        "retained_factory_returns", "image_foundation_releases", "image_live_foundation_instances"):
                self.check(label+".delta."+key, delta.get(key, 0) == 1, delta.get(key, 0), absent=not self.complete)
            self.check(label+".weight_outer_hash", io.get("raw_pin_hash_attempts") == io.get("raw_pin_hash_returns") == 1
                and io.get("raw_pin_hash_failures") == 0
                and io.get("raw_pin_hash_read_bytes") == self.plan["weight_pin"]["bytes"], io, absent=not self.complete)
            self.check(label+".source_and_owned_constructor_charge", all(type(delta.get(key)) in (int, float) and delta[key] > 0
                for key in ("foundation_state_hash_bytes", "owned_ancestry_bytes", "image_parameter_transfer_bytes",
                            "image_tail_template_bytes", "image_initial_tail_state_bytes", "role_tail_constructions")),
                {key: delta.get(key) for key in ("foundation_state_hash_bytes", "owned_ancestry_bytes", "image_parameter_transfer_bytes")},
                absent=not self.complete)
            latest = phase.get("latest_native_counts", {})
            self.check(label+".fresh_cumulative_counters", latest.get("grouped_fresh_factory_attempts") == index+1
                and latest.get("grouped_fresh_factory_returns") == index+1, absent=not self.complete)
            elapsed, cumulative = phase.get("elapsed_seconds"), phase.get("cumulative_elapsed_seconds")
            finite = all(type(value) in (int, float) and math.isfinite(value) for value in (elapsed, cumulative))
            self.check(label+".inside_original_common_clock", finite and 0 < elapsed <= cumulative < 7200,
                       {"phase_seconds": elapsed, "cumulative_seconds": cumulative}, absent=not self.complete)
            if not finite:
                continue
            low, high = global_start+cumulative-elapsed, global_start+cumulative
            candidates = [(event_index, event) for event_index, event in enumerate(retained_events)
                          if type(event.get("monotonic")) in (int, float) and low <= event["monotonic"] <= high]
            self.check(label+".one_bound_retained_loader_event", len(candidates) == 1, len(candidates), absent=not self.complete)
            row = {"ordered_arm_association": list(ARMS)[index] if index < 6 else "UNEXPECTED_EXTRA",
                   "association_scope": "Derived from frozen run_study.ARMS order; repeated phase receipts themselves contain no arm field",
                   "phase_receipt": phase, "retained_loader_event_count": len(candidates)}
            if len(candidates) == 1:
                event_index, event = candidates[0]
                matched_event_indices.append(event_index)
                loader = event.get("loader", {})
                events = loader.get("events", [])
                hashes = [record for record in events if record.get("stage") == "hash"]
                self.check(label+".loader_three_dependency_hashes", len(hashes) == 3
                           and {record.get("dependency") for record in hashes} == set(expected_hashes)
                           and loader.get("hash_calls") == 3)
                for record in hashes:
                    dependency = record.get("dependency")
                    wanted = expected_hashes.get(dependency)
                    self.check(label+".loader_hash."+str(dependency), wanted is not None
                        and record.get("matched") is True and all(record.get(key) == wanted[key] for key in ("bytes", "sha256")))
                self.check(label+".loader_initialization_and_checkpoint_counts", loader.get("model_initializations") == 1
                           and loader.get("base_loads") == 1 and loader.get("loaded_parameters") == expected_parameter_count)
                def stage(name):
                    return [record for record in events if record.get("stage") == name]
                initialization_attempt = stage("model_initialization_attempt")
                initialization = stage("model_initialization")
                base_attempt = stage("base_load_attempt")
                strict = stage("strict_state_validation_and_apply")
                total = stage("load_base_total")
                self.check(label+".new_constructor_receipt", len(initialization_attempt) == len(initialization) == 1
                    and initialization_attempt[0].get("seed") == 41
                    and initialization[0].get("parameters") == expected_parameter_count)
                self.check(label+".checkpoint_read_receipt", len(base_attempt) == len(stage("checkpoint_read")) == 1
                    and base_attempt[0].get("weights_only") is True and base_attempt[0].get("map_location") == "cpu")
                self.check(label+".strict_state_apply", len(strict) == 1
                    and strict[0].get("tensor_count") == 150 and strict[0].get("tensor_numel") == expected_parameter_count)
                self.check(label+".loader_common_clock_charge", len(total) == 1
                    and type(total[0].get("elapsed_s")) in (int, float)
                    and 0 < total[0]["elapsed_s"] <= elapsed+1e-6
                    and total[0].get("device") == "cuda:0" and total[0].get("seed") == 41)
                row.update(retained_loader_event=event,
                    authenticated_outer_weight_hash_bytes=io.get("raw_pin_hash_read_bytes"),
                    authenticated_loader_weight_hash_bytes=self.plan["weight_pin"]["bytes"],
                    loader_dependency_hash_bytes=sum(record.get("bytes", 0) for record in hashes),
                    checkpoint_deserialization_read_bytes="UNKNOWN_NOT_RECORDED_BY_LOADER",
                    raw_loader_details=loader)
            details.append(row)
        self.check("fresh_factory.distinct_six_bound_loader_events", len(matched_event_indices) == len(set(matched_event_indices)) == 6,
                   matched_event_indices, absent=not self.complete)
        return {"fresh_phase_count": len(fresh), "fresh_details": details,
                "returned_fresh_factory_phase_seconds_sum": math.fsum(phase.get("elapsed_seconds", 0)
                    for phase in fresh if phase.get("returned") is True and type(phase.get("elapsed_seconds")) in (int, float)),
                "other_global_factory_counts_recorded_without_old_exact_count_assumption": {
                    key: counts.get(key, "UNKNOWN") for key in ("image_factory_attempts", "image_factory_returns",
                    "retained_factory_attempts", "retained_factory_returns")},
                "cost_policy": "Six additional outer weight authentication hashes, six loader source/license/weight authentication passes, six new constructor/checkpoint receipts and six fresh releases are charged inside the existing7200s clock. Loader durations are nested within fresh phase wall, never added to their ancestor duration; physical I/O/cache/deserialization read byte counts remain UNKNOWN where unrecorded."}

    def training(self):
        reports = {}
        seal_path = self.output/"study/predictions_sealed.json"
        if seal_path.exists():
            reports = self.read_json(seal_path).get("reports", {})
        else:
            for arm in ARMS:
                path = self.output/"study"/arm/"study.json"
                if path.exists():
                    reports[arm] = self.read_json(path).get("provenance", {})
        self.reports = reports
        self.check("training.reports_six", set(reports) == set(ARMS), list(reports), absent=not self.complete)
        common = []
        known_commits, known_attempts, fit_seconds = 0, 0, {}
        for arm, provenance in reports.items():
            if arm not in ARMS:
                raise ValueError("Unexpected saved arm")
            mode, programs, frozen = ARMS[arm]
            receipt = provenance["fit"]
            prefix = "training."+arm+"."
            self.check(prefix+"provenance", set(provenance) == {"arm", "init", "fit", "plan_sha256"}
                and provenance.get("arm") == arm and provenance.get("plan_sha256") == self.study_plan_pin["sha256"])
            attempts, commits, rollbacks = (receipt.get(key) for key in ("attempts", "commits", "rollbacks"))
            self.check(prefix+"truthful_atomic_counts", all(type(value) is int and value >= 0 for value in (attempts, commits, rollbacks))
                and commits+rollbacks == attempts and attempts <= 8 and len(receipt.get("losses", [])) == commits)
            wanted = {"attempts": 8, "commits": 8, "rollbacks": 0, "rows": 9032,
                      "image_replay_rows": 0 if frozen else 9032, "status": "complete", "frozen_image": frozen,
                      "structurally_unused_elements": 192 if mode == "local" else 0}
            for key, value in wanted.items():
                self.check(prefix+key, receipt.get(key) == value, receipt.get(key), absent=not self.complete)
            losses = receipt.get("losses", [])
            self.check(prefix+"finite_losses", all(type(value) in (int, float) and math.isfinite(value) for value in losses), losses)
            elapsed = receipt.get("fit_seconds")
            self.check(prefix+"fit_seconds", type(elapsed) in (int, float) and math.isfinite(elapsed) and 0 < elapsed <= 900,
                       elapsed, absent=not self.complete)
            fit_seconds[arm] = elapsed
            layout, flags = model_layout(programs), trainable_flags(mode, programs)
            runtime = {key: value for key, value in layout.items() if flags[key]}
            active = {key: value for key, value in runtime.items() if not (frozen and key.startswith("tail."))}
            active_count = sum(math.prod(value["shape"]) for value in active.values())
            runtime_count = sum(math.prod(value["shape"]) for value in runtime.values())
            excluded = wanted["structurally_unused_elements"]
            decoder = sum(math.prod(value["shape"]) for key, value in active.items()
                          if key.startswith("core.") and not key.startswith("core.encoder."))-excluded
            self.check(prefix+"active_names", len(receipt.get("active_names", [])) == len(active)
                       and set(receipt.get("active_names", [])) == set(active))
            for key, value in {"active_parameters": active_count, "runtime_trainable_parameters": runtime_count,
                               "effective_active_parameters": active_count-excluded, "effective_decoder_parameters": decoder}.items():
                self.check(prefix+key, receipt.get(key) == value, {"saved": receipt.get(key), "independent": value})
            init = provenance["init"]
            common.append((init.get("tail_hash"), init.get("encoder_hash"), init.get("mean")))
            known_commits += commits if type(commits) is int else 0
            known_attempts += attempts if type(attempts) is int else 0
        self.check("training.common_initial_signature", bool(common) and all(value == common[0] for value in common), absent=not self.complete)
        self.check("training.complete_48_commits", known_commits == known_attempts == 48,
                   {"saved_receipt_commits": known_commits, "saved_receipt_attempts": known_attempts}, absent=not self.complete)
        known_fit_seconds = math.fsum(value for value in fit_seconds.values() if type(value) in (int, float) and math.isfinite(value))
        if self.complete:
            self.check("training.serial_fit_wall_bound", known_fit_seconds <= self.terminal["elapsed_seconds"], known_fit_seconds)
        return {"reports": reports, "saved_receipt_commits": known_commits, "saved_receipt_attempts": known_attempts,
                "fit_seconds_by_arm": fit_seconds,
                "known_returned_fit_seconds_sum": known_fit_seconds,
                "seconds_per_committed_step_by_arm": {arm: elapsed/reports[arm]["fit"]["commits"]
                    for arm, elapsed in fit_seconds.items() if type(elapsed) in (int, float) and reports[arm]["fit"].get("commits", 0) > 0},
                "non_fit_pre_serialization_common_wall_remainder_seconds": self.terminal["elapsed_seconds"]-known_fit_seconds if self.complete else "UNKNOWN_PARTIAL",
                "cost_scope": "Actual returned per-arm fit durations and counters; cumulative native ledger separately retained, no double summation or invented zero opaque/partial work"}

    def public_source_map(self):
        root = self.repo/"src/virtualst"
        files = [root/"__init__.py", *(root/name for name in
                  ("native_response_v002/__init__.py", "native_response_v002/operator.py", "native_response_v002/solver.py"))]
        for package in PUBLIC_PACKAGES:
            files.extend(sorted((root/package).glob("*.py")))
        return {path.relative_to(root).as_posix(): sha(path)["sha256"] for path in files}

    def bundle(self):
        first = len(self.checks)
        self.bundle_meta_by_arm = {}
        for arm in ARMS:
            self.current_arm = arm
            self.section("owned_public_bundle."+arm, lambda: self.one_bundle(arm))
            self.current_arm = None
        self.models_valid = len(self.bundle_meta_by_arm) == 6 and all(value["status"] == "PASS" for value in self.checks[first:])
        return {"six_models_independently_valid": self.models_valid,
                "completed_model_count": len(self.bundle_meta_by_arm)}

    def one_bundle(self, arm):
        mode, programs, frozen = ARMS[arm]
        root = plain(self.output/"study"/arm, inside=self.output)
        outer = self.read_json(root/"study.json")
        self.check("bundle.outer_schema", set(outer) == {"schema", "source_pins", "provenance", "files"}
                   and outer.get("schema") == "virtualst.image_context_study.v001")
        own = {path.name: sha(path)["sha256"] for path in (self.repo/"src/virtualst/image_context_study_v001").glob("*.py")}
        self.check("bundle.own_source_pins", outer.get("source_pins") == own)
        self.check("bundle.outer_members", {p.name for p in root.iterdir()} == {"model", "study.json"})
        model = plain(root/"model", inside=root)
        files = outer["files"]
        self.check("bundle.outer_inventory", set(files) == {"model/"+p.name for p in model.iterdir()})
        actual_files = {}
        for name, digest in files.items():
            if not name.startswith("model/") or Path(name).parts != ("model", Path(name).name):
                raise ValueError("Closed flat outer member path")
            pin = sha(plain(root/name, inside=root))
            self.check("bundle.outer_hash."+name, pin["sha256"] == digest)
            actual_files[name] = pin
        meta = self.read_json(model/"bundle.json")
        self.check("bundle.inner_schema", set(meta) == {"schema", "source_pins", "module_policy", "spec", "image_spec", "architecture", "inventory", "flags"}
                   and meta.get("schema") == "virtualst.image_context_measure.bundle.v002")
        self.check("bundle.public_source_pins", meta.get("source_pins") == self.public_source_map())
        self.check("bundle.architecture", meta.get("architecture") == "retained_kaiko"
                   and meta.get("module_policy") == "all_eval_selected_parameters_trainable")
        spec = meta["spec"]
        expected_config = dict(self.plan["model_config"], mode=mode, programs=programs)
        self.check("bundle.spec", set(spec) == set(expected_config) | {"genes", "assay_id", "feature_provenance", "area_unit"}
                   and all(spec.get(key) == value for key, value in expected_config.items())
                   and spec.get("genes") == self.plan["genes"]
                   and spec.get("assay_id") == "native_original_counts"
                   and spec.get("feature_provenance") == "retained_Kaiko_RGB_native_support"
                   and spec.get("area_unit") == "native_support_identity_no_physical_MPP_claim")
        self.check("bundle.base_reference", meta["image_spec"].get("base_reference") == self.plan["base_reference"])
        inventories = {"ancestry": kaiko_layout(), "model": model_layout(programs)}
        self.check("bundle.groups", set(meta["inventory"]) == set(inventories))
        members, total = {"bundle.json"}, 0
        headers, ancestry_records, ancestry_tail_files, model_tail_files = {}, {}, {}, {}
        for group, expected in inventories.items():
            actual = meta["inventory"][group]
            self.check("bundle.keys."+group, set(actual) == set(expected), {"saved": len(actual), "expected": len(expected)})
            for index, name in enumerate(sorted(expected)):
                wanted = expected[name]
                record = actual[name]
                if set(record) != {"file", "shape", "dtype", "bytes", "sha256"}:
                    raise ValueError("Closed tensor member schema")
                filename = record["file"]
                if Path(filename).name != filename or filename in members:
                    raise ValueError("Unique flat tensor member required")
                self.check("bundle.canonical_saved_filename."+group+"."+name, filename == group+"_"+str(index)+".npy")
                members.add(filename)
                path = plain(model/filename, inside=model)
                actual_pin = actual_files["model/"+filename]
                header = npy_header(path, self.plan["limits"]["max_array_bytes"])
                self.check("bundle.member."+group+"."+name,
                    actual_pin == {k: record[k] for k in ("bytes", "sha256")}
                    and record["shape"] == header["shape"] == wanted["shape"]
                    and record["dtype"] == header["dtype"] == wanted["dtype"])
                headers[filename] = {"state_name": group+"."+name, **header}
                if group == "ancestry":
                    ancestry_records[name] = {"dtype": header["dtype"], "shape": header["shape"],
                                              "sha256": payload_hash(path, header["header_bytes"])}
                    if name.startswith(("blocks.11.", "norm.")):
                        tail_name = name.replace("blocks.11.", "block.", 1) if name.startswith("blocks.11.") else name
                        ancestry_tail_files[tail_name] = (path, header)
                elif name.startswith("tail."):
                    model_tail_files[name[5:]] = (path, header)
                total += header["bytes"]
        self.check("bundle.inner_inventory", {p.name for p in model.iterdir()} == members)
        owned_total = total+actual_files["model/bundle.json"]["bytes"]+(root/"study.json").stat().st_size
        self.check("bundle.byte_limit", owned_total <= self.plan["limits"]["max_artifact_bytes"], owned_total)
        flags = trainable_flags(mode, programs)
        self.check("bundle.flags", meta.get("flags") == flags and all(type(x) is bool for x in meta.get("flags", {}).values()))
        image = meta["image_spec"]
        prefix = {k: v for k, v in ancestry_records.items() if not k.startswith(("blocks.11.", "norm."))}
        tail = {(k.replace("blocks.11.", "block.", 1) if k.startswith("blocks.11.") else k): v
                for k, v in ancestry_records.items() if k.startswith(("blocks.11.", "norm."))}
        self.check("bundle.ancestry_frozen_prefix_identity", image.get("frozen_prefix_identity") == hashlib.sha256(canonical(prefix)).hexdigest())
        self.check("bundle.ancestry_initial_tail_identity", image.get("initial_tail_identity") == hashlib.sha256(canonical(tail)).hexdigest())
        self.check("bundle.image_spec_layout", all(image.get(k) == v for k, v in {
            "schema": "virtualst.native_response_optimized.image_spec.v001",
            "recipe": "OWN_SHARED_FROZEN_PREFIX_DISTINCT_ROLE_TAILS_v001", "embedding_dim": 768,
            "blocks": 12, "prefix_tokens": 1, "spatial_tokens": 196,
            "prefix_boundary": "complete197_before_block11", "image_dtype": "float32", "head_dtype": "float64",
            "device": "cuda:0", "context_recipe": "frozen_context_prefix_CLS"}.items())
            and image.get("tail_state_spec") == {k: {"shape": v["shape"], "dtype": v["dtype"]} for k, v in tail.items()})
        provenance = outer["provenance"]
        self.check("bundle.provenance.seal_report", provenance == self.reports.get(arm)
                   and provenance.get("arm") == arm and provenance.get("plan_sha256") == self.study_plan_pin["sha256"])
        init = provenance.get("init", {})
        self.check("bundle.provenance.init", init.get("head_first") is True
                   and init.get("fit_patients") == sorted(value["patient_id"] for value in self.fit_identity.values())
                   and len(init.get("mean", [])) == 128
                   and all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in init.get("mean", [])))
        initial_tail_hash = state_hash_files(ancestry_tail_files)
        final_tail_hash = state_hash_files(model_tail_files)
        self.check("bundle.provenance.initial_tail_hash", init.get("tail_hash") == initial_tail_hash)
        self.check("bundle.provenance.final_tail_hash", provenance.get("fit", {}).get("tail_final_hash") == final_tail_hash)
        if frozen:
            self.check("bundle.frozen_image_tail_unchanged", final_tail_hash == initial_tail_hash)
        self.bundle_meta_by_arm[arm] = meta
        return {"outer": outer, "full_member_SHA256": actual_files, "NPY_headers": headers,
                "independent_ancestry_payload_records": ancestry_records,
                "independent_layout_counts": {key: len(value) for key, value in inventories.items()},
                "policy": "Every saved owned model/ancestry member full-hashed; header/layout and trainability flags checked without constructing/loading a model"}

    def bank(self):
        root = plain(self.output/"shared_bank", inside=self.output)
        meta = self.read_json(root/"bank.json")
        self.check("bank.schema", set(meta) == {"schema", "case_ids", "image_spec", "cases", "shards", "identity"}
                   and meta.get("schema") == "virtualst.native_response_optimized.image_bank.v001")
        identity = hashlib.sha256(canonical({k: v for k, v in meta.items() if k != "identity"})).hexdigest()
        self.check("bank.metadata_identity", meta.get("identity") == identity)
        all_ids = FIT_IDS+HELD_IDS
        self.check("bank.roster", meta.get("case_ids") == all_ids and set(meta["cases"]) == set(meta["shards"]) == set(all_ids))
        self.check("bank.image_spec", meta.get("image_spec", {}).get("base_reference") == self.plan["base_reference"]
                   and meta.get("image_spec", {}).get("embedding_dim") == 768)
        for arm, bundle in getattr(self, "bundle_meta_by_arm", {}).items():
            self.check("bank.bundle_image_spec."+arm, meta["image_spec"] == bundle["image_spec"])
        expected_names, rows, case_supports = {"bank.json"}, [], {}
        for case_index, cid in enumerate(all_ids):
            self.check("bank.H_identity."+cid, meta["cases"].get(cid) == self.study_plan["identity"][cid]["H_identity"])
            end = 0
            for shard in meta["shards"][cid]:
                if set(shard) != {"start", "stop", "members"} or shard["start"] != end or not end < shard["stop"] <= end+4:
                    raise ValueError("Bank shard exact row-block cover")
                start, end = shard["start"], shard["stop"]
                n, e = end-start, 768
                expected = {"local": ([n, 197, e], "<f4"), "context": ([n, 197, e], "<f4"),
                            "weights": ([n, 196], "<f8"), "geometry": ([n, 2], "<f8"),
                            "rgb": ([n, 6], "<f8"), "descriptor": ([n, 3*e+8], "<f8")}
                if set(shard["members"]) != set(expected):
                    raise ValueError("Bank six-member contract")
                for kind, record in shard["members"].items():
                    name = record["file"]
                    wanted_name = f"c{case_index:06d}_r{start:09d}_{kind}.npy"
                    if set(record) != {"file", "bytes", "sha256", "shape", "dtype"} or name != wanted_name or name in expected_names:
                        raise ValueError("Bank closed bounded member/path")
                    expected_names.add(name)
                    path = plain(root/name, inside=root)
                    header = npy_header(path, self.plan["limits"]["max_array_bytes"])
                    shape, dtype = expected[kind]
                    self.check("bank.header."+name, record["shape"] == header["shape"] == shape
                               and record["dtype"] == header["descr"] == dtype and record["bytes"] == header["bytes"])
                    row = {"file": name, "header": header,
                           "declared_payload_file_SHA256": record["sha256"],
                           "independent_full_file_SHA256": "NOT_READ_HEADER_ONLY"}
                    if self.args.hash_bank_payloads:
                        pin = sha(path)
                        self.check("bank.payload_hash."+name, pin == {k: record[k] for k in ("bytes", "sha256")})
                        row["independent_full_file_SHA256"] = pin["sha256"]
                    rows.append(row)
            case_supports[cid] = end
        wanted_supports = {cid: len(self.study_plan["identity"][cid]["support_ids"]) for cid in all_ids}
        self.check("bank.native_support_count", case_supports == wanted_supports, case_supports)
        self.check("bank.inventory", {p.name for p in root.iterdir()} == expected_names)
        return {"bank_metadata_pin": sha(root/"bank.json"), "case_supports": case_supports,
                "payload_SHA256_independently_verified": self.args.hash_bank_payloads,
                "scope": "Full saved bank metadata, member names/size/NPYheader/layout; file payload hashes only if explicit --hash-bank-payloads", "members": rows}

    def prediction_seal(self):
        self.seal_valid = False
        first = len(self.checks)
        seal = self.saved_json("study/predictions_sealed.json")
        expected = {arm+"__"+cid+".npy" for arm in ARMS for cid in HELD_IDS}
        self.check("seal.schema", set(seal) == {"schema", "files", "plan_sha256", "reports"}
                   and seal.get("schema") == "virtualst.study.predictions.v001")
        self.check("seal.inventory24", set(seal["files"]) == expected and len(expected) == 24)
        self.check("seal.plan_and_models", seal.get("plan_sha256") == self.study_plan_pin["sha256"]
                   and seal.get("reports") == self.reports and getattr(self, "models_valid", False))
        self.predictions = {arm: {} for arm in ARMS}
        pins, summaries, total, last_written = {}, {}, 0, 0
        for name in sorted(expected):
            path = plain(self.output/"study"/name, inside=self.output)
            pin = sha(path)
            self.check("seal.hash."+name, pin["sha256"] == seal["files"][name])
            total += pin["bytes"]
            if total > 2*1024**3:
                raise ValueError("Saved prediction aggregate byte cap before numeric decode")
            arm, cid = name[:-4].split("__", 1)
            shape = [len(self.study_plan["identity"][cid]["support_ids"]), 128]
            header, values = read_values(path, expected_shape=shape)
            self.check("seal.axes."+name, header["shape"] == shape and len(values) == math.prod(shape))
            good = all(math.isfinite(value) and value > 0 for value in values)
            self.check("seal.finite_positive."+name, good)
            self.predictions[arm][cid] = values
            pins[name] = pin
            summaries[name] = {"shape": header["shape"], "finite_positive": good,
                               "min": min(values) if good else None, "max": max(values) if good else None}
            last_written = max(last_written, path.stat().st_mtime_ns)
        self.check("seal.aggregate_byte_limit", total <= 2*1024**3, total)
        seal_time = (self.output/"study/predictions_sealed.json").stat().st_mtime_ns
        self.check("seal.saved_mtime_prediction_order", last_written <= seal_time,
                   {"latest_prediction_mtime_ns": last_written, "seal_mtime_ns": seal_time})
        self.seal_valid = all(value["status"] == "PASS" for value in self.checks[first:])
        self.prediction_seal_time = seal_time
        return {"independently_valid_before_saved_truth_read": self.seal_valid,
                "seal_pin": sha(self.output/"study/predictions_sealed.json"), "prediction_pins": pins,
                "numeric_health": summaries,
                "temporal_limit": "Saved filesystem mtime order is corroboration, not tamper-proof temporal attestation; source control flow and exclusive once marker are checked separately"}

    def saved_truth(self):
        self.truth_valid = False
        if not getattr(self, "seal_valid", False):
            self.check("truth.read_gate", False, "Complete24 prediction seal + six owned models not independently valid; saved numeric truth not opened", absent=True)
            return {"saved_truth_numeric_read": False}
        marker = self.saved_json("study/truth_access_started.json")
        seal = self.saved_json("study/truth_sealed.json")
        expected = {"truth__"+cid+"__"+kind+".npy" for cid in HELD_IDS for kind in ("counts", "observed")}
        first = len(self.checks)
        self.check("truth.once_marker", marker == {"once": True})
        self.check("truth.seal_inventory", set(seal) == {"files"} and set(seal["files"]) == expected)
        marker_time = (self.output/"study/truth_access_started.json").stat().st_mtime_ns
        seal_time = (self.output/"study/truth_sealed.json").stat().st_mtime_ns
        self.check("truth.saved_mtime_seal_before_once", self.prediction_seal_time <= marker_time <= seal_time)
        if not all(value["status"] == "PASS" for value in self.checks[first:]):
            self.check("truth.metadata_read_gate", False, "Once marker/truth seal metadata invalid; saved panel truth not opened", absent=True)
            return {"saved_panel_truth_numeric_read": False}
        self.truth = {}
        summaries, total = {}, 0
        for cid in HELD_IDS:
            paths = {kind: plain(self.output/"study"/("truth__"+cid+"__"+kind+".npy"), inside=self.output)
                     for kind in ("counts", "observed")}
            pins = {kind: sha(path) for kind, path in paths.items()}
            for kind, path in paths.items():
                self.check("truth.hash."+cid+"."+kind, pins[kind]["sha256"] == seal["files"][path.name])
                total += pins[kind]["bytes"]
                self.check("truth.saved_mtime."+cid+"."+kind, marker_time <= path.stat().st_mtime_ns <= seal_time)
            identity = self.study_plan["identity"][cid]
            shape = [len(identity["support_ids"]), 128]
            if total > 2*1024**3:
                raise ValueError("Saved truth aggregate byte cap before numeric decode")
            y_header, y = read_values(paths["counts"], expected_shape=shape)
            mask_header, mask = read_values(paths["observed"], boolean=True, expected_shape=shape)
            self.check("truth.axes."+cid, y_header["shape"] == mask_header["shape"] == shape
                       and len(y) == len(mask) == math.prod(shape))
            observed = [index for index, value in enumerate(mask) if value]
            valid = bool(observed) and all(
                math.isfinite(y[index]) and y[index] >= 0 and y[index].is_integer() if present else math.isnan(y[index])
                for index, present in enumerate(mask))
            self.check("truth.native_integer_mask_nan."+cid, valid)
            # Only metadata from the saved conversion is read. Its full original
            # counts.npy/observed.npy numeric copies are intentionally unopened.
            assay_path = self.output/"held_truth"/cid/"assay.json"
            assay = self.read_json(assay_path)
            self.check("truth.source_metadata_schema."+cid, set(assay) == {
                "schema", "support_ids", "gene_ids", "measurement", "missing", "provenance", "members", "identity"}
                and assay.get("schema") == "virtualst.native_response_optimized.original_assay.v001")
            self.check("truth.source_metadata_identity."+cid, assay.get("identity") ==
                       hashlib.sha256(canonical({k: v for k, v in assay.items() if k != "identity"})).hexdigest())
            axis_mask = truth_axis_mask_contract(
                assay.get("support_ids", []), identity["support_ids"],
                assay.get("gene_ids", []), self.plan["genes"], y, mask)
            self.check("truth.source_axes."+cid, axis_mask["valid"], axis_mask)
            self.check("truth.source_units."+cid, assay.get("measurement") == "author_retained_catalogue_native_captured_integer_counts"
                       and assay.get("missing") == "NaN_iff_unobserved_explicit_stored_zero_is_observed")
            provenance = assay["provenance"]
            for kind in ("image", "selection", "counts"):
                actual, wanted = provenance[kind], self.source_rows[cid]["files"][kind]
                actual_path = Path(actual["path"])
                wanted_path = Path(wanted["path"])
                actual_path = actual_path if actual_path.is_absolute() else self.repo/actual_path
                wanted_path = wanted_path if wanted_path.is_absolute() else self.repo/wanted_path
                self.check("truth.source_pin_metadata."+cid+"."+kind,
                    str(actual_path.absolute()).casefold() == str(wanted_path.absolute()).casefold()
                    and all(actual[key] == wanted[key] for key in ("bytes", "sha256")))
            self.truth[cid] = (y, mask, observed)
            summaries[cid] = {"shape": shape, "saved_panel_pins": pins, "saved_assay_metadata_pin": sha(assay_path),
                "observed_entries": len(observed), "missing_entries": len(mask)-len(observed),
                "observed_zeros": sum(y[index] == 0 for index in observed),
                "native_integer_mask_nan_valid": valid, "source_axis_mask_contract": axis_mask}
        self.check("truth.aggregate_byte_limit", total <= 2*1024**3, total)
        self.truth_valid = all(value["status"] == "PASS" for value in self.checks[first:])
        return {"saved_panel_truth_numeric_read": True, "independently_valid": self.truth_valid,
                "once_marker": marker, "truth_seal_pin": sha(self.output/"study/truth_sealed.json"), "cases": summaries,
                "unopened": "All original source RNA and all held_truth/{cid}/counts.npy,observed.npy full-assay numeric copies"}

    def scores(self):
        if not getattr(self, "truth_valid", False):
            self.check("scores.read_gate", False, "Saved panel truth not independently valid; RAW MSE not computed", absent=True)
            return {"arithmetic_recomputed": False}
        mse, relative, aggregate = {}, {}, {}
        for arm in ARMS:
            mse[arm] = {}
            for cid in HELD_IDS:
                y, mask, observed = self.truth[cid]
                pred = self.predictions[arm][cid]
                mse[arm][cid] = math.fsum((pred[index]-y[index])**2 for index in observed)/len(observed)
        self.check("scores.reference_positive", all(value > 0 and math.isfinite(value) for value in mse[PRIMARY].values()))
        for arm in ARMS:
            relative[arm] = {cid: 1-mse[arm][cid]/mse[PRIMARY][cid] for cid in HELD_IDS}
            grouped = {}
            for cid in HELD_IDS:
                identity = self.study_plan["identity"][cid]
                grouped.setdefault(identity["source_id"], {}).setdefault(identity["patient_id"], []).append(relative[arm][cid])
            aggregate[arm] = math.fsum(math.fsum(math.fsum(v)/len(v) for v in patients.values())/len(patients)
                                      for patients in grouped.values())/len(grouped)
        computed = {"raw_mse": mse, "case_relative_improvement": relative,
                    "source_patient_equal_mean_case_relative_improvement": aggregate,
                    "primary_reference": PRIMARY, "adaptive_cases": True,
                    "cost": {arm: provenance["fit"] for arm, provenance in self.reports.items()}}
        saved = self.saved_json("study/scores.json")
        self.check("scores.schema", set(saved) == set(computed))
        def compare(actual, expected, location):
            if type(expected) is dict:
                self.check(location+".keys", type(actual) is dict and set(actual) == set(expected))
                if type(actual) is dict:
                    for key, value in expected.items():
                        if key in actual:
                            compare(actual[key], value, location+"."+key)
            elif type(expected) is float:
                self.check(location, type(actual) in (int, float) and math.isfinite(actual)
                           and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12),
                           {"saved": actual, "independent": expected})
            else:
                self.check(location, actual == expected)
        compare(saved, computed, "scores.independent")
        if self.complete:
            compare(self.child.get("result"), computed, "scores.child_result")
        self.check("scores.saved_mtime_after_truth", (self.output/"study/scores.json").stat().st_mtime_ns >=
                   (self.output/"study/truth_sealed.json").stat().st_mtime_ns)
        self.scientific_endpoint = {"candidate": "dynamic", "reference": PRIMARY,
            "primary": "RAW_MSE source-equal then patient-equal then case-equal mean case-relative improvement",
            "observed_primary_relative_improvement": aggregate["dynamic"],
            "minimum_strictly_greater_than_20pct_met": aggregate["dynamic"] > .20,
            "approximately_30pct_target_reached_at_or_above_30pct": aggregate["dynamic"] >= .30,
            "all_case_relative_improvements": relative["dynamic"],
            "all_four_cases_improve": all(value > 0 for value in relative["dynamic"].values()),
            "source_groups": len({self.study_plan["identity"][cid]["source_id"] for cid in HELD_IDS}),
            "patient_groups": len({self.study_plan["identity"][cid]["patient_id"] for cid in HELD_IDS}),
            "adaptive_scope": "All8 source cases historical/adaptive; observed grouped discriminator only, no untouched validation or final-mainline selection"}
        return {"arithmetic_recomputed": True, "scores": computed, "endpoint": self.scientific_endpoint,
                "numeric_method": "Standard-library full saved panel arithmetic with math.fsum; match NumPy saved arithmetic within rtol1e-10/atol1e-12"}

    def output_and_boundary(self):
        names, total = [], 0
        failures, partials, forbidden = [], [], []
        for folder, dirs, files in os.walk(self.output, followlinks=False):
            for name in dirs:
                plain(Path(folder)/name, inside=self.output)
            for name in files:
                path = plain(Path(folder)/name, inside=self.output)
                if not stat.S_ISREG(path.stat().st_mode):
                    raise ValueError("Regular saved output members required")
                rel = path.relative_to(self.output).as_posix()
                names.append(rel)
                total += path.stat().st_size
                if any(token in rel.lower() for token in ("truth", "scores", "metrics")):
                    lawful = (rel in {"study/truth_access_started.json", "study/truth_sealed.json", "study/scores.json"}
                        or rel in {"study/truth__"+cid+"__"+kind+".npy" for cid in HELD_IDS for kind in ("counts", "observed")}
                        or rel in {"held_truth/"+cid+"/"+member for cid in HELD_IDS for member in ("assay.json", "counts.npy", "observed.npy")})
                    if not lawful:
                        forbidden.append(rel)
                if "partial-" in rel or ".pending" in rel or ".uncommitted" in rel:
                    partials.append(rel)
                if rel.startswith("FAILED") or name in ("child_monitor_failure.json", "inconclusive.json", "study_inconclusive.json"):
                    failures.append({"file": rel, "pin": sha(path), "receipt": self.read_json(path)})
        self.check("output.byte_limit", total <= CAPS["max_output_bytes"], total)
        self.check("boundary.no_unexpected_truth_score_artifact", not forbidden, forbidden)
        if self.complete:
            self.check("output.no_partial_success", not partials and not failures, {"partials": partials, "failures": failures})
        for label, record in (("supervisor", getattr(self, "terminal", {})), ("child", getattr(self, "child", {}))):
            started = (self.output/"study/truth_access_started.json").exists()
            sealed = (self.output/"study/truth_sealed.json").exists()
            consumed = True if sealed else ("UNKNOWN_AFTER_ACCESS_STARTED" if started else False)
            self.check("boundary."+label, record.get("scientific_scope") == "GROUPED_EFFECT_ONCE_HELD_TRUTH_AFTER_PREDICTION_SEAL"
                       and record.get("truth_access_started") == started and record.get("truth_consumed") == consumed,
                       {key: record.get(key) for key in ("scientific_scope", "truth_access_started", "truth_consumed")},
                       absent=not self.complete)
        if self.complete:
            wanted = {"plan.json", "predictions_sealed.json", "truth_access_started.json", "truth_sealed.json", "scores.json"} | set(ARMS)
            wanted |= {arm+"__"+cid+".npy" for arm in ARMS for cid in HELD_IDS}
            wanted |= {"truth__"+cid+"__"+kind+".npy" for cid in HELD_IDS for kind in ("counts", "observed")}
            self.check("output.closed_complete_study_inventory", {p.name for p in (self.output/"study").iterdir()} == wanted)
            self.check("output.held_conversion_roster", {p.name for p in (self.output/"held_truth").iterdir()} == set(HELD_IDS))
        return {"regular_file_count": len(names), "file_length_sum": total, "file_names": sorted(names),
                "partial_members": partials, "original_failure_receipts": failures,
                "boundary_scope": "Saved record/artifact and executed code-path evidence; only saved panel truth numeric files read; no claim to reconstruct unrecorded reads or opaque internal work"}

    def run(self):
        self.section("card", self.card)
        if not hasattr(self, "plan"):
            return self.report()
        self.section("pinned_sources_and_snapshots", self.pinned_sources)
        self.section("invocation", self.invocation)
        if hasattr(self, "terminal"):
            self.section("resources", self.resources)
        if hasattr(self, "child"):
            self.section("phases_and_work", self.phases_and_work)
            self.section("fresh_factory_work", self.fresh_factory_work)
        self.section("study_contract", self.study_contract)
        if hasattr(self, "study_plan"):
            self.section("training", self.training)
            self.section("owned_public_bundle", self.bundle)
            self.section("shared_bank", self.bank)
            self.section("prediction_seal", self.prediction_seal)
            self.section("saved_panel_truth", self.saved_truth)
            self.section("saved_only_scores", self.scores)
        self.section("output_and_boundary", self.output_and_boundary)
        return self.report()

    def report(self):
        failures = sum(x["status"] == "FAIL" for x in self.checks)
        unknown = sum(x["status"] == "INCONCLUSIVE" for x in self.checks)
        status = ("INCONCLUSIVE_SAVED_GROUPED_AUDIT" if not self.complete else
                  "FAIL_SAVED_CONTRACT_MISMATCH" if failures else
                  "INCONCLUSIVE_SAVED_GROUPED_AUDIT" if unknown else
                  "PASS_SAVED_GROUPED_AUDIT")
        return {"schema": "virtualst.image_study.saved_grouped_audit.v004",
                "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "status": status, "qualification_terminal_complete": self.complete,
                "saved_integrity_status": "MISMATCH" if failures else ("INCOMPLETE_EVIDENCE" if unknown else "MATCH"),
                "audit_check_counts": {"PASS": sum(x["status"] == "PASS" for x in self.checks),
                                       "FAIL": failures, "INCONCLUSIVE": unknown},
                "execution_authority": "ROOT actual-job-terminal CLI assertion; no process/server probe",
                "scope": "Independent saved bytes/JSON/NPYheaders, prediction seal, saved panel truth and RAW MSE arithmetic; stdlib only; no original RNA/full-assay payload/weights/model/project imports/refits",
                "scientific_endpoint": getattr(self, "scientific_endpoint", {"status": "INCONCLUSIVE_NOT_RECOMPUTED"}),
                "final_scientific_mainline_selected": False,
                "checks": self.checks, "evidence": self.evidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actual-job-terminal", action="store_true", required=True)
    parser.add_argument("--repo", default=str(REPO))
    parser.add_argument("--plan", required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--launch-id", required=True)
    parser.add_argument("--terminal-name", default="supervisor_terminal.json")
    parser.add_argument("--invocation")
    parser.add_argument("--before-pins")
    parser.add_argument("--after-pins")
    parser.add_argument("--supervisor-events")
    parser.add_argument("--hash-bank-payloads", action="store_true")
    args = parser.parse_args()
    if (not args.actual_job_terminal or re.fullmatch("[0-9a-f]{64}", args.plan_sha256) is None
            or re.fullmatch("[0-9a-f]{32}", args.launch_id) is None
            or Path(args.terminal_name).name != args.terminal_name):
        parser.error("Exact terminal authority, card SHA256, launch_id and flat terminal filename required")
    try:
        result = Audit(args).run()
    except Exception as error:
        result = {"schema": "virtualst.image_study.saved_grouped_audit.v004",
                  "status": "INCONCLUSIVE_AUDITOR_BOUNDARY_ERROR", "error_type": type(error).__name__,
                  "message": str(error), "scientific_endpoint": "INCONCLUSIVE_NOT_RECOMPUTED"}
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    return 0 if result["status"] == "PASS_SAVED_GROUPED_AUDIT" else 2


if __name__ == "__main__":
    raise SystemExit(main())
