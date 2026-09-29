"""Validate research bookkeeping; does not validate an algorithm or science."""
from collections import Counter
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
from build_registry import validate_screen_binding
from evidence_provenance import (resolve_historical_source, verify_recorded_file,
                                 verify_english_rewrite_sources)

ROOT = Path(__file__).resolve().parents[1]


def main():
    errors, checks = [], {}
    prompt_manifest = json.loads((ROOT / "manifests/research_prompt.json").read_text(encoding="utf-8"))
    try:
        if prompt_manifest["schema_version"] >= 2:
            verify_recorded_file(ROOT, prompt_manifest["original_source"])
            verify_recorded_file(ROOT, prompt_manifest["active_english"])
            checks["active_english_research_prompt_hash_checked"] = True
            checks["english_rewrite_original_snapshots_checked"] = verify_english_rewrite_sources(ROOT)
        else:
            verify_recorded_file(ROOT, prompt_manifest)
    except (OSError, ValueError, KeyError) as exc:
        errors.append("Research mandate provenance: " + str(exc))
    checks["original_research_prompt_hash_checked"] = True
    manifest = json.loads((ROOT / "manifests/legacy_freeze.json").read_text(encoding="utf-8-sig"))
    old_root = Path(manifest["source_root"])
    checked = 0
    for item in manifest["files"]:
        path = old_root / item["relative_path"]
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            errors.append("Legacy file changed/missing: " + item["relative_path"])
        checked += 1
    checks["legacy_files_hash_checked"] = checked
    old_freeze = json.loads((old_root / "RESEARCH_FREEZE_20260918.json").read_text(encoding="utf-8-sig"))
    for name, expected in old_freeze["original_artifact_sha256"].items():
        if hashlib.sha256((old_root / name).read_bytes()).hexdigest() != expected:
            errors.append("Old freeze mismatch: " + name)
    checks["historical_artifact_hashes_checked"] = len(old_freeze["original_artifact_sha256"])

    ids, query_ids = [], []
    rows = [json.loads(l) for l in (ROOT / "literature/studies.jsonl").read_text(encoding="utf-8").splitlines()]
    required = "study_id title authors year identifiers versions reading_depth task input output training_extra inference_extra data patient_split pretraining_overlap preprocessing metrics_unit fairness code weights license independent_reproduction author_claims evidence limitations unknowns sources".split()
    for row in rows:
        ids.append(row["study_id"])
        for field in required:
            if field not in row:
                errors.append(f"Missing {field}: {row['study_id']}")
        if not row["sources"]:
            errors.append("No source: " + row["study_id"])
    if len(ids) != len(set(ids)):
        errors.append("Duplicate curated study_id")
    checks["curated_study_records_schema_checked"] = len(rows)
    queue = {q["record_id"]: q for q in (json.loads(l) for l in (ROOT / "literature/screening_queue.jsonl").read_text(encoding="utf-8").splitlines())}
    screens = [json.loads(l) for l in (ROOT / "literature/title_screening.jsonl").read_text(encoding="utf-8").splitlines()]
    screen_ids = []
    for observation in screens:
        screen_ids.append(observation["record_id"])
        try:
            validate_screen_binding(observation, queue[observation["record_id"]])
        except (ValueError, KeyError) as exc:
            errors.append(str(exc))
        if observation.get("decision") not in {"include_for_fulltext", "context_review", "exclude_out_of_scope", "uncertain"}:
            errors.append("Invalid title decision: " + observation["record_id"])
        if observation.get("screening_depth") != "title_only" or observation.get("status") != "provisional_title_triage_not_final_eligibility":
            errors.append("Incorrect title evidence boundary: " + observation["record_id"])
        if not observation.get("reason"):
            errors.append("Missing title decision reason: " + observation["record_id"])
    if len(screen_ids) != len(set(screen_ids)):
        errors.append("Duplicate initial title-screen record; adjudications must be separate observations")
    checks["title_screen_identity_and_scope_checked"] = len(screens)
    citation_path = ROOT / "literature/citation_screen_b03.jsonl"
    if citation_path.exists():
        citation_rows = [json.loads(l) for l in citation_path.read_text(encoding="utf-8").splitlines()]
        snapshot_bytes = (ROOT / "work/metadata/API-EPMC-FWD.json").read_bytes()
        snapshot_hash = hashlib.sha256(snapshot_bytes).hexdigest()
        snapshot = json.loads(snapshot_bytes)["citationList"]["citation"]
        original = {r["source"] + "/" + r["id"]: r for r in snapshot}
        observed_keys = [r["source_key"] for r in citation_rows]
        if len(observed_keys) != len(set(observed_keys)) or set(observed_keys) != set(original):
            errors.append("Citation snapshot record set changed/duplicated")
        for r in citation_rows:
            source = original.get(r["source_key"])
            if source != r["source_record"] or r["source_snapshot_sha256"] != snapshot_hash:
                errors.append("Citation source binding changed: " + r["source_key"])
            canonical = json.dumps(source, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
            if hashlib.sha256(canonical).hexdigest() != r["source_record_sha256"]:
                errors.append("Citation source record hash changed: " + r["source_key"])
            if source and source["title"] != r["source_title_immutable"]:
                errors.append("Citation source title changed: " + r["source_key"])
        checks["forward_citation_snapshot_bindings_checked"] = len(citation_rows)
    acquisition_path = ROOT / "manifests/her2st_b1_acquisition.json"
    if acquisition_path.exists():
        from audit_data_contract import verify_file
        acquisition = json.loads(acquisition_path.read_text(encoding="utf-8"))
        receipts = ROOT / "experiments/B03_G0_B1"
        result = json.loads((receipts / "contract_result.json").read_text(encoding="utf-8"))
        run = json.loads((receipts / "run_receipt.json").read_text(encoding="utf-8"))
        if result["manifest_sha256"] != hashlib.sha256(acquisition_path.read_bytes()).hexdigest():
            errors.append("G0 acquisition manifest changed after run")
        try:
            historical_protocol = resolve_historical_source(ROOT,
                "experiments/B03_G0_B1/registered_protocol.md", run["protocol_sha256"])
            checks["g0_executed_protocol_source"] = historical_protocol.relative_to(ROOT).as_posix()
        except (OSError, ValueError, KeyError) as exc:
            errors.append("G0 registered protocol snapshot mismatch: " + str(exc))
        if run["code_sha256"] != hashlib.sha256((ROOT / "src/audit_data_contract.py").read_bytes()).hexdigest():
            errors.append("G0 executed code differs; preserve source snapshot before further changes")
        for item in acquisition["files"]:
            try:
                verified = verify_file(item["local_path"], expected_bytes=item["declared_bytes"], expected_git_blob=item["git_blob_sha1"])
                if verified != result["files"][item["role"]]:
                    errors.append("G0 source receipt mismatch: " + item["role"])
            except (ValueError, OSError) as exc:
                errors.append("G0 source verification: " + str(exc))
        checks["g0_original_files_hash_checked"] = len(acquisition["files"])
        checks["g0_structural_status"] = result["status"]
    for path in sorted((ROOT / "literature").glob("search_*.jsonl")):
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            row = json.loads(line)
            key = row.get("query_id", row.get("search_id"))
            if not key:
                errors.append("Missing query_id: " + path.name)
            query_ids.append(key)
            cache = row.get("cache")
            if cache and row.get("response_sha256"):
                if hashlib.sha256((ROOT / cache).read_bytes()).hexdigest() != row["response_sha256"]:
                    errors.append("Response cache mismatch: " + str(key))
    duplicate_queries = [k for k, n in Counter(query_ids).items() if n > 1]
    if duplicate_queries:
        errors.append("Duplicate query IDs: " + str(duplicate_queries))
    checks["search_log_records_checked"] = len(query_ids)
    # Historical finite-card cache ceiling applies to its original work area.
    # D085 separately authorizes the source-documented 2026 paper downloads.
    research_cache = ROOT / "work/research_20260929"
    checks["work_research_20260929_bytes"] = sum(
        p.stat().st_size for p in research_cache.rglob("*") if p.is_file()
    )
    checks["work_other_bytes"] = sum(
        p.stat().st_size for p in (ROOT / "work").rglob("*")
        if p.is_file() and research_cache not in p.parents
    )
    checks["work_bytes"] = checks["work_other_bytes"] + checks["work_research_20260929_bytes"]
    if checks["work_other_bytes"] > 250 * 1024 * 1024:
        errors.append("Historical work cache exceeded 250 MiB cap")
    # Check authored/tracked-candidate content, not raw third-party responses.
    secret_pattern = re.compile(r"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----)")
    for folder in ("literature", "protocols", "manifests", "src", "tests", "outputs", "experiments"):
        for path in (ROOT / folder).rglob("*"):
            if path.is_file() and path.suffix in {".md", ".json", ".jsonl", ".py", ".tsv"}:
                if secret_pattern.search(path.read_text(encoding="utf-8-sig")):
                    errors.append("Potential secret: " + str(path.relative_to(ROOT)))
    checks["scope"] = "bookkeeping, provenance and preservation only; no scientific performance validation"
    result = {"checked_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "passed": not errors, "checks": checks, "errors": errors}
    (ROOT / "outputs/verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
