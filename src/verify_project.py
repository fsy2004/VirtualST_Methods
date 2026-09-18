"""Validate research bookkeeping; does not validate an algorithm or science."""
from collections import Counter
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
from build_registry import validate_screen_binding

ROOT = Path(__file__).resolve().parents[1]


def main():
    errors, checks = [], {}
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
    checks["work_bytes"] = sum(p.stat().st_size for p in (ROOT / "work").rglob("*") if p.is_file())
    if checks["work_bytes"] > 250 * 1024 * 1024:
        errors.append("Current work cache exceeded 250 MiB cap")
    # Check authored/tracked-candidate content, not raw third-party responses.
    secret_pattern = re.compile(r"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----)")
    for folder in ("literature", "protocols", "manifests", "src", "tests", "outputs"):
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
