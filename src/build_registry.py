"""Identifier-only deduplication; no fuzzy title or method-name family merging.

Input observations remain in literature/extractions. Different identifiers with
matching titles are only flagged for manual lineage review, never auto-merged.
"""
from collections import Counter, defaultdict
import argparse
from datetime import date
import hashlib
import html
import json
from pathlib import Path
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
FIELDS = "authors year identifiers versions reading_depth task input output training_extra inference_extra data patient_split pretraining_overlap preprocessing metrics_unit fairness code weights license independent_reproduction author_claims evidence limitations unknowns sources".split()


def doi(value):
    value = str(value or "").strip().lower()
    value = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", value)
    return value if re.match(r"^10\.\d{4,9}/\S+$", value) else None


def arxiv(value):
    match = re.search(r"(?:arxiv[:./]|^)(\d{4}\.\d{4,5})(?:v\d+)?(?:$|[?#])", str(value or ""), re.I)
    return match.group(1) if match else None


def norm_title(value):
    return re.sub(r"[^\w]+", "", unicodedata.normalize("NFKC", html.unescape(str(value or ""))).casefold())


def identifiers(row):
    tokens = set()
    values = dict(row.get("identifiers", {})) if isinstance(row.get("identifiers"), dict) else {}
    for key in ("doi", "pmid", "pmcid", "arxiv_url", "openalex_id"):
        if row.get(key):
            values[key] = row[key]
    for key, value in values.items():
        if any(word in key.lower() for word in ("possible", "candidate", "unconfirmed")):
            continue
        if value in (None, "", "unknown", "not_audited"):
            continue
        items = value if isinstance(value, list) else [value]
        for item in items:
            d = doi(item)
            a = arxiv(item)
            if d:
                tokens.add("doi:" + d)
            if a:
                tokens.add("arxiv:" + a)
            if not d and not a:
                tokens.add(key.lower() + ":" + str(item).strip().lower())
    # Explicit version locators are evidence of a manually recorded family.
    for version in row.get("versions", []):
        if not isinstance(version, dict):
            continue
        if any(word in str(version.get("status", "")).lower() for word in ("possible", "candidate", "unconfirmed")):
            continue
        for value in (version.get("id"), version.get("url")):
            d, a = doi(value), arxiv(value)
            if d:
                tokens.add("doi:" + d)
            if a:
                tokens.add("arxiv:" + a)
    return tokens


def groups(rows):
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(rows):
        for token in identifiers(row):
            if token in seen:
                left, right = find(i), find(seen[token])
                parent[max(left, right)] = min(left, right)
            else:
                seen[token] = i
    result = defaultdict(list)
    for i, row in enumerate(rows):
        result[find(i)].append(row)
    return list(result.values())


def unique(values):
    result, seen = [], set()
    for value in values:
        key = json.dumps(value, ensure_ascii=False, sort_keys=True)
        if key not in seen:
            seen.add(key)
            result.append(value)
    return result


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def validate_screen_binding(observation, queue_record):
    """Reject reused sequential IDs instead of silently attaching a past decision."""
    if observation["record_id"] != queue_record["record_id"]:
        raise ValueError("Screening record ID mismatch")
    recorded_ids = set(observation.get("screened_identifiers", []))
    current_ids = set(queue_record["identifiers"])
    if recorded_ids:
        matches = recorded_ids.issubset(current_ids)
    else:
        recorded_titles = {norm_title(t) for t in observation.get("screened_titles", [])} - {""}
        current_titles = {norm_title(t) for t in queue_record["titles"]} - {""}
        matches = bool(recorded_titles & current_titles)
    if not matches:
        raise ValueError("Screening identity changed; explicit review/migration required: " + observation["record_id"])


def main(as_of=None):
    # Rebuilding preserves the recorded search cutoff; advance it explicitly.
    if as_of is None:
        as_of = json.loads((ROOT / "manifests/literature_build.json").read_text(encoding="utf-8"))["cutoff"]
    as_of = date.fromisoformat(as_of).isoformat()
    records, inputs = [], []
    for path in sorted((ROOT / "literature/extractions").glob("*.json")):
        raw = path.read_bytes()
        rows = json.loads(raw.decode("utf-8-sig"))
        inputs.append({"path": path.relative_to(ROOT).as_posix(), "sha256": hashlib.sha256(raw).hexdigest(), "records": len(rows)})
        for row in rows:
            row["extraction_source"] = path.relative_to(ROOT).as_posix()
            records.append(row)
    if not records:
        raise ValueError("No extraction inputs; import reviewed work files first")
    studies = []
    for grouped in groups(records):
        primary = dict(grouped[0])
        for field in FIELDS:
            primary.setdefault(field, "not_audited")
        primary["registry_status"] = "registered_not_independently_reproduced"
        primary["all_identifiers"] = sorted(set().union(*(identifiers(x) for x in grouped)))
        primary["extraction_ids"] = [x["study_id"] for x in grouped]
        primary["extraction_observations"] = grouped
        for field in ("versions", "sources"):
            primary[field] = unique([v for x in grouped for v in x.get(field, []) if isinstance(x.get(field), list)])
        primary["field_disagreements"] = [f for f in FIELDS if len(unique([x.get(f, "not_audited") for x in grouped])) > 1]
        primary["evidence_status"] = "audit_depth_varies_see_observations"
        if any("future" in str(v.get("status", "")) for v in primary["versions"] if isinstance(v, dict)):
            primary["temporal_status"] = "date_conflict_not_counted_as_confirmed_by_cutoff_publication"
        else:
            primary["temporal_status"] = "as_recorded_version_audit_incomplete"
        studies.append(primary)
    title_groups = defaultdict(list)
    for row in studies:
        title_groups[norm_title(row["title"])].append(row["study_id"])
    for row in studies:
        row["possible_same_title_studies"] = [s for s in title_groups[norm_title(row["title"])] if s != row["study_id"]]
    write_jsonl(ROOT / "literature/studies.jsonl", studies)

    observations = [json.loads(s) for s in (ROOT / "literature/metadata_candidates.jsonl").read_text(encoding="utf-8").splitlines()]
    queue = []
    for index, grouped in enumerate(groups(observations), 1):
        ids = sorted(set().union(*(identifiers(x) for x in grouped)))
        titles = unique([html.unescape(x["title"]) for x in grouped if x.get("title")])
        matches = [s["study_id"] for s in studies if set(ids) & set(s["all_identifiers"])]
        queue.append({"record_id": f"META{index:04d}", "identifiers": ids, "titles": titles, "query_ids": unique([x["query_id"] for x in grouped]), "observation_count": len(grouped), "screening_status": "linked_to_curated_record" if matches else "pending", "curated_study_ids": matches, "purpose": "endpoint_probe_only" if all(x["query_id"] == "API-BR-PROBE" for x in grouped) else "discovery", "dates": unique([x.get("date", x.get("date_parts", "unknown")) for x in grouped])})
    screen_path = ROOT / "literature/title_screening.jsonl"
    screens = [json.loads(l) for l in screen_path.read_text(encoding="utf-8").splitlines()] if screen_path.exists() else []
    screening_by_id = defaultdict(list)
    queue_by_id = {q["record_id"]: q for q in queue}
    for observation in screens:
        if observation["record_id"] not in queue_by_id:
            raise ValueError("Unknown screening ID: " + observation["record_id"])
        validate_screen_binding(observation, queue_by_id[observation["record_id"]])
        screening_by_id[observation["record_id"]].append(observation)
    for q in queue:
        q["title_screening"] = screening_by_id.get(q["record_id"], [])
    write_jsonl(ROOT / "literature/screening_queue.jsonl", queue)
    report = {"date": as_of, "cutoff": as_of, "status": "initial_open_not_saturated", "curated_extraction_observations": len(records), "curated_study_groups": len(studies), "curated_records_with_2026_year": sum(str(s["year"]) == "2026" for s in studies), "temporal_conflicts": [s["study_id"] for s in studies if "conflict" in s["temporal_status"]], "duplicate_extraction_groups": [s["extraction_ids"] for s in studies if len(s["extraction_ids"]) > 1], "metadata_observations": len(observations), "metadata_unique_identifier_groups": len(queue), "metadata_duplicate_observations_collapsed": len(observations) - len(queue), "metadata_queue_linked_to_curated": sum(bool(x["curated_study_ids"]) for x in queue), "metadata_queue_pending": sum(x["screening_status"] == "pending" for x in queue), "endpoint_probe_only_groups": sum(x["purpose"] == "endpoint_probe_only" for x in queue), "dedup_rule": "Exact shared identifiers; explicit recorded version links. No title-only merge. Study-family verification incomplete.", "inputs": inputs}
    (ROOT / "manifests/literature_build.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    screen_report = {"date": "2026-09-18", "scope": "provisional single-screener title triage; not final eligibility or full-text exclusion", "observations": len(screens), "unique_metadata_records_screened": len(screening_by_id), "decision_counts": dict(Counter(s["decision"] for s in screens)), "pending_discovery_title_screen": sum(q["purpose"] == "discovery" and q["screening_status"] == "pending" and not q["title_screening"] for q in queue), "screened_already_linked_to_curated": sum(bool(q["title_screening"]) and q["screening_status"] == "linked_to_curated_record" for q in queue)}
    (ROOT / "manifests/screening_build.json").write_text(json.dumps(screen_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "inputs"}, ensure_ascii=False, indent=2))
    print(json.dumps(screen_report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", help="Reviewed search cutoff YYYY-MM-DD; omitted preserves the existing manifest cutoff")
    main(parser.parse_args().as_of)
