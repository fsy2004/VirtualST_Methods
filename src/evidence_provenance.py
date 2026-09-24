"""Resolve executed historical bytes without treating an English rewrite as a run input."""
import hashlib
import json
from pathlib import Path


ARCHIVE_MANIFEST = "archive/20260924_pre_english/manifest.json"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def project_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Evidence path is outside the project")
    return path


def resolve_historical_source(root, relative, expected_hash):
    """Return only bytes matching a receipt, either live or in the registered archive."""
    live = project_path(root, relative)
    if live.is_file() and sha256(live) == expected_hash:
        return live
    manifest = json.loads(project_path(root, ARCHIVE_MANIFEST).read_text(encoding="utf-8"))
    matches = [x for x in manifest["files"] if x["path"] == relative]
    if len(matches) != 1 or matches[0]["original_sha256"] != expected_hash:
        raise ValueError("No registered historical source for " + relative)
    item = matches[0]
    archived = project_path(root, item["original_snapshot"])
    if not archived.is_relative_to(project_path(root, "archive/20260924_pre_english")):
        raise ValueError("Historical source must be in the registered archive")
    if not archived.is_file() or sha256(archived) != expected_hash or archived.stat().st_size != item["bytes"]:
        raise ValueError("Historical source bytes changed: " + relative)
    return archived


def verify_recorded_file(root, record):
    raw = project_path(root, record["file"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["sha256"] or len(raw) != record["bytes"]:
        raise ValueError("Recorded file bytes changed: " + record["file"])
    if "characters" in record and len(raw.decode("utf-8")) != record["characters"]:
        raise ValueError("Recorded character count changed: " + record["file"])


def verify_english_rewrite_sources(root):
    manifest = json.loads(project_path(root, ARCHIVE_MANIFEST).read_text(encoding="utf-8"))
    paths = [x["path"] for x in manifest["files"]]
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate rewrite source paths")
    for item in manifest["files"]:
        verify_recorded_file(root, {"file": item["original_snapshot"],
                                   "sha256": item["original_sha256"], "bytes": item["bytes"]})
    return len(paths)
