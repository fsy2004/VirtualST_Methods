"""Administrative exact-object private GitHub synchronization; executes no science."""
import base64
import concurrent.futures
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import threading

ROOT = Path(r"C:\Users\fsy\Desktop\VirtualST_Methods")
GH = r"C:\Program Files\GitHub CLI\gh.exe"
REPO = "fsy2004/VirtualST_Methods"
import argparse
import time

PARSER = argparse.ArgumentParser(description=__doc__)
PARSER.add_argument("--target", required=True, help="Exact locally approved full commit SHA")
PARSER.add_argument("--expected-parent", required=True, help="Exact approved old remote main SHA")
PARSER.add_argument("--receipt", required=True, help="New receipt path beneath work/research_hub_20261016")
PARSER.add_argument("--expected-changes", type=int, required=True)
PARSER.add_argument("--pin-commit", help="Immutable checkpoint commit for pins; default target")
PARSER.add_argument("--expected-pins", type=int, default=47)
ARGS = PARSER.parse_args()
NEW, OLD = ARGS.target, ARGS.expected_parent
PIN_COMMIT = ARGS.pin_commit or NEW
RECEIPT = (ROOT / ARGS.receipt).resolve()
ADMIN_DIR = ROOT / "work/research_hub_20261016/d396_project_reorganization"
LOG = ADMIN_DIR / (RECEIPT.stem + "_progress.jsonl")
LOCK = threading.Lock()
FAILURES = []
START = time.monotonic()
TREE = BASE = None
STATE = {
    "schema": "virtualst.private_sync.receipt.v2", "decision": "D396",
    "branch": "main", "local_commit": NEW, "expected_remote_parent": OLD,
    "pin_commit": PIN_COMMIT, "scientific_execution": "NONE",
    "new_scientific_source_status": "UNEXECUTED",
    "local_tracking_ref_updated": False, "index_or_commit_writes": False,
    "credentials_or_private_author_identity_logged": False,
    "strategy": "Exact Git objects; GraphQL updateRefs beforeOid CAS; force=false",
    "limits": {"changed_paths": 100, "individual_blob_bytes": 1048576,
               "total_blob_bytes": 8388608, "api_attempts": 2,
               "api_timeout_seconds": 40, "deadline_seconds": 900,
               "workers": 4, "progress_rows": 400},
    "ref_update_attempted": False,
}
ALLOWED_DIRTY = {
    "coordination/research_hub_20261016/reanchor_cycle.json",
    "coordination/research_hub_20261016/thread_registry.json",
    "manifests/continuation_20261029_hub_v035.json",
}
PROGRESS_ROWS = 0


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def progress(phase, **metadata):
    global PROGRESS_ROWS
    PROGRESS_ROWS += 1
    if PROGRESS_ROWS > 400:
        raise SyncError("PROGRESS_LIMIT")
    row = {"utc": now(), "phase": phase, **metadata}
    line = json.dumps(row, ensure_ascii=True, separators=(",", ":"))
    with LOCK:
        with LOG.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(line + "\n")
        print(line, flush=True)

def git(*args):
    return subprocess.run(["git", "--no-optional-locks", *args], cwd=ROOT,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          check=True, timeout=15).stdout

class SyncError(Exception):
    pass

def require(condition, label):
    if not condition:
        raise SyncError(label)

def api(method, path, payload=None, retry=True):
    require(time.monotonic() - START < 900, "ADMIN_DEADLINE_EXCEEDED")
    command = [GH, "api", "--method", method, path,
               "-H", "Accept: application/vnd.github+json",
               "-H", "X-GitHub-Api-Version: 2022-11-28"]
    stdin = None
    if payload is not None:
        command += ["--input", "-"]
        stdin = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    for attempt in range(1, (2 if retry else 1) + 1):
        try:
            result = subprocess.run(command, input=stdin, cwd=ROOT,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    timeout=40)
        except subprocess.TimeoutExpired:
            result = None
            failure = {"endpoint": path, "method": method, "attempt": attempt, "status": "TIMEOUT_40S"}
        else:
            if result.returncode == 0:
                try:
                    response = json.loads(result.stdout)
                except (UnicodeError, json.JSONDecodeError):
                    raise SyncError("API_RETURNED_NON_JSON_" + path)
                if isinstance(response, dict) and response.get("errors"):
                    failure = {"endpoint": path, "method": method, "attempt": attempt,
                               "status": "GRAPHQL_ERRORS", "error_types": [x.get("type", "UNSPECIFIED") for x in response["errors"]]}
                else:
                    return response
            else:
                error = result.stderr.decode("utf-8", "replace")
                status = re.search(r"HTTP\s+(\d{3})", error)
                failure = {"endpoint": path, "method": method, "attempt": attempt,
                           "status": "HTTP_" + status.group(1) if status else "GH_EXIT_" + str(result.returncode)}
        with LOCK:
            FAILURES.append(failure)
        progress("temporary_api_failure", **failure)
        transient = failure["status"] in {"TIMEOUT_40S", "HTTP_500", "HTTP_502", "HTTP_503", "HTTP_504", "GH_EXIT_1"}
        if not retry or attempt == 2 or not transient:
            raise SyncError("API_FAILED_" + failure["status"] + "_" + path)
    raise SyncError("API_RETRY_EXHAUSTED")

def endpoint(suffix):
    return ("repos/" + REPO + "/" + suffix).rstrip("/")

def remote_head():
    return api("GET", endpoint("git/ref/heads/main"))["object"]["sha"]

def identity(header):
    match = re.fullmatch(rb"(.+) <([^<>]+)> (\d+) ([+-]\d{4})", header)
    require(match is not None, "LOCAL_IDENTITY_HEADER_UNREPRESENTABLE")
    name, email, epoch, offset = match.groups()
    sign = 1 if offset[:1] == b"+" else -1
    minutes = sign * (int(offset[1:3]) * 60 + int(offset[3:5]))
    date = dt.datetime.fromtimestamp(int(epoch), dt.timezone(dt.timedelta(minutes=minutes))).isoformat(timespec="seconds")
    return {"name": name.decode("utf-8"), "email": email.decode("utf-8"), "date": date}

def snapshot_dirty():
    require(not git("diff", "--cached", "--name-only"), "INDEX_NOT_EMPTY")
    changed = git("diff", "--name-only", "-z").decode().split("\0")
    changed = sorted(p for p in changed if p)
    require(set(changed).issubset(ALLOWED_DIRTY), "UNEXPECTED_TRACKED_DIRTY_PATH")
    return {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in changed}


def safe_blob(path, content):
    require(Path(path).suffix in {".md", ".json", ".jsonl", ".py"} or path == ".gitattributes", "NON_SMALL_SOURCE_EVIDENCE_PATH")
    require(len(content) <= 1048576 and b"\0" not in content, "BLOB_SIZE_OR_BINARY_REJECTED")
    content.decode("utf-8")
    # Detect literal credential formats; never expose the matching value.
    require(not re.search(rb"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----)", content), "CREDENTIAL_PATTERN_REJECTED")


def main():
    global TREE, BASE
    require(all(re.fullmatch(r"[0-9a-f]{40}", x) for x in (NEW, OLD, PIN_COMMIT)), "FULL_SHA_REQUIRED")
    require(RECEIPT.is_relative_to(ROOT / "work/research_hub_20261016") and RECEIPT.suffix == ".json", "RECEIPT_OUTSIDE_ADMIN_SCOPE")
    require(not RECEIPT.exists() and not LOG.exists(), "RECEIPT_OR_LOG_ALREADY_EXISTS")
    require(0 < ARGS.expected_changes <= 100 and ARGS.expected_pins == 47, "INVALID_SCOPE_COUNTS")
    require(git("branch", "--show-current").decode().strip() == "main", "LOCAL_BRANCH_NOT_MAIN")
    initial_dirty = snapshot_dirty()
    STATE["initial_tracked_dirty_sha256"] = initial_dirty
    STATE["initial_untracked_paths"] = git("ls-files", "--others", "--exclude-standard", "-z").decode().split("\0")[:-1]
    TREE = git("rev-parse", NEW + "^{tree}").decode().strip()
    BASE = git("rev-parse", OLD + "^{tree}").decode().strip()
    STATE.update(expected_local_tree=TREE, expected_parent_tree=BASE)
    require(git("rev-parse", "HEAD").decode().strip() == NEW, "UNEXPECTED_LOCAL_HEAD")
    raw_commit = git("cat-file", "commit", NEW)
    headers, raw_message = raw_commit.split(b"\n\n", 1)
    parsed = {}
    for line in headers.split(b"\n"):
        key, value = line.split(b" ", 1)
        require(key in {b"tree", b"parent", b"author", b"committer"}, "UNREPRESENTABLE_COMMIT_HEADER")
        require(key not in parsed, "MULTIPLE_COMMIT_HEADER_VALUES")
        parsed[key] = value
    require(parsed[b"tree"].decode() == TREE and parsed[b"parent"].decode() == OLD, "LOCAL_TREE_OR_PARENT_MISMATCH")
    author = identity(parsed[b"author"])
    committer = identity(parsed[b"committer"])
    message = raw_message.decode("utf-8")
    STATE["original_author_timezone"] = author["date"][-6:]
    STATE["original_committer_timezone"] = committer["date"][-6:]
    STATE["local_message_sha256"] = hashlib.sha256(raw_message).hexdigest()
    diff = git("diff-tree", "--raw", "--no-renames", "--abbrev=40", "-r", "-z", OLD, NEW).split(b"\0")
    changes = []
    for index in range(0, len(diff) - 1, 2):
        fields = diff[index].decode("ascii").split()
        require(len(fields) == 5 and fields[4] in {"A", "M"}, "UNEXPECTED_CHANGE_KIND")
        path = diff[index + 1].decode("utf-8")
        mode, blob = fields[1], fields[3]
        require(mode in {"100644", "100755"}, "NON_REGULAR_BLOB")
        changes.append({"path": path, "mode": mode, "type": "blob", "sha": blob})
    require(len(changes) == ARGS.expected_changes, "CHANGED_PATH_COUNT_MISMATCH")
    STATE["changed_paths"] = len(changes)
    local_bytes = {}
    for entry in changes:
        content = git("cat-file", "blob", entry["sha"])
        digest = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
        require(digest == entry["sha"], "LOCAL_RAW_BLOB_HASH_MISMATCH")
        safe_blob(entry["path"], content)
        local_bytes[entry["sha"]] = content
    require(sum(map(len, local_bytes.values())) <= 8388608, "TOTAL_BYTES_LIMIT")
    STATE["unique_upload_bytes"] = sum(map(len, local_bytes.values()))
    pins = json.loads(git("show", PIN_COMMIT + ":work/research_hub_20261016/hub035_compaction_checkpoint.json"))["active_pins"]
    require(len(pins) == ARGS.expected_pins, "CHECKPOINT_PIN_COUNT_MISMATCH")
    pin_entries = {}
    for pin in pins:
        blob = git("rev-parse", PIN_COMMIT + ":" + pin["path"]).decode().strip()
        content = git("cat-file", "blob", blob)
        safe_blob(pin["path"], content)
        require(len(content) == pin["bytes"] and hashlib.sha256(content).hexdigest() == pin["sha256"], "LOCAL_CHECKPOINT_PIN_MISMATCH")
        pin_entries[pin["path"]] = {"path": pin["path"], "sha": blob, "type": "blob", "mode": "100644"}
        local_bytes[blob] = content
    STATE["checkpoint_pins"] = len(pins)
    STATE["checkpoint_pins_in_changes"] = len(set(pin_entries) & {x["path"] for x in changes})
    STATE["checkpoint_pin_scientific_execution_implied"] = False
    progress("local_exact_objects_validated", changed_paths=len(changes), checkpoint_pins=len(pins), local_head=NEW, tree=TREE)
    user = api("GET", "user")
    require(user.get("login") == "fsy2004", "UNEXPECTED_AUTHENTICATED_OWNER")
    repository = api("GET", endpoint(""))
    require(repository.get("private") is True and repository.get("full_name") == REPO, "REPOSITORY_NOT_EXPECTED_OWNED_PRIVATE")
    STATE["private"] = True
    STATE["authenticated_owner_verified"] = True
    STATE["initial_remote_head"] = remote_head()
    require(STATE["initial_remote_head"] == OLD, "UNEXPECTED_REMOTE_HEAD_BEFORE_OBJECT_CREATION")
    require(api("GET", endpoint("git/commits/" + OLD))["tree"]["sha"] == BASE, "REMOTE_PARENT_TREE_MISMATCH")
    # Inspect the account's live GraphQL schema for a true beforeOid lease.
    schema = api("POST", "graphql", {"query": "query { __type(name: \"RefUpdate\") { inputFields { name } } }"}, retry=False)
    fields = {field["name"] for field in schema["data"]["__type"]["inputFields"]}
    require({"beforeOid", "afterOid", "force", "name"}.issubset(fields), "GRAPHQL_COMPARE_AND_SWAP_UNAVAILABLE")
    progress("remote_private_parent_and_lease_verified", remote_head=OLD, private=True)
    def upload(entry):
        blob = api("POST", endpoint("git/blobs"), {"content": base64.b64encode(local_bytes[entry["sha"]]).decode("ascii"), "encoding": "base64"})
        require(blob.get("sha") == entry["sha"], "UPLOADED_BLOB_SHA_MISMATCH")
        progress("blob_uploaded_exact", path=entry["path"], sha=entry["sha"], bytes=len(local_bytes[entry["sha"]]))
        return entry["sha"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(upload, changes))
    STATE["uploaded_blob_sha_matches"] = len(results)
    remote_tree = api("POST", endpoint("git/trees"), {"base_tree": BASE, "tree": changes})
    STATE["created_remote_tree"] = remote_tree.get("sha")
    require(remote_tree.get("sha") == TREE, "REMOTE_CREATED_TREE_SHA_MISMATCH")
    progress("tree_created_exact", tree=TREE, blob_matches=len(changes))
    created = api("POST", endpoint("git/commits"), {"message": message, "tree": TREE, "parents": [OLD], "author": author, "committer": committer})
    STATE["created_remote_commit"] = created.get("sha")
    STATE["remote_created_commit_tree"] = created.get("tree", {}).get("sha")
    if created.get("sha") != NEW:
        STATE["commit_mismatch_diagnostics"] = {
            "author_name_matches": created.get("author", {}).get("name") == author["name"],
            "author_email_matches": created.get("author", {}).get("email") == author["email"],
            "author_input_date": author["date"],
            "author_remote_date": created.get("author", {}).get("date"),
            "committer_name_matches": created.get("committer", {}).get("name") == committer["name"],
            "committer_email_matches": created.get("committer", {}).get("email") == committer["email"],
            "committer_input_date": committer["date"],
            "committer_remote_date": created.get("committer", {}).get("date"),
            "message_matches": created.get("message") == message,
            "remote_message_sha256": hashlib.sha256(created.get("message", "").encode()).hexdigest(),
            "parents_match": [p["sha"] for p in created.get("parents", [])] == [OLD],
            "tree_matches": created.get("tree", {}).get("sha") == TREE,
        }
        raise SyncError("EXACT_COMMIT_SHA_NOT_PRESERVED_MAIN_UNCHANGED")
    require(created["tree"]["sha"] == TREE, "EXACT_COMMIT_TREE_MISMATCH")
    progress("commit_created_exact", commit=NEW, tree=TREE)
    require(git("rev-parse", "HEAD").decode().strip() == NEW, "LOCAL_HEAD_CHANGED_BEFORE_REF_UPDATE")
    require(snapshot_dirty() == initial_dirty, "TRACKED_DIRTY_CHANGED_BEFORE_CAS")
    before_update = remote_head()
    STATE["remote_head_immediately_before_update"] = before_update
    require(before_update == OLD, "UNEXPECTED_REMOTE_HEAD_IMMEDIATELY_BEFORE_REF_UPDATE")
    mutation = "mutation($repositoryId:ID!,$updates:[RefUpdate!]!){updateRefs(input:{repositoryId:$repositoryId,refUpdates:$updates}){clientMutationId}}"
    STATE["ref_update_attempted"] = True
    api("POST", "graphql", {"query": mutation, "variables": {"repositoryId": repository["node_id"], "updates": [{"name": "refs/heads/main", "beforeOid": OLD, "afterOid": NEW, "force": False}]}}, retry=False)
    STATE["ref_update_strategy"] = "GraphQL updateRefs beforeOid lease; force=false"
    progress("main_compare_and_swap_completed", old=OLD, new=NEW, force=False)
    require(remote_head() == NEW, "REMOTE_HEAD_NOT_EXACT_AFTER_UPDATE")
    exact_commit = api("GET", endpoint("git/commits/" + NEW))
    require(exact_commit["sha"] == NEW and exact_commit["tree"]["sha"] == TREE, "REMOTE_FINAL_COMMIT_OR_TREE_MISMATCH")
    remote_entries = api("GET", endpoint("git/trees/" + TREE + "?recursive=1"))
    require(not remote_entries.get("truncated", False), "REMOTE_TREE_TRUNCATED")
    remote_paths = {entry["path"]: entry for entry in remote_entries["tree"]}
    for entry in changes:
        actual = remote_paths.get(entry["path"], {})
        require(all(actual.get(k) == entry[k] for k in ("sha", "mode", "type")), "REMOTE_TREE_ENTRY_MISMATCH")
    def recover(entry):
        payload = api("GET", endpoint("git/blobs/" + entry["sha"]))
        require(payload.get("encoding") == "base64", "REMOTE_BLOB_ENCODING_UNEXPECTED")
        data = base64.b64decode(payload["content"])
        require(data == local_bytes[entry["sha"]], "REMOTE_RECOVERED_BLOB_BYTES_MISMATCH")
        return entry["path"], {"path": entry["path"], "blob": entry["sha"], "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "status": "EXACT_RAW_BYTE_MATCH"}
    verification_entries = {entry["sha"]: entry for entry in changes}
    verification_entries.update({entry["sha"]: entry for entry in pin_entries.values()})
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        recovered_rows = list(pool.map(recover, verification_entries.values()))
    recovered_by_blob = {row["blob"]: row for _, row in recovered_rows}
    pin_tree_sha = git("rev-parse", PIN_COMMIT + "^{tree}").decode().strip()
    if pin_tree_sha == TREE:
        pin_remote_paths = remote_paths
    else:
        pin_remote_tree = api("GET", endpoint("git/trees/" + pin_tree_sha + "?recursive=1"))
        require(not pin_remote_tree.get("truncated", False), "REMOTE_PIN_TREE_TRUNCATED")
        pin_remote_paths = {e["path"]: e for e in pin_remote_tree["tree"]}
    verified_pins = []
    for pin in pins:
        entry = pin_entries[pin["path"]]
        require(pin_remote_paths.get(pin["path"], {}).get("sha") == entry["sha"], "REMOTE_CHECKPOINT_TREE_PIN_MISMATCH")
        actual = recovered_by_blob[entry["sha"]]
        require(actual["sha256"] == pin["sha256"] and actual["bytes"] == pin["bytes"], "REMOTE_CHECKPOINT_PIN_MISMATCH")
        verified_pins.append({"path": pin["path"], "blob": entry["sha"], "sha256": actual["sha256"], "bytes": actual["bytes"], "status": "EXACT_BYTE_MATCH_NO_EXECUTION_CLAIM"})
    final_repo = api("GET", endpoint(""))
    final_head = remote_head()
    require(final_repo.get("private") is True and final_head == NEW, "FINAL_PRIVATE_OR_MAIN_MISMATCH")
    require(git("rev-parse", "HEAD").decode().strip() == NEW, "LOCAL_HEAD_CHANGED")
    require(snapshot_dirty() == initial_dirty, "TRACKED_DIRTY_CHANGED")
    STATE.update({"status": "COMPLETE_VERIFIED", "remote_head": final_head, "remote_commit_tree": exact_commit["tree"]["sha"],
                  "private": True, "recovered_unique_blob_matches": len(recovered_by_blob), "recovered_blob_results": list(recovered_by_blob.values()),
                  "verified_checkpoint_pin_matches": len(verified_pins), "checkpoint_pin_results": verified_pins,
                  "local_head_unchanged": True, "tracked_dirty_preserved": True,
                  "local_tracking_ref_updated": False})

if __name__ == "__main__":
    # Reject invalid/reused destinations before entering any failure writer.
    if (not RECEIPT.is_relative_to(ROOT / "work/research_hub_20261016")
            or RECEIPT.suffix != ".json" or RECEIPT.exists() or LOG.exists()):
        print("INVALID_OR_EXISTING_ADMIN_OUTPUT_DESTINATION", flush=True)
        raise SystemExit(2)
    try:
        main()
    except Exception as error:
        STATE["status"] = "BLOCKED_EXACT_SYNC_NOT_COMPLETE"
        # Exception text from subprocess may contain commands; emit only safe own error labels.
        STATE["failure"] = str(error) if isinstance(error, SyncError) else type(error).__name__
        if not STATE["ref_update_attempted"]:
            try:
                STATE["remote_head_after_stopping"] = remote_head()
                STATE["main_unchanged"] = STATE["remote_head_after_stopping"] == OLD
            except Exception:
                STATE["main_unchanged"] = "NOT_REVERIFIED"
        progress("sync_stopped", status=STATE["status"], reason=STATE["failure"], ref_update_attempted=STATE["ref_update_attempted"])
    finally:
        STATE["api_temporary_failures"] = FAILURES
        STATE["completed_utc"] = now()
        require(RECEIPT.is_relative_to(ROOT / "work/research_hub_20261016") and RECEIPT.suffix == ".json", "INVALID_RECEIPT_PATH")
        RECEIPT.write_text(json.dumps(STATE, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
        progress("receipt_saved", path=str(RECEIPT.relative_to(ROOT)), status=STATE["status"])
    raise SystemExit(0 if STATE.get("status") == "COMPLETE_VERIFIED" else 1)
