"""D053: bounded, directory-only ZIP Range inspection of two registered Zenodo files.

Run only after reviewing this source. The program never requests member payloads,
extracts files, retries failed requests, or scans backwards for a commented EOCD.
Each redirect is a separate HTTP attempt. Partial evidence remains in a journal.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import sys
import time
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
REGISTRATION = HERE / "registration.json"
RELEASE = ROOT / "experiments/N3_UTOPIA_FEASIBILITY/release_audit.json"
STARTED = HERE / "run01_receipt.json"
JOURNAL = HERE / "run01_requests.jsonl"
RESULT = HERE / "run01_directory.json"
WORK_DIR = ROOT / "work/n3_archive_directory"
ALLOWED = {"N1": (15164978, "BS06-9313-1_Normal.zip"),
           "N2": (15164947, "AMS-47004.zip")}
REDIRECT_HOSTS = {"zenodo.org", "zenodo-prod-files.s3.cern.ch"}
CONTENT_RANGE = re.compile(r"bytes (0|[1-9][0-9]*)-(0|[1-9][0-9]*)/(0|[1-9][0-9]*)\Z")


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_exclusive(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def journal_event(stream, value: dict) -> None:
    stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def validate_inputs() -> tuple[dict, list[dict]]:
    registration = json.loads(REGISTRATION.read_text(encoding="utf-8"))
    release = json.loads(RELEASE.read_text(encoding="utf-8"))
    if registration.get("decision") != "D053" or registration.get("status") != "registered_unstarted":
        raise ValueError("D053 registration is not unstarted")
    if registration.get("limits") != {"http_attempts": 6, "total_body_bytes": 2097152,
                                       "active_seconds": 900}:
        raise ValueError("D053 limits changed")
    if registration["source_sha256"]["experiments/N3_UTOPIA_FEASIBILITY/release_audit.json"] != sha256_file(RELEASE):
        raise ValueError("registered release audit hash differs")
    if release.get("decision") != "D052" or len(release.get("records", [])) != 2:
        raise ValueError("unexpected release audit")
    archives = []
    for record in release["records"]:
        role = record["role"]
        if role not in ALLOWED or record["record_id"] != ALLOWED[role][0]:
            raise ValueError("unexpected release record")
        files = [item for item in record["files"] if item["name"] == ALLOWED[role][1]]
        if len(files) != 1 or not isinstance(files[0]["bytes"], int) or files[0]["bytes"] < 98:
            raise ValueError("missing registered ZIP or invalid listed size")
        url = files[0]["content_url"]
        parsed = urlsplit(url)
        expected_path = f"/api/records/{record['record_id']}/files/{files[0]['name']}/content"
        if (parsed.scheme != "https" or parsed.hostname != "zenodo.org"
                or parsed.username or parsed.password
                or parsed.path != expected_path or parsed.query or parsed.fragment):
            raise ValueError("unexpected source URL")
        archives.append({"role": role, "name": files[0]["name"],
                         "bytes": files[0]["bytes"], "url": url})
    if {item["role"] for item in archives} != set(ALLOWED):
        raise ValueError("registered roles are not exactly N1 and N2")
    return registration, sorted(archives, key=lambda item: item["role"])


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        return None


class StopInspection(Exception):
    pass


class RangeClient:
    def __init__(self, journal, started_monotonic: float):
        self.journal = journal
        self.started_monotonic = started_monotonic
        self.attempts = 0
        self.body_bytes = 0
        self.opener = build_opener(NoRedirect)
        self.redirect_cache: dict[str, str] = {}

    def remaining_time(self) -> float:
        return 900 - (time.monotonic() - self.started_monotonic)

    def get(self, archive: dict, start: int, end: int, purpose: str) -> bytes:
        expected = end - start + 1
        if start < 0 or end >= archive["bytes"] or expected <= 0:
            raise StopInspection("requested bytes outside registered archive")
        if expected > 2097152 - self.body_bytes:
            raise StopInspection("response-body budget insufficient for directory structure")
        url = self.redirect_cache.get(archive["role"], archive["url"])
        while True:
            if self.attempts >= 6:
                raise StopInspection("six HTTP attempts exhausted")
            remaining = self.remaining_time()
            if remaining <= 0:
                raise StopInspection("900 active seconds exhausted")
            parsed = urlsplit(url)
            if parsed.scheme != "https" or parsed.hostname not in REDIRECT_HOSTS:
                raise StopInspection("redirect target is outside registered HTTPS source hosts")
            self.attempts += 1
            attempt = self.attempts
            range_value = f"bytes={start}-{end}"
            journal_event(self.journal, {"event": "request_start", "utc": now_utc(),
                "attempt": attempt, "role": archive["role"], "purpose": purpose,
                "host": parsed.hostname, "range": range_value,
                "request_headers": {"Range": range_value, "Accept-Encoding": "identity"}})
            request = Request(url, headers={"Range": range_value,
                                            "Accept-Encoding": "identity",
                                            "User-Agent": "VirtualST-D053-directory-only/1"}, method="GET")
            response = None
            status = None
            headers = {}
            read_hash = hashlib.sha256()
            consumed = 0
            body_path = None
            body_stream = None
            next_url = None
            error = None
            try:
                try:
                    response = self.opener.open(request, timeout=max(0.001, min(30.0, remaining)))
                except HTTPError as exc:
                    response = exc
                status = response.getcode()
                for key in ("Content-Range", "Content-Length", "Content-Encoding"):
                    value = response.headers.get(key)
                    if value is not None:
                        headers[key] = value
                if status in (301, 302, 303, 307, 308):
                    location = response.headers.get("Location")
                    if not location:
                        raise StopInspection("redirect without Location")
                    next_url = urljoin(url, location)
                    target = urlsplit(next_url)
                    if (target.scheme != "https" or target.hostname not in REDIRECT_HOSTS
                            or target.username or target.password):
                        raise StopInspection("untrusted redirect target")
                elif status != 206:
                    raise StopInspection(f"Range rejected with HTTP {status}; body unread")
                else:
                    match = CONTENT_RANGE.fullmatch(headers.get("Content-Range", ""))
                    if not match or tuple(map(int, match.groups())) != (start, end, archive["bytes"]):
                        raise StopInspection("invalid Content-Range or publisher total changed")
                    if headers.get("Content-Encoding", "identity").lower() != "identity":
                        raise StopInspection("nonidentity Content-Encoding")
                    if headers.get("Content-Length") != str(expected):
                        raise StopInspection("Content-Length missing or inconsistent")
                    body_path = WORK_DIR / f"attempt_{attempt:03d}.bin"
                    body_stream = body_path.open("xb")
                    parts = []
                    while consumed < expected:
                        if self.remaining_time() <= 0:
                            raise StopInspection("900 active seconds exhausted during body read")
                        block = response.read(min(65536, expected - consumed))
                        if not block:
                            raise StopInspection("truncated 206 body")
                        consumed += len(block)
                        self.body_bytes += len(block)
                        read_hash.update(block)
                        body_stream.write(block)
                        body_stream.flush()
                        os.fsync(body_stream.fileno())
                        parts.append(block)
                    if self.body_bytes > 2097152:
                        raise StopInspection("response-body budget exceeded")
                    self.redirect_cache[archive["role"]] = url
                    return b"".join(parts)
            except (StopInspection, URLError, OSError) as exc:
                error = str(exc) if isinstance(exc, StopInspection) else type(exc).__name__
                raise StopInspection(error) from None
            finally:
                if body_stream is not None:
                    body_stream.close()
                if response is not None:
                    response.close()
                journal_event(self.journal, {"event": "request_end", "utc": now_utc(),
                    "attempt": attempt, "status": status, "response_headers": headers,
                    "body_bytes": consumed, "body_sha256": read_hash.hexdigest(),
                    "body_path": str(body_path.relative_to(ROOT)).replace("\\", "/") if body_path else None,
                    "redirect_host": urlsplit(next_url).hostname if next_url else None,
                    "error": error})
            # The redirect response body was deliberately left unread.
            url = next_url


def parse_eocd(tail: bytes, total: int) -> dict:
    if len(tail) != 22 or tail[:4] != b"PK\x05\x06":
        raise StopInspection("final 22 bytes have no comment-free EOCD; archive opaque")
    signature, disk, cd_disk, disk_entries, entries, cd_size, cd_offset, comment = struct.unpack("<IHHHHIIH", tail)
    if signature != 0x06054B50 or comment != 0:
        raise StopInspection("EOCD comment or signature unsupported; archive opaque")
    if disk or cd_disk or (disk_entries != entries and disk_entries != 0xFFFF):
        raise StopInspection("multidisk or inconsistent EOCD")
    needs_zip64 = (disk_entries == 0xFFFF or entries == 0xFFFF
                   or cd_size == 0xFFFFFFFF or cd_offset == 0xFFFFFFFF)
    if not needs_zip64 and cd_offset + cd_size != total - 22:
        raise StopInspection("EOCD central-directory location inconsistent")
    return {"entries": entries, "cd_size": cd_size, "cd_offset": cd_offset,
            "zip64": needs_zip64}


def parse_zip64_tail(data: bytes, start: int, eocd: dict) -> dict:
    if len(data) != 76:
        raise StopInspection("ZIP64 tail length inconsistent")
    locator_sig, locator_disk, record_offset, total_disks = struct.unpack_from("<IIQI", data, 56)
    if locator_sig != 0x07064B50 or locator_disk != 0 or total_disks != 1:
        raise StopInspection("ZIP64 locator absent or multidisk")
    if record_offset != start:
        raise StopInspection("ZIP64 record is not the fixed 56 bytes preceding locator")
    (signature, record_size, made, needed, disk, cd_disk, disk_entries,
     entries, cd_size, cd_offset) = struct.unpack_from("<IQHHIIQQQQ", data)
    if signature != 0x06064B50 or record_size != 44 or disk or cd_disk or disk_entries != entries:
        raise StopInspection("ZIP64 EOCD fixed record invalid or multidisk")
    for key, sentinel in (("entries", 0xFFFF), ("cd_size", 0xFFFFFFFF),
                          ("cd_offset", 0xFFFFFFFF)):
        if eocd[key] != sentinel and eocd[key] != {"entries": entries,
            "cd_size": cd_size, "cd_offset": cd_offset}[key]:
            raise StopInspection("EOCD and ZIP64 record disagree")
    if cd_offset + cd_size != start:
        raise StopInspection("ZIP64 central-directory location inconsistent")
    return {"entries": entries, "cd_size": cd_size, "cd_offset": cd_offset,
            "zip64": True}


def parse_central(data: bytes, expected_entries: int, cd_offset: int) -> list[dict]:
    entries = []
    pos = 0
    while pos < len(data):
        if len(data) - pos < 46:
            raise StopInspection("truncated central-directory header")
        fields = struct.unpack_from("<IHHHHHHIIIHHHHHII", data, pos)
        (sig, made, needed, flags, method, modtime, moddate, crc, csize, usize,
         name_len, extra_len, comment_len, disk_start, internal, external,
         local_offset) = fields
        if sig != 0x02014B50:
            raise StopInspection("unexpected central-directory record")
        if flags & (0x0001 | 0x0040 | 0x2000):
            raise StopInspection("encrypted archive member or directory")
        end = pos + 46 + name_len + extra_len + comment_len
        if not name_len or end > len(data):
            raise StopInspection("central-directory entry bounds invalid")
        raw_name = data[pos + 46:pos + 46 + name_len]
        extra = data[pos + 46 + name_len:pos + 46 + name_len + extra_len]
        try:
            name = raw_name.decode("utf-8" if flags & 0x0800 else "cp437", errors="strict")
        except UnicodeDecodeError:
            raise StopInspection("invalid UTF-8 central filename") from None
        zip64_fields = []
        cursor = 0
        while cursor < len(extra):
            if len(extra) - cursor < 4:
                raise StopInspection("truncated central extra field")
            field_id, field_len = struct.unpack_from("<HH", extra, cursor)
            cursor += 4
            if cursor + field_len > len(extra):
                raise StopInspection("central extra field length invalid")
            if field_id == 0x0001:
                zip64_fields.append(extra[cursor:cursor + field_len])
            cursor += field_len
        if len(zip64_fields) > 1:
            raise StopInspection("duplicate ZIP64 central extra fields")
        need = [usize == 0xFFFFFFFF, csize == 0xFFFFFFFF,
                local_offset == 0xFFFFFFFF, disk_start == 0xFFFF]
        if any(need):
            if not zip64_fields:
                raise StopInspection("ZIP64 central values missing")
            field = zip64_fields[0]
            fpos = 0
            values = [usize, csize, local_offset, disk_start]
            for idx, required in enumerate(need):
                if required:
                    width = 4 if idx == 3 else 8
                    if len(field) - fpos < width:
                        raise StopInspection("truncated ZIP64 central value")
                    values[idx] = int.from_bytes(field[fpos:fpos + width], "little")
                    fpos += width
            usize, csize, local_offset, disk_start = values
        if disk_start != 0 or local_offset >= cd_offset:
            raise StopInspection("multidisk or local-header offset inconsistent")
        entries.append({"name": name, "compressed_bytes": csize,
                        "uncompressed_bytes": usize, "crc32": f"{crc:08x}",
                        "compression_method": method})
        if len(entries) > expected_entries:
            raise StopInspection("more central entries than EOCD declares")
        pos = end
    if pos != len(data) or len(entries) != expected_entries:
        raise StopInspection("central-directory size or entry count inconsistent")
    return entries


def inspect_one(client: RangeClient, archive: dict) -> dict:
    record = {"role": archive["role"], "archive": archive["name"],
              "publisher_bytes": archive["bytes"], "status": "incomplete",
              "entries": None}
    try:
        total = archive["bytes"]
        eocd = parse_eocd(client.get(archive, total - 22, total - 1, "EOCD"), total)
        record["eocd"] = eocd
        if eocd["zip64"]:
            # In a valid ZIP64 archive these 76 bytes are the minimum record
            # (56) and locator (20), even if an extended record has extra data.
            # Exact adjacency and fixed length are required before use.
            start = total - 22 - 76
            eocd = parse_zip64_tail(client.get(archive, start, start + 75,
                                                 "ZIP64_EOCD_and_locator"), start, eocd)
            record["zip64_eocd"] = eocd
        if eocd["cd_size"] > 2097152 - client.body_bytes:
            raise StopInspection("central directory exceeds remaining body budget")
        if eocd["cd_size"] == 0 and eocd["entries"] != 0:
            raise StopInspection("nonempty archive has empty central directory")
        if eocd["cd_size"]:
            central = client.get(archive, eocd["cd_offset"],
                                 eocd["cd_offset"] + eocd["cd_size"] - 1,
                                 "central_directory")
        else:
            central = b""
        record["entries"] = parse_central(central, eocd["entries"], eocd["cd_offset"])
        record["status"] = "complete"
    except StopInspection as exc:
        record["reason"] = str(exc)
        if "opaque" in str(exc):
            record["status"] = "opaque"
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="start the registered D053 network run")
    args = parser.parse_args()
    if not args.run:
        parser.print_help()
        return 0
    _, archives = validate_inputs()
    if any(path.exists() for path in (STARTED, JOURNAL, RESULT)):
        raise FileExistsError("run01 artifact exists; refusing to overwrite or restart")
    if WORK_DIR.exists() and any(WORK_DIR.glob("attempt_*.bin")):
        raise FileExistsError("prior attempt body exists; refusing to overwrite or restart")
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    bindings = {str(path.relative_to(ROOT)).replace("\\", "/"): sha256_file(path)
                for path in (Path(__file__).resolve(), REGISTRATION, RELEASE,
                             ROOT / "PLAN.md", ROOT / "DECISIONS.md")}
    # Creation is exclusive and durable before any network action.
    started_mono = time.monotonic()
    write_exclusive(STARTED, {"status": "started", "utc": now_utc(),
        "monotonic_ns": time.monotonic_ns(), "decision": "D053",
        "limits": {"http_attempts": 6, "total_body_bytes": 2097152,
                   "active_seconds": 900}, "source_sha256": bindings})
    with JOURNAL.open("x", encoding="utf-8", newline="\n") as journal:
        client = RangeClient(journal, started_mono)
        results = [inspect_one(client, archive) for archive in archives]
        final = {"decision": "D053", "finished_at_utc": now_utc(),
                 "active_seconds": time.monotonic() - started_mono,
                 "http_attempts": client.attempts, "body_bytes": client.body_bytes,
                 "archives": results,
                 "scope": "ZIP directory metadata only; no member body or extraction",
                 "absence_claim_rule": "Only a complete central directory supports a claim that a filename is absent."}
        journal_event(journal, {"event": "run_end", "utc": now_utc(),
                                "attempts": client.attempts, "body_bytes": client.body_bytes,
                                "archive_statuses": {r["role"]: r["status"] for r in results}})
    final["journal_sha256"] = sha256_file(JOURNAL)
    write_exclusive(RESULT, final)
    print(json.dumps({"attempts": client.attempts, "body_bytes": client.body_bytes,
                      "archive_statuses": {r["role"]: r["status"] for r in results}},
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
