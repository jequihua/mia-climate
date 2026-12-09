"""ERA5-Land acquisition helpers for milestone 003.

Consumes the M002 download manifest produced by ``lib.download_plan`` and
orchestrates either a dry-run plan or a live execution through a passed-in
client object that implements ``retrieve(dataset, payload, target)``.

``cdsapi`` is imported only inside the live-execution helper so this module
remains importable (and testable) without it. Automated tests inject fake
clients; live execution is gated behind the script's ``--mode execute``
flag.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
import subprocess
import sys
import time
from dataclasses import dataclass
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path, PureWindowsPath
from typing import Any, Iterable, Protocol

MANIFEST_TYPE_DOWNLOAD_PLAN = "era5_land_download_plan"
MANIFEST_TYPE_ACQUISITION = "era5_land_acquisition_run"

MODE_DRY_RUN = "dry-run"
MODE_EXECUTE = "execute"
VALID_MODES = frozenset({MODE_DRY_RUN, MODE_EXECUTE})

STATUS_PLANNED = "planned"
STATUS_SKIPPED = "skipped_existing"
STATUS_DOWNLOADED = "downloaded"
STATUS_FAILED = "failed"
STATUS_PARTIAL = "partial"

EXECUTION_STATUS_PLANNED = "planned_only"
EXECUTION_STATUS_PARTIAL = "partial"
EXECUTION_STATUS_DOWNLOADED = "downloaded"
EXECUTION_STATUS_COMPLETE_EXISTING = "complete_existing"
EXECUTION_STATUS_FAILED = "failed"

DOWNLOAD_MANIFEST_REQUIRED_FIELDS = (
    "manifest_type",
    "region_id",
    "region_geometry_hash",
    "bbox_north_west_south_east",
    "start_year",
    "end_year",
    "datasets",
    "requests",
    "requires_network",
    "download_execution_status",
)

REQUEST_REQUIRED_FIELDS = (
    "request_id",
    "dataset",
    "output_path",
    "payload",
)


class AcquisitionError(ValueError):
    """Raised when an acquisition run cannot be planned or executed."""


class RetrieveClient(Protocol):
    """Minimal interface the acquisition orchestrator depends on.

    ``cdsapi.Client`` already satisfies this shape. Tests provide a fake.
    """

    def retrieve(self, dataset: str, payload: dict[str, Any], target: str) -> Any:
        ...


@dataclass(frozen=True)
class RequestResult:
    request_id: str
    dataset: str
    output_path: str
    target_path: str
    status: str
    error: str | None = None
    asset: dict[str, Any] | None = None
    receipt_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "request_id": self.request_id,
            "dataset": self.dataset,
            "output_path": self.output_path,
            "target_path": self.target_path,
            "status": self.status,
        }
        if self.error is not None:
            record["error"] = self.error
        if self.asset is not None:
            record["asset"] = self.asset
        if self.receipt_path is not None:
            record["receipt_path"] = self.receipt_path
        return record


def compute_manifest_hash(path: Path) -> str:
    """Return a stable ``sha256:<hex>`` hash of the manifest file bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def load_download_manifest(path: Path) -> dict[str, Any]:
    """Read and validate a download manifest produced by milestone 002."""
    if not path.exists():
        raise AcquisitionError(f"download manifest not found: {path}")
    if not path.is_file():
        raise AcquisitionError(f"download manifest path is not a file: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AcquisitionError(f"download manifest is not valid JSON: {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise AcquisitionError(
            f"download manifest must be a JSON object, got {type(data).__name__}: {path}"
        )
    missing = [f for f in DOWNLOAD_MANIFEST_REQUIRED_FIELDS if f not in data]
    if missing:
        raise AcquisitionError(
            f"download manifest {path} is missing required fields: {missing}"
        )
    if data["manifest_type"] != MANIFEST_TYPE_DOWNLOAD_PLAN:
        raise AcquisitionError(
            f"download manifest manifest_type must be {MANIFEST_TYPE_DOWNLOAD_PLAN!r}, "
            f"got {data['manifest_type']!r}"
        )
    requests = data["requests"]
    if not isinstance(requests, list) or not requests:
        raise AcquisitionError(
            f"download manifest 'requests' must be a non-empty list, got {type(requests).__name__}"
        )
    seen_ids = set()
    for index, request in enumerate(requests):
        _validate_request_record(request, index=index)
        if request["request_id"] in seen_ids:
            raise AcquisitionError("duplicate request_id in download manifest")
        seen_ids.add(request["request_id"])
    return data


def _validate_request_record(request: Any, *, index: int) -> None:
    if not isinstance(request, dict):
        raise AcquisitionError(
            f"request at index {index} must be an object, got {type(request).__name__}"
        )
    missing = [f for f in REQUEST_REQUIRED_FIELDS if f not in request]
    if missing:
        raise AcquisitionError(
            f"request at index {index} is missing required fields: {missing}"
        )
    if not isinstance(request["request_id"], str) or not request["request_id"]:
        raise AcquisitionError(f"request at index {index} has empty/non-string request_id")
    if not isinstance(request["dataset"], str) or not request["dataset"]:
        raise AcquisitionError(
            f"request {request['request_id']!r} has empty/non-string dataset"
        )
    output_path = request["output_path"]
    if not isinstance(output_path, str) or not output_path:
        raise AcquisitionError(
            f"request {request['request_id']!r} has empty/non-string output_path"
        )
    if not isinstance(request["payload"], dict):
        raise AcquisitionError(
            f"request {request['request_id']!r} payload must be an object, "
            f"got {type(request['payload']).__name__}"
        )


def select_requests(
    requests: list[dict[str, Any]],
    *,
    request_ids: Iterable[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Filter ``requests`` by an optional id allow-list and/or count limit."""
    selected = list(requests)
    if request_ids is not None:
        wanted = list(request_ids)
        if not wanted:
            raise AcquisitionError("--request-id filter provided but list is empty")
        wanted_set = set(wanted)
        available = {r["request_id"] for r in selected}
        unknown = sorted(wanted_set - available)
        if unknown:
            raise AcquisitionError(f"unknown request_id(s): {unknown}")
        selected = [r for r in selected if r["request_id"] in wanted_set]
    if limit is not None:
        if not isinstance(limit, int) or isinstance(limit, bool):
            raise AcquisitionError(f"limit must be a positive int, got {type(limit).__name__}")
        if limit <= 0:
            raise AcquisitionError(f"limit must be a positive int, got {limit}")
        selected = selected[:limit]
    if not selected:
        raise AcquisitionError("no requests remain after filtering")
    return selected


def resolve_target_path(output_root: Path, output_path: str) -> Path:
    """Join a manifest-relative ``output_path`` under ``output_root`` safely.

    Rejects absolute paths, parent-traversal (``..``) segments, Windows
    drive-relative paths (``C:foo/bar.nc``), drive-qualified paths
    (``C:/foo/bar.nc``), and UNC paths (``//server/share/x.nc``) so a
    malformed download manifest cannot write outside the chosen run root.
    Windows-style escapes are checked even on POSIX hosts, because the
    same manifest may later be executed on Windows.
    """
    if not isinstance(output_path, str) or not output_path:
        raise AcquisitionError("output_path must be a non-empty string")
    candidate = Path(output_path)
    win_candidate = PureWindowsPath(output_path)
    if candidate.is_absolute() or win_candidate.is_absolute():
        raise AcquisitionError("request output_path must be relative")
    if candidate.drive or win_candidate.drive:
        raise AcquisitionError(
            "request output_path must not carry a drive or UNC prefix"
        )
    if any(part == ".." for part in candidate.parts) or any(
        part == ".." for part in win_candidate.parts
    ):
        raise AcquisitionError(
            "request output_path must not contain '..' segments"
        )
    if (not win_candidate.parts or win_candidate.root or
            any(part.endswith((" ", ".")) or ":" in part or PureWindowsPath(part).is_reserved()
                for part in win_candidate.parts)):
        raise AcquisitionError("invalid request destination")
    target = output_root / candidate
    cursor = output_root
    for part in candidate.parts:
        cursor /= part
        if cursor.is_symlink() or cursor.is_junction():
            raise AcquisitionError("linked request destination")
    if not target.resolve().is_relative_to(output_root.resolve()):
        raise AcquisitionError("destination escapes output root")
    return target


def plan_results(
    requests: list[dict[str, Any]],
    *,
    output_root: Path,
) -> list[RequestResult]:
    """Build dry-run result records: each request marked ``planned``, no I/O."""
    results: list[RequestResult] = []
    for request in requests:
        target = resolve_target_path(output_root, request["output_path"])
        results.append(
            RequestResult(
                request_id=request["request_id"],
                dataset=request["dataset"],
                output_path=request["output_path"],
                target_path=_as_posix(target),
                status=STATUS_PLANNED,
            )
        )
    return results


def is_hourly_temperature(request: dict, region: dict | None) -> bool:
    variables = request["payload"].get("variable")
    return (request.get("request_kind") == "hourly_temperature"
            or (request["dataset"] == "reanalysis-era5-land" and
                (variables == "2m_temperature" or isinstance(variables, list) and "2m_temperature" in variables))
            or (region or {}).get("profile") == "ecofill-t2m")


def _stored_path(root: Path, group: str, filename: str) -> Path:
    path = resolve_target_path(root, f".hourly-assets/{group}/{filename}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _store_once(source: Path, destination: Path, digest: str) -> None:
    """Atomically publish a complete file without replacing an earlier version."""
    try:
        os.link(source, destination)
    except FileExistsError:
        if compute_manifest_hash(destination) != digest:
            raise AcquisitionError("stored bytes differ from their recorded digest") from None


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _receipt(root: Path, scratch: Path, record: dict) -> Path:
    data = _json_bytes(record)
    digest = hashlib.sha256(data).hexdigest()
    with tempfile.NamedTemporaryFile(dir=scratch, delete=False) as stream:
        stream.write(data)
        staged = Path(stream.name)
    receipt = _stored_path(root, "receipts", f"{digest}.json")
    _store_once(staged, receipt, "sha256:" + digest)
    return receipt


def _validated_asset(path: Path, request: dict) -> dict:
    from .hourly_assets import inspect_hourly_asset

    asset = inspect_hourly_asset(path, request)
    return dict(asset, sha256=compute_manifest_hash(path), size_bytes=path.stat().st_size)


def _asset_index(root: Path) -> sqlite3.Connection:
    path = _stored_path(root, "index", "hourly.sqlite3")
    # SQLite may open its journal and shared-memory siblings itself.
    for suffix in ("", "-journal", "-wal", "-shm"):
        member = resolve_target_path(root, path.relative_to(root).as_posix() + suffix)
        if member.exists() and member.stat().st_nlink != 1:
            raise AcquisitionError("linked hourly index file")
    db = sqlite3.connect(path)
    try:
        db.execute("""CREATE TABLE IF NOT EXISTS publications (
            destination TEXT PRIMARY KEY, owner TEXT NOT NULL, receipt TEXT NOT NULL,
            previous_sha TEXT)""")
        db.execute("""CREATE TABLE IF NOT EXISTS hours (
            region TEXT, owner TEXT, first_utc TEXT, last_utc TEXT,
            PRIMARY KEY (region, first_utc, last_utc, owner))""")
    except BaseException:
        db.close()
        raise
    return db


def _read_receipt(root: Path, receipt_id: str) -> tuple[Path, Path, dict]:
    if not re.fullmatch("[0-9a-f]{64}", receipt_id):
        raise AcquisitionError("invalid hourly receipt reference")
    receipt = _stored_path(root, "receipts", receipt_id + ".json")
    if compute_manifest_hash(receipt) != "sha256:" + receipt_id:
        raise AcquisitionError("hourly receipt digest mismatch")
    prior = json.loads(receipt.read_bytes())
    if prior["status"] != STATUS_DOWNLOADED:
        raise AcquisitionError("incomplete hourly publication")
    asset = prior["asset"]
    if not re.fullmatch("sha256:[0-9a-f]{64}", asset["sha256"]):
        raise AcquisitionError("invalid raw digest")
    raw = _stored_path(root, "objects", asset["sha256"][7:] + ".nc")
    return raw, receipt, prior


def _publish_planned_copy(raw: Path, target: Path, scratch: Path, digest: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    copy = scratch / "planned.nc"
    shutil.copyfile(raw, copy)
    if compute_manifest_hash(copy) != digest:
        raise AcquisitionError("archived object digest mismatch")
    os.replace(copy, target)


def _current_publication(db: sqlite3.Connection, root: Path, target: Path, identity: str,
                         request: dict, scratch: Path) -> tuple[Path, Path, dict] | None:
    """Check both copies and finish an interrupted publication under the index lock."""
    destination = target.relative_to(root).as_posix()
    row = db.execute("SELECT owner, receipt, previous_sha FROM publications WHERE destination = ?",
                     (destination,)).fetchone()
    if row is None:
        if target.exists():
            raise AcquisitionError("existing hourly file has no matching receipt")
        return None
    owner, receipt_id, previous_sha = row
    if owner != identity:
        raise AcquisitionError("existing request identity mismatch")
    raw, receipt, record = _read_receipt(root, receipt_id)
    if record["request_identity"] != identity:
        raise AcquisitionError("existing request identity mismatch")
    asset = record["asset"]
    if asset != _validated_asset(raw, request) or asset["coverage"] != "complete":
        raise AcquisitionError("existing hourly coverage or digest mismatch")
    for reused in record.get("reused_hours", []):
        source, _, parent = _read_receipt(root, reused["receipt"])
        if parent["asset"]["sha256"] != reused["sha256"] or compute_manifest_hash(source) != reused["sha256"]:
            raise AcquisitionError("lag asset digest mismatch")
    planned_sha = compute_manifest_hash(target) if target.exists() else None
    if planned_sha != asset["sha256"]:
        if planned_sha is not None and planned_sha != previous_sha:
            raise AcquisitionError("planned hourly file differs from its receipt")
        _publish_planned_copy(raw, target, scratch, asset["sha256"])
    if previous_sha is not None:
        db.execute("UPDATE publications SET previous_sha = NULL WHERE destination = ?", (destination,))
    return raw, receipt, asset


def _shift_hour(stamp: str, hours: int) -> str:
    return (datetime.fromisoformat(stamp) + timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _claim_hours(db: sqlite3.Connection, root: Path, scope: str, identity: str, ranges: list,
                 region: dict, staged: Path) -> list[dict]:
    """Keep earlier claims, verifying foreign hours only within the prediction lag window."""
    from .hourly_assets import verify_lag_samples

    lag_start = lag_end = ""
    if region.get("profile") == "ecofill-t2m" and region.get("lag_hours") == 24:
        midnight = datetime.strptime(region["query_window"]["start_date"], "%Y-%m-%d")
        query_start = midnight.strftime("%Y-%m-%dT%H:%M:%SZ")
        lag_start, lag_end = _shift_hour(query_start, -24), _shift_hour(query_start, -1)

    reused = []
    for first, last in ranges:
        existing = db.execute(
            """SELECT owner, first_utc, last_utc FROM hours WHERE region = ?
               AND first_utc <= ? AND last_utc >= ? ORDER BY first_utc, last_utc""",
            (scope, last, first),
        ).fetchall()
        cursor = first
        for owner, owned_first, owned_last in existing:
            begin, end = max(cursor, owned_first), min(last, owned_last)
            if begin > end:
                continue  # Older indexes may have nested ranges from a partial transfer and retry.
            if cursor < begin:
                db.execute("INSERT INTO hours VALUES (?, ?, ?, ?)",
                           (scope, identity, cursor, _shift_hour(begin, -1)))
            if owner != identity:
                if not lag_start <= begin <= end <= lag_end:
                    raise AcquisitionError("duplicate or conflicting UTC hours across chunks")
                row = db.execute("SELECT receipt FROM publications WHERE owner = ?", (owner,)).fetchone()
                if row is None:
                    raise AcquisitionError("lag hours have no complete owning publication")
                raw, receipt, record = _read_receipt(root, row[0])
                digest = record["asset"]["sha256"]
                if record["request_identity"] != owner or compute_manifest_hash(raw) != digest:
                    raise AcquisitionError("lag asset digest mismatch")
                verify_lag_samples(staged, raw, region["bbox_north_west_south_east"], begin, end)
                reused.append(dict(first_utc=begin, last_utc=end, sha256=digest,
                                   receipt=receipt.stem))
            cursor = _shift_hour(end, 1)
        if cursor <= last:
            db.execute("INSERT INTO hours VALUES (?, ?, ?, ?)", (scope, identity, cursor, last))
    return reused


def _qualify_hourly(request: dict, region: dict, client: RetrieveClient, root: Path, target: Path,
                    refresh: bool, scratch: Path, attempt: dict) -> tuple[Path, Path, dict, str]:
    payload = request["payload"]
    if (not region.get("region_id") or not region.get("region_geometry_hash")
            or region.get("bbox_north_west_south_east") != payload.get("area")
            or request["dataset"] != "reanalysis-era5-land"
            or payload.get("variable") != ["2m_temperature"]):
        raise AcquisitionError("temperature request and region metadata disagree")
    scope = hashlib.sha256(_json_bytes([
        region["region_id"], region["region_geometry_hash"],
    ])).hexdigest()
    destination = target.relative_to(root).as_posix()
    identity = hashlib.sha256(_json_bytes([
        scope, request["request_id"], request["dataset"], payload, destination,
    ])).hexdigest()
    attempt["request_identity"] = identity

    with closing(_asset_index(root)) as db:
        with db:
            db.execute("BEGIN IMMEDIATE")
            prior = _current_publication(db, root, target, identity, request, scratch)
        if prior and not refresh:
            return *prior, STATUS_SKIPPED

        staged = scratch / "download.nc"
        try:
            client.retrieve(request["dataset"], dict(payload), str(staged))
        except TimeoutError:
            raise AcquisitionError("retrieval deadline reached") from None
        except Exception:
            raise AcquisitionError("retrieval failed") from None
        if staged.is_symlink() or not staged.is_file() or staged.stat().st_nlink != 1:
            raise AcquisitionError("retrieval did not produce a regular file")
        asset = _validated_asset(staged, request)
        digest = asset["sha256"]
        raw = _stored_path(root, "objects", digest[7:] + ".nc")
        status = STATUS_DOWNLOADED if asset["coverage"] == "complete" else STATUS_PARTIAL
        with db:
            db.execute("BEGIN IMMEDIATE")
            # A different publisher may have finished during the transfer.
            current = db.execute("SELECT receipt FROM publications WHERE destination = ?",
                                 (destination,)).fetchone()
            expected = (prior[1].stem,) if prior else None
            if current != expected:
                raise AcquisitionError("hourly publication changed during retrieval; retry")
            reused = _claim_hours(db, root, scope, identity, asset["hour_ranges"], region, staged)
            _store_once(staged, raw, digest)
            record = dict(attempt, status=status, asset=asset, raw_path=raw.relative_to(root).as_posix())
            if reused:
                record["reused_hours"] = reused
            receipt = _receipt(root, scratch, record)
            if status == STATUS_DOWNLOADED:
                previous_sha = prior[2]["sha256"] if prior else None
                db.execute("INSERT OR REPLACE INTO publications VALUES (?, ?, ?, ?)",
                           (destination, identity, receipt.stem, previous_sha))
        # The committed receipt is enough to reconstruct the planned copy after
        # cancellation. Never expose a mutable hard link to the archived bytes.
        if status == STATUS_DOWNLOADED:
            with db:
                db.execute("BEGIN IMMEDIATE")
                _current_publication(db, root, target, identity, request, scratch)
    return raw, receipt, asset, status


def _retrieve_hourly(request: dict, region: dict, client: RetrieveClient, root: Path,
                     target: Path, refresh: bool) -> RequestResult:
    try:
        from .hourly_assets import HourlyAssetError
    except (ImportError, OSError):
        raise AcquisitionError("hourly temperature acquisition requires the preprocessing extra") from None

    result = dict(request_id=request["request_id"], dataset=request["dataset"],
                  output_path=request["output_path"], target_path=request["output_path"])
    staged_root = resolve_target_path(root, ".hourly-assets/staging")
    staged_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=staged_root) as directory:
        scratch = Path(directory)
        attempt = {"started_utc": datetime.now(UTC).isoformat()}
        try:
            raw, receipt, asset, status = _qualify_hourly(
                request, region, client, root, target, refresh, scratch, attempt,
            )
            result["target_path"] = raw.relative_to(root).as_posix()
            return RequestResult(**result, status=status, asset=asset,
                                 receipt_path=receipt.relative_to(root).as_posix())
        except (KeyboardInterrupt, ValueError, OSError, TypeError, KeyError, sqlite3.Error) as exc:
            if isinstance(exc, KeyboardInterrupt):
                reason = "acquisition interrupted"
            elif isinstance(exc, (AcquisitionError, HourlyAssetError)):
                reason = str(exc)
            else:
                reason = "hourly asset or receipt unavailable"
            failure = dict(attempt, status=STATUS_FAILED, error=reason)
            staged = scratch / "download.nc"
            if staged.is_file() and not staged.is_symlink():
                failure.update(size_bytes=staged.stat().st_size, sha256=compute_manifest_hash(staged))
            receipt = _receipt(root, scratch, failure)
            if isinstance(exc, KeyboardInterrupt):
                raise
            return RequestResult(**result, status=STATUS_FAILED, error=reason,
                                 receipt_path=receipt.relative_to(root).as_posix())


def execute_results(
    requests: list[dict[str, Any]],
    *,
    client: RetrieveClient,
    output_root: Path,
    overwrite: bool = False,
    region: dict | None = None,
) -> list[RequestResult]:
    """Call ``client.retrieve`` for each request, recording the outcome."""
    results: list[RequestResult] = []
    for request in requests:
        target = resolve_target_path(output_root, request["output_path"])
        if PureWindowsPath(request["output_path"]).parts[0].lower() == ".hourly-assets":
            raise AcquisitionError("request destination is reserved for hourly assets")
        if is_hourly_temperature(request, region):
            results.append(_retrieve_hourly(request, region or {}, client, output_root, target, overwrite))
            continue
        target_posix = _as_posix(target)
        if target.exists() and not overwrite:
            results.append(
                RequestResult(
                    request_id=request["request_id"],
                    dataset=request["dataset"],
                    output_path=request["output_path"],
                    target_path=target_posix,
                    status=STATUS_SKIPPED,
                )
            )
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            if target.exists() and target.stat().st_nlink > 1:
                raise AcquisitionError("refusing to overwrite a linked file")
            client.retrieve(request["dataset"], dict(request["payload"]), str(target))
        except Exception:
            results.append(
                RequestResult(
                    request_id=request["request_id"],
                    dataset=request["dataset"],
                    output_path=request["output_path"],
                    target_path=target_posix,
                    status=STATUS_FAILED,
                    error="retrieval failed",
                )
            )
            continue
        results.append(
            RequestResult(
                request_id=request["request_id"],
                dataset=request["dataset"],
                output_path=request["output_path"],
                target_path=target_posix,
                status=STATUS_DOWNLOADED,
            )
        )
    return results


def derive_execution_status(mode: str, results: list[RequestResult]) -> str:
    """Summarize per-request outcomes into a manifest-level execution_status.

    Status semantics in execute mode:

    - ``downloaded``: at least one request actually downloaded; any others
      were skipped because their targets already existed. The run did work.
    - ``complete_existing``: every selected request was skipped because the
      target already existed. No new files were fetched; the requested set
      is locally complete. Distinct from ``downloaded`` so a future
      orchestrator can detect "nothing to do" without re-parsing counts.
    - ``failed``: every selected request failed.
    - ``partial``: at least one failure mixed with at least one success or
      skip.
    """
    if mode == MODE_DRY_RUN:
        return EXECUTION_STATUS_PLANNED
    statuses = {r.status for r in results}
    has_failure = STATUS_FAILED in statuses
    has_success = STATUS_DOWNLOADED in statuses
    if statuses == {STATUS_FAILED}:
        return EXECUTION_STATUS_FAILED
    if has_failure or STATUS_PARTIAL in statuses:
        return EXECUTION_STATUS_PARTIAL
    if statuses == {STATUS_SKIPPED}:
        return EXECUTION_STATUS_COMPLETE_EXISTING
    if has_success:
        return EXECUTION_STATUS_DOWNLOADED
    return EXECUTION_STATUS_PARTIAL


def build_acquisition_manifest(
    *,
    download_manifest: dict[str, Any],
    download_manifest_path: Path,
    download_manifest_hash: str,
    mode: str,
    output_root: Path,
    results: list[RequestResult],
    created_by: str,
) -> dict[str, Any]:
    """Assemble the deterministic acquisition manifest dict."""
    if mode not in VALID_MODES:
        raise AcquisitionError(f"mode {mode!r} is not one of {sorted(VALID_MODES)}")
    counts = {
        STATUS_PLANNED: 0,
        STATUS_SKIPPED: 0,
        STATUS_DOWNLOADED: 0,
        STATUS_FAILED: 0,
    }
    for result in results:
        counts[result.status] = counts.get(result.status, 0) + 1
    manifest: dict[str, Any] = {
        "manifest_type": MANIFEST_TYPE_ACQUISITION,
        "download_manifest_path": _as_posix(download_manifest_path),
        "download_manifest_hash": download_manifest_hash,
        "region_id": download_manifest["region_id"],
        "region_geometry_hash": download_manifest["region_geometry_hash"],
        "mode": mode,
        "output_root": _as_posix(output_root),
        "request_count": len(results),
        "planned_count": counts[STATUS_PLANNED],
        "skipped_count": counts[STATUS_SKIPPED],
        "downloaded_count": counts[STATUS_DOWNLOADED],
        "failed_count": counts[STATUS_FAILED],
        "partial_count": counts.get(STATUS_PARTIAL, 0),
        "results": [r.to_dict() for r in results],
        "created_by": created_by,
        "requires_network": mode == MODE_EXECUTE,
        "execution_status": derive_execution_status(mode, results),
    }
    return manifest


def write_acquisition_manifest(output_path: Path, manifest: dict[str, Any]) -> None:
    """Write the acquisition manifest as deterministic JSON with a trailing newline."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False)
    with tempfile.TemporaryDirectory(dir=output_path.parent) as directory:
        staged = Path(directory) / "manifest.json"
        staged.write_text(text + "\n", encoding="utf-8")
        os.replace(staged, output_path)


@dataclass(frozen=True)
class _BoundedCDSRetrieval:
    deadline: float

    def retrieve(self, dataset: str, payload: dict[str, Any], target: str) -> None:
        # cdsapi handles service backoff, polling and download retries itself.
        # A separate process bounds the entire call, including an unresponsive read.
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("CDS run deadline reached")
        try:
            subprocess.run(
                [sys.executable, "-I", "-B", "-c",
                 "import json, sys, cdsapi; cdsapi.Client().retrieve(*json.load(sys.stdin))"],
                input=json.dumps([dataset, payload, target]).encode("ascii"),
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=remaining, check=True,
            )
        except subprocess.TimeoutExpired:
            raise TimeoutError("CDS run deadline reached") from None
        except (OSError, subprocess.CalledProcessError):
            raise AcquisitionError("CDS retrieval failed") from None


def load_cdsapi_client(*, deadline_seconds: int = 900) -> RetrieveClient:
    """Give all serial retrievals a shared wall-clock budget."""
    if not isinstance(deadline_seconds, int) or deadline_seconds <= 0:
        raise AcquisitionError("CDS run deadline must be a positive number of seconds")
    return _BoundedCDSRetrieval(time.monotonic() + deadline_seconds)


def _as_posix(path: Path) -> str:
    return str(path).replace("\\", "/")


__all__ = [
    "AcquisitionError",
    "DOWNLOAD_MANIFEST_REQUIRED_FIELDS",
    "EXECUTION_STATUS_COMPLETE_EXISTING",
    "EXECUTION_STATUS_DOWNLOADED",
    "EXECUTION_STATUS_FAILED",
    "EXECUTION_STATUS_PARTIAL",
    "EXECUTION_STATUS_PLANNED",
    "MANIFEST_TYPE_ACQUISITION",
    "MANIFEST_TYPE_DOWNLOAD_PLAN",
    "MODE_DRY_RUN",
    "MODE_EXECUTE",
    "REQUEST_REQUIRED_FIELDS",
    "RequestResult",
    "RetrieveClient",
    "STATUS_DOWNLOADED",
    "STATUS_FAILED",
    "STATUS_PLANNED",
    "STATUS_SKIPPED",
    "VALID_MODES",
    "build_acquisition_manifest",
    "compute_manifest_hash",
    "derive_execution_status",
    "execute_results",
    "load_cdsapi_client",
    "load_download_manifest",
    "plan_results",
    "resolve_target_path",
    "select_requests",
    "write_acquisition_manifest",
]
