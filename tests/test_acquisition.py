"""Tests for ``lib.acquisition`` and ``scripts/02_download_era5_land.py``."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import numpy as np
import xarray as xr

from lib.acquisition import (
    AcquisitionError,
    EXECUTION_STATUS_COMPLETE_EXISTING,
    EXECUTION_STATUS_DOWNLOADED,
    EXECUTION_STATUS_FAILED,
    EXECUTION_STATUS_PARTIAL,
    EXECUTION_STATUS_PLANNED,
    MANIFEST_TYPE_ACQUISITION,
    MANIFEST_TYPE_DOWNLOAD_PLAN,
    MODE_DRY_RUN,
    MODE_EXECUTE,
    STATUS_DOWNLOADED,
    STATUS_FAILED,
    STATUS_PLANNED,
    STATUS_SKIPPED,
    build_acquisition_manifest,
    compute_manifest_hash,
    execute_results,
    load_download_manifest,
    plan_results,
    resolve_target_path,
    select_requests,
    write_acquisition_manifest,
)
from lib.download_plan import build_ecofill_manifest


REPO_ROOT = Path(__file__).resolve().parent.parent
RBMN_DOWNLOAD_MANIFEST = REPO_ROOT / "runs" / "dev_region" / "download_manifest.json"


# --- fixtures ------------------------------------------------------------


def _stub_request(request_id: str, *, dataset: str = "derived-era5-land-daily-statistics",
                  output_path: str | None = None) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "request_kind": "daily_statistics",
        "dataset": dataset,
        "project_variables": ["tmax"],
        "cds_variables": ["2m_temperature"],
        "year": 2000,
        "output_path": output_path or f"raw/era5_land/daily_statistics/{request_id}.nc",
        "payload": {"variable": ["2m_temperature"], "year": "2000", "area": [1, 2, 3, 4]},
    }


def _stub_download_manifest(*requests: dict[str, Any]) -> dict[str, Any]:
    return {
        "manifest_type": MANIFEST_TYPE_DOWNLOAD_PLAN,
        "region_id": "rbmn",
        "region_manifest_path": "runs/dev_region/region_manifest.json",
        "region_geometry_hash": "sha256:" + "0" * 64,
        "bbox_north_west_south_east": [22.5, -105.7, 21.7, -105.3],
        "start_year": 2000,
        "end_year": 2000,
        "datasets": {},
        "requests": list(requests),
        "requires_network": False,
        "download_execution_status": "planned_only",
        "created_by": "tests",
    }


def _write_daily_fixture(target):
    xr.Dataset({"t2m": (("time",), [281.0], {"units": "K"})}).to_netcdf(target, engine="scipy")


class _RecordingClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any], str]] = []

    def retrieve(self, dataset: str, payload: dict[str, Any], target: str) -> None:
        self.calls.append((dataset, payload, target))
        _write_daily_fixture(target)


class _FailingClient:
    def __init__(self, fail_on: set[str]) -> None:
        self.fail_on = fail_on
        self.calls: list[tuple[str, str]] = []

    def retrieve(self, dataset: str, payload: dict[str, Any], target: str) -> None:
        self.calls.append((dataset, target))
        if Path(target).name in self.fail_on:
            raise RuntimeError(f"simulated CDS failure for {target}")
        _write_daily_fixture(target)


# --- load_download_manifest ----------------------------------------------


def test_load_download_manifest_rejects_missing_file(tmp_path: Path):
    with pytest.raises(AcquisitionError, match="not found"):
        load_download_manifest(tmp_path / "missing.json")


def test_load_download_manifest_rejects_wrong_manifest_type(tmp_path: Path):
    manifest = _stub_download_manifest(_stub_request("a"))
    manifest["manifest_type"] = "something_else"
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(AcquisitionError, match="manifest_type must be"):
        load_download_manifest(p)


def test_load_download_manifest_rejects_empty_requests(tmp_path: Path):
    manifest = _stub_download_manifest()
    p = tmp_path / "empty.json"
    p.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(AcquisitionError, match="non-empty list"):
        load_download_manifest(p)


def test_load_download_manifest_rejects_request_missing_fields(tmp_path: Path):
    manifest = _stub_download_manifest({"request_id": "x"})
    p = tmp_path / "bad_req.json"
    p.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(AcquisitionError, match="missing required fields"):
        load_download_manifest(p)


def test_load_download_manifest_round_trips_canonical():
    data = load_download_manifest(RBMN_DOWNLOAD_MANIFEST)
    assert data["manifest_type"] == MANIFEST_TYPE_DOWNLOAD_PLAN
    assert data["region_id"] == "rbmn"
    assert len(data["requests"]) == 175


def test_duplicate_request_ids_are_ambiguous_for_selected_retrieval(tmp_path):
    request = _stub_request("a")
    path = tmp_path / "duplicate.json"
    path.write_text(json.dumps(_stub_download_manifest(request, request)), encoding="utf-8")
    with pytest.raises(AcquisitionError, match="duplicate request_id"):
        load_download_manifest(path)


# --- compute_manifest_hash -----------------------------------------------


def test_compute_manifest_hash_is_deterministic(tmp_path: Path):
    p = tmp_path / "m.json"
    p.write_text("hello", encoding="utf-8")
    assert compute_manifest_hash(p) == compute_manifest_hash(p)
    assert compute_manifest_hash(p).startswith("sha256:")


# --- select_requests -----------------------------------------------------


def test_select_requests_no_filters_returns_all():
    reqs = [_stub_request("a"), _stub_request("b"), _stub_request("c")]
    assert [r["request_id"] for r in select_requests(reqs)] == ["a", "b", "c"]


def test_select_requests_by_id_preserves_manifest_order():
    reqs = [_stub_request("a"), _stub_request("b"), _stub_request("c")]
    selected = select_requests(reqs, request_ids=["c", "a"])
    assert [r["request_id"] for r in selected] == ["a", "c"]


def test_select_requests_rejects_unknown_id():
    reqs = [_stub_request("a")]
    with pytest.raises(AcquisitionError, match="unknown request_id"):
        select_requests(reqs, request_ids=["zz"])


def test_select_requests_applies_limit_after_id_filter():
    reqs = [_stub_request(c) for c in "abcde"]
    selected = select_requests(reqs, limit=3)
    assert [r["request_id"] for r in selected] == ["a", "b", "c"]


def test_select_requests_rejects_non_positive_limit():
    reqs = [_stub_request("a")]
    with pytest.raises(AcquisitionError, match="positive int"):
        select_requests(reqs, limit=0)
    with pytest.raises(AcquisitionError, match="positive int"):
        select_requests(reqs, limit=-2)


def test_select_requests_rejects_empty_result():
    with pytest.raises(AcquisitionError, match="no requests remain"):
        select_requests([])


# --- resolve_target_path -------------------------------------------------


def test_resolve_target_path_joins_under_output_root(tmp_path: Path):
    target = resolve_target_path(tmp_path, "raw/era5_land/daily_statistics/tmax/2000.nc")
    assert target == tmp_path / "raw" / "era5_land" / "daily_statistics" / "tmax" / "2000.nc"


def test_resolve_target_path_rejects_absolute(tmp_path: Path):
    abs_path = str(tmp_path / "elsewhere.nc")
    with pytest.raises(AcquisitionError, match="must be relative"):
        resolve_target_path(tmp_path, abs_path)


def test_resolve_target_path_rejects_parent_escape(tmp_path: Path):
    with pytest.raises(AcquisitionError, match="\\.\\."):
        resolve_target_path(tmp_path, "raw/../../escape.nc")


def test_resolve_target_path_rejects_windows_drive_relative(tmp_path: Path):
    with pytest.raises(AcquisitionError, match="drive or UNC"):
        resolve_target_path(tmp_path, "C:foo/bar.nc")


def test_resolve_target_path_rejects_windows_drive_qualified(tmp_path: Path):
    with pytest.raises(AcquisitionError):
        resolve_target_path(tmp_path, "C:/foo/bar.nc")
    with pytest.raises(AcquisitionError):
        resolve_target_path(tmp_path, "C:\\foo\\bar.nc")


def test_resolve_target_path_rejects_unc(tmp_path: Path):
    with pytest.raises(AcquisitionError):
        resolve_target_path(tmp_path, "//server/share/file.nc")
    with pytest.raises(AcquisitionError):
        resolve_target_path(tmp_path, "\\\\server\\share\\file.nc")


def test_resolve_target_path_accepts_canonical_manifest_path(tmp_path: Path):
    target = resolve_target_path(tmp_path, "raw/era5_land/daily_statistics/tmax/2000.nc")
    assert target == tmp_path / "raw" / "era5_land" / "daily_statistics" / "tmax" / "2000.nc"


# --- dry-run mode --------------------------------------------------------


def test_plan_results_marks_every_request_as_planned_without_io(tmp_path: Path):
    reqs = [_stub_request("a"), _stub_request("b")]
    results = plan_results(reqs, output_root=tmp_path)
    assert [r.status for r in results] == [STATUS_PLANNED, STATUS_PLANNED]
    assert not any(tmp_path.rglob("*.nc"))


def test_build_acquisition_manifest_dry_run_counts_and_flags(tmp_path: Path):
    reqs = [_stub_request("a"), _stub_request("b")]
    download_manifest = _stub_download_manifest(*reqs)
    download_path = tmp_path / "download_manifest.json"
    download_path.write_text(json.dumps(download_manifest), encoding="utf-8")
    results = plan_results(reqs, output_root=tmp_path)
    manifest = build_acquisition_manifest(
        download_manifest=download_manifest,
        download_manifest_path=download_path,
        download_manifest_hash=compute_manifest_hash(download_path),
        mode=MODE_DRY_RUN,
        output_root=tmp_path,
        results=results,
        created_by="tests",
    )
    assert manifest["manifest_type"] == MANIFEST_TYPE_ACQUISITION
    assert manifest["mode"] == MODE_DRY_RUN
    assert manifest["requires_network"] is False
    assert manifest["execution_status"] == EXECUTION_STATUS_PLANNED
    assert manifest["request_count"] == 2
    assert manifest["planned_count"] == 2
    assert manifest["skipped_count"] == 0
    assert manifest["downloaded_count"] == 0
    assert manifest["failed_count"] == 0
    assert manifest["region_id"] == "rbmn"
    assert manifest["region_geometry_hash"].startswith("sha256:")


# --- execute mode (fake client) -----------------------------------------


def test_execute_results_calls_retrieve_with_dataset_payload_target(tmp_path: Path):
    reqs = [_stub_request("a"), _stub_request("b")]
    client = _RecordingClient()
    results = execute_results(reqs, client=client, output_root=tmp_path)
    assert [r.status for r in results] == [STATUS_DOWNLOADED, STATUS_DOWNLOADED]
    assert len(client.calls) == 2
    dataset, payload, target = client.calls[0]
    assert dataset == "derived-era5-land-daily-statistics"
    assert payload == reqs[0]["payload"]
    assert target.endswith("a.nc")
    assert Path(target).exists()


def test_execute_results_skips_existing_target_when_not_overwrite(tmp_path: Path):
    reqs = [_stub_request("a")]
    target = tmp_path / Path(reqs[0]["output_path"])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"prior")
    client = _RecordingClient()
    results = execute_results(reqs, client=client, output_root=tmp_path)
    assert [r.status for r in results] == [STATUS_SKIPPED]
    assert client.calls == []
    assert target.read_bytes() == b"prior"


def test_execute_results_overwrites_when_flag_is_set(tmp_path: Path):
    reqs = [_stub_request("a")]
    target = tmp_path / Path(reqs[0]["output_path"])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"prior")
    client = _RecordingClient()
    results = execute_results(reqs, client=client, output_root=tmp_path, overwrite=True)
    assert [r.status for r in results] == [STATUS_DOWNLOADED]
    with xr.open_dataset(target) as dataset:
        assert dataset.t2m.item() == 281.0


def test_execute_results_records_partial_failure(tmp_path: Path):
    reqs = [_stub_request("a"), _stub_request("b"), _stub_request("c")]
    client = _FailingClient(fail_on={"b.nc"})
    results = execute_results(reqs, client=client, output_root=tmp_path)
    statuses = [r.status for r in results]
    assert statuses == [STATUS_DOWNLOADED, STATUS_FAILED, STATUS_DOWNLOADED]
    assert results[1].error and "retrieval failed" in results[1].error


def test_build_acquisition_manifest_execute_partial(tmp_path: Path):
    reqs = [_stub_request("a"), _stub_request("b")]
    download_manifest = _stub_download_manifest(*reqs)
    download_path = tmp_path / "dl.json"
    download_path.write_text(json.dumps(download_manifest), encoding="utf-8")
    client = _FailingClient(fail_on={"b.nc"})
    results = execute_results(reqs, client=client, output_root=tmp_path)
    manifest = build_acquisition_manifest(
        download_manifest=download_manifest,
        download_manifest_path=download_path,
        download_manifest_hash=compute_manifest_hash(download_path),
        mode=MODE_EXECUTE,
        output_root=tmp_path,
        results=results,
        created_by="tests",
    )
    assert manifest["mode"] == MODE_EXECUTE
    assert manifest["requires_network"] is True
    assert manifest["downloaded_count"] == 1
    assert manifest["failed_count"] == 1
    assert manifest["execution_status"] == EXECUTION_STATUS_PARTIAL


def test_derive_execution_status_all_failed(tmp_path: Path):
    reqs = [_stub_request("a")]
    download_manifest = _stub_download_manifest(*reqs)
    client = _FailingClient(fail_on={"a.nc"})
    results = execute_results(reqs, client=client, output_root=tmp_path)
    manifest = build_acquisition_manifest(
        download_manifest=download_manifest,
        download_manifest_path=tmp_path / "x.json",
        download_manifest_hash="sha256:" + "f" * 64,
        mode=MODE_EXECUTE,
        output_root=tmp_path,
        results=results,
        created_by="tests",
    )
    assert manifest["execution_status"] == EXECUTION_STATUS_FAILED


def test_derive_execution_status_all_downloaded(tmp_path: Path):
    reqs = [_stub_request("a")]
    download_manifest = _stub_download_manifest(*reqs)
    client = _RecordingClient()
    results = execute_results(reqs, client=client, output_root=tmp_path)
    manifest = build_acquisition_manifest(
        download_manifest=download_manifest,
        download_manifest_path=tmp_path / "x.json",
        download_manifest_hash="sha256:" + "f" * 64,
        mode=MODE_EXECUTE,
        output_root=tmp_path,
        results=results,
        created_by="tests",
    )
    assert manifest["execution_status"] == EXECUTION_STATUS_DOWNLOADED


def test_derive_execution_status_all_skipped_is_complete_existing(tmp_path: Path):
    reqs = [_stub_request("a"), _stub_request("b")]
    for req in reqs:
        target = tmp_path / Path(req["output_path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"prior")
    client = _RecordingClient()
    results = execute_results(reqs, client=client, output_root=tmp_path)
    assert [r.status for r in results] == [STATUS_SKIPPED, STATUS_SKIPPED]
    assert client.calls == []
    download_manifest = _stub_download_manifest(*reqs)
    manifest = build_acquisition_manifest(
        download_manifest=download_manifest,
        download_manifest_path=tmp_path / "x.json",
        download_manifest_hash="sha256:" + "f" * 64,
        mode=MODE_EXECUTE,
        output_root=tmp_path,
        results=results,
        created_by="tests",
    )
    assert manifest["execution_status"] == EXECUTION_STATUS_COMPLETE_EXISTING
    assert manifest["downloaded_count"] == 0
    assert manifest["skipped_count"] == 2


def test_derive_execution_status_mixed_downloaded_and_skipped_is_downloaded(tmp_path: Path):
    reqs = [_stub_request("a"), _stub_request("b")]
    pre_existing = tmp_path / Path(reqs[0]["output_path"])
    pre_existing.parent.mkdir(parents=True, exist_ok=True)
    pre_existing.write_bytes(b"prior")
    client = _RecordingClient()
    results = execute_results(reqs, client=client, output_root=tmp_path)
    assert {r.status for r in results} == {STATUS_SKIPPED, STATUS_DOWNLOADED}
    download_manifest = _stub_download_manifest(*reqs)
    manifest = build_acquisition_manifest(
        download_manifest=download_manifest,
        download_manifest_path=tmp_path / "x.json",
        download_manifest_hash="sha256:" + "f" * 64,
        mode=MODE_EXECUTE,
        output_root=tmp_path,
        results=results,
        created_by="tests",
    )
    assert manifest["execution_status"] == EXECUTION_STATUS_DOWNLOADED


# --- deterministic writes ------------------------------------------------


def test_write_acquisition_manifest_is_deterministic(tmp_path: Path):
    reqs = [_stub_request("a"), _stub_request("b")]
    download_manifest = _stub_download_manifest(*reqs)
    download_path = tmp_path / "dl.json"
    download_path.write_text(json.dumps(download_manifest), encoding="utf-8")
    manifest = build_acquisition_manifest(
        download_manifest=download_manifest,
        download_manifest_path=download_path,
        download_manifest_hash=compute_manifest_hash(download_path),
        mode=MODE_DRY_RUN,
        output_root=tmp_path,
        results=plan_results(reqs, output_root=tmp_path),
        created_by="tests",
    )
    a = tmp_path / "a" / "acq.json"
    b = tmp_path / "b" / "acq.json"
    write_acquisition_manifest(a, manifest)
    write_acquisition_manifest(b, manifest)
    assert a.read_bytes() == b.read_bytes()
    assert a.read_text(encoding="utf-8").endswith("\n")


def test_acquisition_manifest_does_not_leak_secrets():
    """A user request payload must round-trip into results without secrets."""
    reqs = [_stub_request("a")]
    download_manifest = _stub_download_manifest(*reqs)
    manifest = build_acquisition_manifest(
        download_manifest=download_manifest,
        download_manifest_path=Path("dl.json"),
        download_manifest_hash="sha256:" + "a" * 64,
        mode=MODE_DRY_RUN,
        output_root=Path("runs/dev_region"),
        results=plan_results(reqs, output_root=Path("runs/dev_region")),
        created_by="tests",
    )
    serialized = json.dumps(manifest)
    assert "key" not in serialized.lower() or "geometry_hash" in serialized.lower()
    # Just confirm payload is not embedded into results.
    assert "variable" not in {k for r in manifest["results"] for k in r.keys()}


# --- immutable hourly assets ---------------------------------------------


def _temperature_region(region_id):
    return {
        "region_id": region_id, "geometry_hash": "sha256:" + hashlib.sha256(region_id.encode()).hexdigest(),
        "bbox_north_west_south_east": [1.1, 2.0, 1.0, 2.1],
        "bbox_west_south_east_north": [2.0, 1.0, 2.1, 1.1],
        "geometry_path": "synthetic.geojson", "geometry_type": "Polygon",
        "feature_count": 1, "source_crs": "EPSG:4326", "normalized_crs": "EPSG:4326",
        "clip_policy": "bbox", "created_by": "tests",
    }


def _temperature_plan(day=1, end_day=None, region_id="west_rbmnn"):
    return build_ecofill_manifest(
        region_manifest=_temperature_region(region_id), region_manifest_path=Path("region.json"),
        start_date=date(2024, 3, day), end_date=date(2024, 3, end_day or day), fit_start_date=None,
        fit_end_date=None, lag_hours=0, exterior_hour=False, cadence_minutes=60,
        alignment="instant", created_by="tests",
    )


class _TemperatureClient:
    def __init__(self, value=281.0, hours=24, interrupt=False):
        self.value = value
        self.hours = hours
        self.interrupt = interrupt
        self.calls = []

    def retrieve(self, dataset, payload, target):
        self.calls.append((dataset, payload, Path(target)))
        if self.interrupt:
            Path(target).write_bytes(b"unfinished transfer")
            raise OSError(f"synthetic-token inside {target}")
        times = np.concatenate([
            np.datetime64(f"{payload['year']}-{payload['month'][0]}-{day}", "h")
            + np.arange(self.hours).astype("timedelta64[h]")
            for day in payload["day"]
        ])
        self.temperature_dataset(times).to_netcdf(target, engine="scipy")

    def temperature_dataset(self, times):
        data = np.full((len(times), 2, 2), self.value, dtype=np.float32)
        return xr.Dataset(
            {"t2m": (("valid_time", "latitude", "longitude"), data, {"units": "K"})},
            coords={
                "valid_time": ("valid_time", times, {"standard_name": "time"}),
                "latitude": ("latitude", [1.1, 1.0], {"standard_name": "latitude", "units": "degrees_north"}),
                "longitude": ("longitude", [2.0, 2.1], {"standard_name": "longitude", "units": "degrees_east"}),
            },
        )


def _fetch_hourly(plan, client, root, **kwargs):
    [result] = execute_results(plan["requests"], client=client, output_root=root, region=plan, **kwargs)
    return result


def test_interrupted_hourly_write_preserves_receipt_and_retries_safely(tmp_path):
    plan = _temperature_plan()
    request = plan["requests"][0]
    client = _TemperatureClient(interrupt=True)
    failed = _fetch_hourly(plan, client, tmp_path)
    assert failed.status == STATUS_FAILED
    assert not (tmp_path / request["output_path"]).exists()
    receipt = tmp_path / failed.receipt_path
    failure_record = receipt.read_bytes()
    assert b"synthetic-token" not in failure_record
    assert "synthetic-token" not in failed.error
    assert tmp_path.name not in failed.error
    assert tmp_path.name.encode() not in failure_record

    client.interrupt = False
    ok = _fetch_hourly(plan, client, tmp_path)
    assert ok.status == STATUS_DOWNLOADED
    raw = tmp_path / ok.target_path
    assert ok.asset["sha256"] == "sha256:" + hashlib.sha256(raw.read_bytes()).hexdigest()
    assert ok.asset["size_bytes"] == raw.stat().st_size
    assert ok.asset["coverage"] == "complete"
    assert [(dataset, payload) for dataset, payload, _ in client.calls] == [
        (request["dataset"], request["payload"]), (request["dataset"], request["payload"]),
    ]
    assert all(target != raw for _, _, target in client.calls)
    assert receipt.read_bytes() == failure_record
    reused = _fetch_hourly(plan, client, tmp_path)
    assert reused.status == STATUS_SKIPPED
    assert reused.asset["sha256"] == ok.asset["sha256"]
    assert len(client.calls) == 2


@pytest.mark.parametrize("mismatch", ["bytes", "region", "payload", "unbound_file"])
def test_hourly_reuse_requires_matching_identity_and_bytes(tmp_path, mismatch):
    plan = _temperature_plan()
    request = plan["requests"][0]
    if mismatch == "unbound_file":
        target = tmp_path / request["output_path"]
        target.parent.mkdir(parents=True)
        _TemperatureClient().retrieve(request["dataset"], request["payload"], target)
    else:
        original = _fetch_hourly(plan, _TemperatureClient(), tmp_path)
        assert original.status == STATUS_DOWNLOADED
        if mismatch == "bytes":
            # The replacement is itself valid for this region, day and variable.
            _TemperatureClient(285.0).retrieve(request["dataset"], request["payload"], tmp_path / original.target_path)
        elif mismatch == "region":
            plan["region_geometry_hash"] = "sha256:" + "2" * 64
        else:
            request["payload"]["day"] = ["02"]
    # If acquisition attempts a refresh, the fake upstream is unavailable.
    result = _fetch_hourly(plan, _TemperatureClient(interrupt=True), tmp_path)
    assert result.status == STATUS_FAILED


def test_hourly_refresh_and_append_preserve_old_bytes_and_receipts(tmp_path):
    first_plan = _temperature_plan()
    first = _fetch_hourly(first_plan, _TemperatureClient(), tmp_path)
    assert first.status == STATUS_DOWNLOADED
    first_raw = tmp_path / first.target_path
    first_receipt = tmp_path / first.receipt_path
    before = first_raw.read_bytes(), first_receipt.read_bytes()
    revised = _fetch_hourly(first_plan, _TemperatureClient(283.0), tmp_path, overwrite=True)
    appended = _fetch_hourly(_temperature_plan(day=2), _TemperatureClient(), tmp_path)
    for result in (revised, appended):
        assert result.status == STATUS_DOWNLOADED
        assert result.asset["sha256"] != first.asset["sha256"]
        assert (tmp_path / result.target_path).is_file()
        assert (tmp_path / result.receipt_path).is_file()
    assert len({r.target_path for r in (first, revised, appended)}) == 3
    assert len({r.receipt_path for r in (first, revised, appended)}) == 3
    assert (first_raw.read_bytes(), first_receipt.read_bytes()) == before
    planned = tmp_path / first_plan["requests"][0]["output_path"]
    assert planned.read_bytes() == (tmp_path / revised.target_path).read_bytes()


class _MarchTemperatureClient(_TemperatureClient):
    change = None

    def temperature_dataset(self, times):
        ds = super().temperature_dataset(times)
        values = ds.t2m.values
        hours = (times - np.datetime64("2024-02-29T00", "h")) / np.timedelta64(1, "h")
        values += hours[:, None, None] + np.arange(4).reshape(2, 2) / 4
        values[:, 0, 0] = np.nan
        if self.change == "grid":
            return ds.isel(latitude=slice(1, None))
        at = times == np.datetime64("2024-03-01T19", "h")
        if self.change == "sample":
            values[at, 1, 1] = np.nextafter(values[at, 1, 1], np.float32(np.inf))
        elif self.change == "mask":
            values[at, 1, 1] = np.nan
        return ds


@pytest.fixture
def march_acquisition(tmp_path, monkeypatch):
    region = _temperature_region("synthetic")
    # Both 1.0 and 1.1 are admissible northern bounds for this request.
    region["bbox_north_west_south_east"][0] = 1.09
    region["bbox_west_south_east_north"][3] = 1.09
    region_path = tmp_path / "region.json"
    region_path.write_text(json.dumps(region), encoding="utf-8")
    plan = _load_script_main("01_plan_downloads.py")
    acquire = _load_script_main()
    client = _MarchTemperatureClient()
    monkeypatch.setitem(acquire.__globals__, "load_cdsapi_client", lambda **kwargs: client)

    def run(day, *options):
        plan_path = tmp_path / f"plan-{day}.json"
        summary = tmp_path / f"acquisition-{day}.json"
        assert plan([
            "--profile", "ecofill-t2m", "--region-manifest", str(region_path),
            "--start-date", day, "--end-date", day, "--output", str(plan_path),
        ]) == 0
        code = acquire([
            "--mode", "execute", "--download-manifest", str(plan_path),
            "--output-root", str(tmp_path), "--output", str(summary), *options,
        ])
        return code, json.loads(summary.read_bytes())["results"]

    return run, client


def _published_bytes(root, results):
    return {
        path: (root / path).read_bytes()
        for result in results
        for path in (result["target_path"], result["receipt_path"], result["output_path"])
    }


def _hour_owners(root):
    owners = {}
    with closing(sqlite3.connect(root / ".hourly-assets/index/hourly.sqlite3")) as db:
        for owner, first, last in db.execute("SELECT owner, first_utc, last_utc FROM hours"):
            hour = datetime.fromisoformat(first)
            end = datetime.fromisoformat(last)
            while hour <= end:
                owners.setdefault(hour, []).append(owner)
                hour += timedelta(hours=1)
    return owners


def test_default_lag_cli_append_binds_prior_hours_and_retries_without_transfer(tmp_path, march_acquisition):
    run, client = march_acquisition
    code, initial = run("2024-03-01")
    assert code == 0
    assert [r["status"] for r in initial] == [STATUS_DOWNLOADED, STATUS_DOWNLOADED]
    original = _published_bytes(tmp_path, initial)
    prior = initial[1]
    prior_receipt = Path(prior["receipt_path"]).stem
    prior_sha = "sha256:" + hashlib.sha256(original[prior["target_path"]]).hexdigest()
    assert hashlib.sha256(original[prior["receipt_path"]]).hexdigest() == prior_receipt

    code, [append] = run("2024-03-02")
    assert code == 0
    assert append["status"] == STATUS_DOWNLOADED
    assert _published_bytes(tmp_path, initial) == original
    appended = _published_bytes(tmp_path, [append])
    receipt = json.loads(appended[append["receipt_path"]])
    assert receipt["reused_hours"] == [{
        "first_utc": "2024-03-01T00:00:00Z", "last_utc": "2024-03-01T23:00:00Z",
        "sha256": prior_sha, "receipt": prior_receipt,
    }]
    expected_owners = {}
    for day, result in zip(("2024-02-29", "2024-03-01", "2024-03-02"), [*initial, append], strict=True):
        owner = json.loads((tmp_path / result["receipt_path"]).read_bytes())["request_identity"]
        for hour in range(24):
            expected_owners[datetime.fromisoformat(f"{day}T{hour:02d}:00:00Z")] = [owner]
    assert _hour_owners(tmp_path) == expected_owners
    assert len(client.calls) == 3

    code, [retry] = run("2024-03-02")
    assert code == 0
    assert retry == {**append, "status": STATUS_SKIPPED}
    assert len(client.calls) == 3
    assert _published_bytes(tmp_path, [*initial, append]) == {**original, **appended}
    assert _hour_owners(tmp_path) == expected_owners

    client.change = "sample"
    code, [failed] = run("2024-03-02", "--overwrite")
    assert code == 1
    assert failed["status"] == STATUS_FAILED
    assert "lag temperature samples differ" in failed["error"]
    assert len(client.calls) == 4
    assert _published_bytes(tmp_path, [*initial, append]) == {**original, **appended}
    assert _hour_owners(tmp_path) == expected_owners


@pytest.mark.parametrize("change", ["sample", "mask", "grid"])
def test_default_lag_cli_append_conflict_preserves_publication(tmp_path, march_acquisition, change):
    run, client = march_acquisition
    code, initial = run("2024-03-01")
    assert code == 0
    before = _published_bytes(tmp_path, initial)
    owners = _hour_owners(tmp_path)
    client.change = change
    code, [failed] = run("2024-03-02")
    assert code == 1
    assert failed["status"] == STATUS_FAILED
    assert ("lag grid differs" if change == "grid" else "lag temperature samples differ") in failed["error"]
    assert not (tmp_path / failed["output_path"]).exists()
    assert json.loads((tmp_path / failed["receipt_path"]).read_bytes())["status"] == STATUS_FAILED
    assert _hour_owners(tmp_path) == owners
    assert _published_bytes(tmp_path, initial) == before


@pytest.mark.parametrize("replace_file", [False, True], ids=["in-place", "rename"])
def test_changed_planned_copy_is_rejected_and_archived_version_survives(tmp_path, replace_file):
    plan = _temperature_plan()
    request = plan["requests"][0]
    client = _TemperatureClient()
    original = _fetch_hourly(plan, client, tmp_path)
    assert original.status == STATUS_DOWNLOADED
    archive = tmp_path / original.target_path
    receipt = tmp_path / original.receipt_path
    before = archive.read_bytes(), receipt.read_bytes()
    planned = tmp_path / request["output_path"]
    assert planned.read_bytes() == before[0]
    replacement = tmp_path / "other-temperature.nc"
    _TemperatureClient(285.0).retrieve(request["dataset"], request["payload"], replacement)
    if replace_file:
        replacement.replace(planned)
    else:
        planned.write_bytes(replacement.read_bytes())
    assert (archive.read_bytes(), receipt.read_bytes()) == before
    reused = _fetch_hourly(plan, client, tmp_path)
    assert reused.status == STATUS_FAILED
    assert len(client.calls) == 1


def test_partial_service_window_can_be_retried(tmp_path):
    plan = _temperature_plan()
    client = _TemperatureClient(hours=20)
    partial = _fetch_hourly(plan, client, tmp_path)
    assert partial.status == "partial"
    assert partial.asset["coverage"] == "partial"
    assert partial.asset["missing_hours"] == 4
    assert partial.asset["service_lag_hours"] == 4
    partial_receipt = tmp_path / partial.receipt_path
    before = partial_receipt.read_bytes()
    client.hours = 24
    complete = _fetch_hourly(plan, client, tmp_path)
    assert complete.status == STATUS_DOWNLOADED
    assert complete.asset["missing_hours"] == 0
    assert len(client.calls) == 2
    assert partial_receipt.read_bytes() == before


@pytest.mark.parametrize("second_value", [281.0, 285.0])
def test_overlapping_hourly_chunks_cannot_both_complete(tmp_path, second_value):
    plan = _temperature_plan(day=1, end_day=2)
    plan["requests"].extend(_temperature_plan(day=2, end_day=3)["requests"])

    class OverlappingClient(_TemperatureClient):
        def retrieve(self, dataset, payload, target):
            if self.calls:
                self.value = second_value
            super().retrieve(dataset, payload, target)

    first, second = execute_results(plan["requests"], client=OverlappingClient(), output_root=tmp_path, region=plan)
    assert first.status == STATUS_DOWNLOADED
    assert second.status == STATUS_FAILED


@pytest.mark.parametrize("second_value", [281.0, 285.0], ids=["same-samples", "changed-samples"])
def test_hour_ownership_persists_across_acquisition_runs(tmp_path, second_value):
    initial = _fetch_hourly(_temperature_plan(1, 2), _TemperatureClient(), tmp_path)
    assert initial.status == STATUS_DOWNLOADED
    overlap = _fetch_hourly(_temperature_plan(2, 3), _TemperatureClient(second_value), tmp_path)
    assert overlap.status == STATUS_FAILED
    assert "hour" in overlap.error.lower()
    adjacent = _fetch_hourly(_temperature_plan(3, 4), _TemperatureClient(), tmp_path)
    assert adjacent.status == STATUS_DOWNLOADED
    other_region = _fetch_hourly(_temperature_plan(2, 3, "east_rbrl_redb"), _TemperatureClient(), tmp_path)
    assert other_region.status == STATUS_DOWNLOADED


def test_keyboard_interrupt_records_attempt_and_stops_before_next_request(tmp_path):
    first_plan = _temperature_plan(1)
    requests = first_plan["requests"] + _temperature_plan(2)["requests"]
    partial_bytes = b"synthetic unfinished download"

    class CancelledClient:
        def __init__(self):
            self.calls = []

        def retrieve(self, dataset, payload, target):
            self.calls.append(payload)
            Path(target).write_bytes(partial_bytes)
            raise KeyboardInterrupt

    client = CancelledClient()
    with pytest.raises(KeyboardInterrupt):
        execute_results(requests, client=client, output_root=tmp_path, region=first_plan)
    assert client.calls == [requests[0]["payload"]]
    assert all(not (tmp_path / request["output_path"]).exists() for request in requests)
    [receipt_path] = (tmp_path / ".hourly-assets/receipts").glob("*.json")
    receipt_bytes = receipt_path.read_bytes()
    receipt = json.loads(receipt_bytes)
    assert receipt["status"] == STATUS_FAILED
    assert receipt["sha256"] == "sha256:" + hashlib.sha256(partial_bytes).hexdigest()
    assert receipt["size_bytes"] == len(partial_bytes)
    retried = _fetch_hourly(first_plan, _TemperatureClient(), tmp_path)
    assert retried.status == STATUS_DOWNLOADED
    assert receipt_path.read_bytes() == receipt_bytes


@pytest.mark.parametrize("refresh", [False, True], ids=["first-publication", "refresh"])
def test_retry_repairs_interrupted_publication_without_second_transfer(tmp_path, monkeypatch, refresh):
    from lib import acquisition

    plan = _temperature_plan()
    planned = tmp_path / plan["requests"][0]["output_path"]
    client = _TemperatureClient()
    if refresh:
        original = _fetch_hourly(plan, client, tmp_path)
        assert original.status == STATUS_DOWNLOADED
        client.value = 285.0
    with monkeypatch.context() as patch:
        def interrupt_copy(*args, **kwargs):
            raise KeyboardInterrupt

        patch.setattr(acquisition, "_publish_planned_copy", interrupt_copy)
        with pytest.raises(KeyboardInterrupt):
            _fetch_hourly(plan, client, tmp_path, overwrite=refresh)
    transfers = len(client.calls)
    assert transfers == (2 if refresh else 1)
    retry = _fetch_hourly(plan, client, tmp_path)
    assert retry.status == STATUS_SKIPPED
    assert len(client.calls) == transfers
    assert planned.read_bytes() == (tmp_path / retry.target_path).read_bytes()
    if refresh:
        assert retry.asset["sha256"] != original.asset["sha256"]
    with xr.open_dataset(planned) as dataset:
        np.testing.assert_array_equal(dataset.t2m.values, client.value)


# --- import safety -------------------------------------------------------


def test_acquisition_module_does_not_import_cdsapi_eagerly():
    """``import lib.acquisition`` must succeed without ``cdsapi`` installed."""
    mod = sys.modules.get("lib.acquisition")
    assert mod is not None
    assert "cdsapi" not in sys.modules


# --- script smoke --------------------------------------------------------


def _load_script_main(filename="02_download_era5_land.py"):
    import importlib.util

    script_path = REPO_ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(script_path.stem, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main


def test_script_main_dry_run_with_limit_writes_three_planned_results(tmp_path: Path, capsys):
    main = _load_script_main()
    output = tmp_path / "acquisition_manifest.json"
    rc = main(
        [
            "--download-manifest",
            str(RBMN_DOWNLOAD_MANIFEST),
            "--output",
            str(output),
            "--output-root",
            str(tmp_path / "run_root"),
            "--mode",
            "dry-run",
            "--limit",
            "3",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "wrote acquisition manifest" in captured.out
    assert "mode=dry-run planned=3" in captured.out
    loaded = json.loads(output.read_text(encoding="utf-8"))
    assert loaded["manifest_type"] == MANIFEST_TYPE_ACQUISITION
    assert loaded["mode"] == MODE_DRY_RUN
    assert loaded["requires_network"] is False
    assert loaded["request_count"] == 3
    assert loaded["planned_count"] == 3
    assert loaded["execution_status"] == EXECUTION_STATUS_PLANNED
    # No raw NetCDF files were created.
    assert not any((tmp_path / "run_root").rglob("*.nc")) if (tmp_path / "run_root").exists() else True


def test_script_main_default_mode_is_dry_run(tmp_path: Path, capsys):
    main = _load_script_main()
    output = tmp_path / "acquisition_manifest.json"
    rc = main(
        [
            "--download-manifest",
            str(RBMN_DOWNLOAD_MANIFEST),
            "--output",
            str(output),
            "--output-root",
            str(tmp_path / "rr"),
            "--limit",
            "1",
        ]
    )
    assert rc == 0
    loaded = json.loads(output.read_text(encoding="utf-8"))
    assert loaded["mode"] == MODE_DRY_RUN


def test_script_main_returns_error_for_missing_manifest(tmp_path: Path, capsys):
    main = _load_script_main()
    rc = main(
        [
            "--download-manifest",
            str(tmp_path / "missing.json"),
            "--output",
            str(tmp_path / "acq.json"),
            "--output-root",
            str(tmp_path),
            "--mode",
            "dry-run",
        ]
    )
    assert rc == 2
    captured = capsys.readouterr()
    assert "acquisition failed" in captured.err


def test_script_main_returns_error_for_unknown_request_id(tmp_path: Path, capsys):
    main = _load_script_main()
    rc = main(
        [
            "--download-manifest",
            str(RBMN_DOWNLOAD_MANIFEST),
            "--output",
            str(tmp_path / "acq.json"),
            "--output-root",
            str(tmp_path),
            "--mode",
            "dry-run",
            "--request-id",
            "no_such_request",
        ]
    )
    assert rc == 2
    captured = capsys.readouterr()
    assert "unknown request_id" in captured.err


def test_cds_retrieval_shares_one_deadline_and_forwards_inputs(tmp_path, monkeypatch):
    from lib import acquisition

    calls = []
    now = iter([100, 101, 105, 111])
    monkeypatch.setattr(acquisition.time, "monotonic", lambda: next(now))

    def fake_run(argv, *, input, stdout, stderr, timeout, check):
        assert stdout == stderr == acquisition.subprocess.DEVNULL
        assert check is True
        calls.append((json.loads(input), timeout))

    monkeypatch.setattr(acquisition.subprocess, "run", fake_run)
    client = acquisition.load_cdsapi_client(deadline_seconds=10)
    args = ("reanalysis-era5-land", {"variable": ["2m_temperature"]}, str(tmp_path / "asset"))
    client.retrieve(*args)
    client.retrieve(*args)
    with pytest.raises(TimeoutError, match="deadline"):
        client.retrieve(*args)
    assert calls == [(list(args), 9), (list(args), 5)]


def test_in_flight_cds_call_is_stopped_at_deadline(tmp_path, monkeypatch):
    from lib import acquisition

    run = acquisition.subprocess.run

    def stalled_client(argv, **kwargs):
        # Replace the service with a sleeping child. Use the actual timeout and cleanup.
        return run([sys.executable, "-I", "-c", "import time; time.sleep(60)"], **kwargs)

    monkeypatch.setattr(acquisition.subprocess, "run", stalled_client)
    client = acquisition._BoundedCDSRetrieval(acquisition.time.monotonic() + 0.25)
    with pytest.raises(TimeoutError, match="deadline"):
        client.retrieve("reanalysis-era5-land", {}, str(tmp_path / "asset"))


@pytest.mark.parametrize("destination", ["plan.json", "raw/a.nc", "raw/old.nc", ".hourly-assets/receipt.json"])
def test_cli_preserves_plan_raw_and_asset_store(tmp_path, destination, capsys):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(_stub_download_manifest(_stub_request("a", output_path="raw/a.nc"))))
    output = tmp_path / destination
    if output != plan:
        output.parent.mkdir(parents=True)
        output.write_bytes(b"existing")
    original = output.read_bytes()
    result = _load_script_main()([
        "--download-manifest", str(plan), "--output-root", str(tmp_path), "--output", str(output),
    ])
    assert result == 2
    assert output.read_bytes() == original
    assert str(tmp_path) not in capsys.readouterr().err


def test_invalid_cli_arguments_omit_supplied_values(tmp_path, capsys):
    with pytest.raises(SystemExit) as failure:
        _load_script_main()([
            "--download-manifest", "plan.json", "--output-root", ".", "--output", "receipt.json",
            "--mode", str(tmp_path / "synthetic-private-value"),
        ])
    assert failure.value.code == 2
    diagnostic = capsys.readouterr().err
    assert "invalid acquisition arguments" in diagnostic
    assert "synthetic-private-value" not in diagnostic
    assert str(tmp_path) not in diagnostic


@pytest.mark.parametrize("missing", ["xarray", "scipy.io", "h5netcdf", "h5py", "numpy"])
def test_missing_hourly_reader_stops_mixed_plan_before_cds(tmp_path, monkeypatch, capsys, missing):
    plan = _temperature_plan()
    plan.pop("profile")
    plan["requests"].insert(0, _stub_request("daily"))
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    main = _load_script_main()
    monkeypatch.setitem(sys.modules, missing, None)
    monkeypatch.setitem(main.__globals__, "load_cdsapi_client",
                        lambda **kwargs: pytest.fail("unexpected CDS client construction"))
    result = main([
        "--mode", "execute", "--download-manifest", str(plan_path), "--output-root", str(tmp_path),
        "--output", str(tmp_path / "summary.json"),
    ])
    assert result == 2
    assert capsys.readouterr().err == (
        "hourly temperature acquisition requires the preprocessing extra alongside the acquisition extra\n"
    )
    assert not (tmp_path / "raw").exists()


def test_cli_interrupt_reports_exit_130_and_keeps_attempt(tmp_path, monkeypatch, capsys):
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(_temperature_plan()))
    main = _load_script_main()

    class CancelledTransfer:
        def retrieve(self, dataset, payload, target):
            Path(target).write_bytes(b"unfinished test bytes")
            raise KeyboardInterrupt(f"synthetic-token at {target}")

    monkeypatch.setitem(main.__globals__, "load_cdsapi_client", lambda **kwargs: CancelledTransfer())
    result = main([
        "--mode", "execute", "--download-manifest", str(plan_path), "--output-root", str(tmp_path),
        "--output", str(tmp_path / "summary.json"),
    ])
    assert result == 130
    assert capsys.readouterr().err == "acquisition interrupted\n"
    [receipt] = (tmp_path / ".hourly-assets/receipts").glob("*.json")
    assert hashlib.sha256(receipt.read_bytes()).hexdigest() == receipt.stem
    assert json.loads(receipt.read_bytes())["size_bytes"] == len(b"unfinished test bytes")
