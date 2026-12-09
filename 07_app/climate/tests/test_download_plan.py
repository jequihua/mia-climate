"""Tests for ``lib.download_plan`` and ``scripts/01_plan_downloads.py``."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from lib.download_plan import (
    DAILY_STATISTICS_DATASET,
    DAILY_STATISTICS_FREQUENCY,
    DAILY_STATISTICS_TIME_ZONE,
    DAILY_STATISTIC_VARIABLES,
    DAYS,
    HOURLY_PRECIPITATION_CDS_VARIABLE,
    HOURLY_PRECIPITATION_DATASET,
    HOURLY_PRECIPITATION_DATA_FORMAT,
    HOURLY_PRECIPITATION_DOWNLOAD_FORMAT,
    HOURLY_PRECIPITATION_PROJECT_VARIABLE,
    HOURS,
    MONTHS,
    DownloadPlanError,
    build_daily_statistics_requests,
    build_download_manifest,
    build_hourly_precipitation_requests,
    plan_downloads,
    validate_year_range,
    write_download_manifest,
)
from lib.regions import RegionValidationError, load_region_manifest


REPO_ROOT = Path(__file__).resolve().parent.parent
RBMN_REGION_MANIFEST = REPO_ROOT / "runs" / "dev_region" / "region_manifest.json"

EXPECTED_RBMN_BBOX_NWSE = [
    22.573077683788142,
    -105.70053541497737,
    21.741759030754736,
    -105.2937762317876,
]
EXPECTED_RBMN_GEOMETRY_HASH = (
    "sha256:832f37d3d07aef95203f7b03b21b6f4bc8b2bcc8ee0c290f8088bc9bf82748cb"
)


def _stub_region_manifest(**overrides) -> dict:
    base = {
        "region_id": "rbmn",
        "geometry_path": "01_data/case_studies/rbmn.geojson",
        "geometry_type": "MultiPolygon",
        "feature_count": 1,
        "source_crs": "urn:ogc:def:crs:OGC:1.3:CRS84",
        "normalized_crs": "EPSG:4326",
        "bbox_west_south_east_north": [
            -105.70053541497737,
            21.741759030754736,
            -105.2937762317876,
            22.573077683788142,
        ],
        "bbox_north_west_south_east": list(EXPECTED_RBMN_BBOX_NWSE),
        "clip_policy": "polygon",
        "geometry_hash": EXPECTED_RBMN_GEOMETRY_HASH,
        "created_by": "tests",
    }
    base.update(overrides)
    return base


# --- year range -----------------------------------------------------------


def test_validate_year_range_inclusive_ok():
    assert validate_year_range(2000, 2024) == (2000, 2024)
    assert validate_year_range(2000, 2000) == (2000, 2000)


def test_validate_year_range_rejects_inverted_range():
    with pytest.raises(DownloadPlanError, match="must be <= end_year"):
        validate_year_range(2024, 2000)


def test_validate_year_range_rejects_out_of_window():
    with pytest.raises(DownloadPlanError, match="outside the plannable window"):
        validate_year_range(1800, 2024)
    with pytest.raises(DownloadPlanError, match="outside the plannable window"):
        validate_year_range(2000, 2200)


def test_validate_year_range_rejects_booleans():
    with pytest.raises(DownloadPlanError, match="start_year must be an int"):
        validate_year_range(True, 2024)
    with pytest.raises(DownloadPlanError, match="end_year must be an int"):
        validate_year_range(2000, False)


# --- region manifest loading ---------------------------------------------


def test_load_region_manifest_round_trips_canonical_fields():
    data = load_region_manifest(RBMN_REGION_MANIFEST)
    assert data["region_id"] == "rbmn"
    assert data["bbox_north_west_south_east"] == EXPECTED_RBMN_BBOX_NWSE
    assert data["geometry_hash"] == EXPECTED_RBMN_GEOMETRY_HASH


def test_load_region_manifest_rejects_missing_fields(tmp_path: Path):
    bad = tmp_path / "incomplete.json"
    bad.write_text(json.dumps({"region_id": "x"}), encoding="utf-8")
    with pytest.raises(RegionValidationError, match="missing required fields"):
        load_region_manifest(bad)


def test_load_region_manifest_rejects_missing_file(tmp_path: Path):
    with pytest.raises(RegionValidationError, match="not found"):
        load_region_manifest(tmp_path / "missing.json")


def test_load_region_manifest_rejects_malformed_bbox(tmp_path: Path):
    manifest = _stub_region_manifest(bbox_north_west_south_east=[1.0, 2.0, 3.0])
    bad = tmp_path / "bad_bbox.json"
    bad.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RegionValidationError, match="4-element list"):
        load_region_manifest(bad)


# --- daily statistics requests -------------------------------------------


def test_daily_statistics_request_count_is_five_variables_per_year():
    manifest = _stub_region_manifest()
    requests = build_daily_statistics_requests(
        region_manifest=manifest, start_year=2000, end_year=2002
    )
    assert len(requests) == len(DAILY_STATISTIC_VARIABLES) * 3
    assert {r["dataset"] for r in requests} == {DAILY_STATISTICS_DATASET}
    assert {r["request_kind"] for r in requests} == {"daily_statistics"}
    request_ids = {r["request_id"] for r in requests}
    assert "era5_daily_stats__tmax__2000" in request_ids
    assert "era5_daily_stats__v10m__2002" in request_ids


def test_daily_statistics_payload_carries_legacy_metadata_and_bbox():
    manifest = _stub_region_manifest()
    requests = build_daily_statistics_requests(
        region_manifest=manifest, start_year=2000, end_year=2000
    )
    payloads_by_id = {r["request_id"]: r["payload"] for r in requests}
    tmax_payload = payloads_by_id["era5_daily_stats__tmax__2000"]
    assert tmax_payload["variable"] == ["2m_temperature"]
    assert tmax_payload["daily_statistic"] == "daily_maximum"
    assert tmax_payload["year"] == "2000"
    assert tmax_payload["month"] == list(MONTHS)
    assert tmax_payload["day"] == list(DAYS)
    assert tmax_payload["frequency"] == DAILY_STATISTICS_FREQUENCY
    assert tmax_payload["time_zone"] == DAILY_STATISTICS_TIME_ZONE
    assert tmax_payload["area"] == EXPECTED_RBMN_BBOX_NWSE
    tmean_payload = payloads_by_id["era5_daily_stats__tmean__2000"]
    assert tmean_payload["daily_statistic"] == "daily_mean"
    u_payload = payloads_by_id["era5_daily_stats__u10m__2000"]
    assert u_payload["variable"] == ["10m_u_component_of_wind"]
    assert u_payload["daily_statistic"] == "daily_mean"


def test_daily_statistics_output_paths_are_per_variable_per_year():
    manifest = _stub_region_manifest()
    requests = build_daily_statistics_requests(
        region_manifest=manifest, start_year=2000, end_year=2000
    )
    output_paths = {r["output_path"] for r in requests}
    assert "raw/era5_land/daily_statistics/tmax/2000.nc" in output_paths
    assert "raw/era5_land/daily_statistics/v10m/2000.nc" in output_paths


def test_daily_statistics_rejects_incomplete_region_manifest():
    bad = {"region_id": "rbmn"}
    with pytest.raises(DownloadPlanError, match="missing required fields"):
        build_daily_statistics_requests(
            region_manifest=bad, start_year=2000, end_year=2000
        )


# --- hourly precipitation requests ---------------------------------------


def test_hourly_precipitation_request_count_is_two_per_year():
    manifest = _stub_region_manifest()
    requests = build_hourly_precipitation_requests(
        region_manifest=manifest, start_year=2000, end_year=2002
    )
    assert len(requests) == 3 * 2
    assert {r["dataset"] for r in requests} == {HOURLY_PRECIPITATION_DATASET}
    assert {r["request_kind"] for r in requests} == {"hourly_precipitation"}
    chunk_ids = {r["chunk_id"] for r in requests}
    assert chunk_ids == {"H1", "H2"}


def test_hourly_precipitation_payload_uses_full_hour_grid_and_bbox():
    manifest = _stub_region_manifest()
    requests = build_hourly_precipitation_requests(
        region_manifest=manifest, start_year=2000, end_year=2000
    )
    by_id = {r["request_id"]: r for r in requests}
    h1 = by_id["era5_hourly_pr__2000_H1"]
    assert h1["project_variables"] == [HOURLY_PRECIPITATION_PROJECT_VARIABLE]
    assert h1["cds_variables"] == [HOURLY_PRECIPITATION_CDS_VARIABLE]
    assert h1["payload"]["variable"] == [HOURLY_PRECIPITATION_CDS_VARIABLE]
    assert h1["payload"]["year"] == "2000"
    assert h1["payload"]["month"] == ["01", "02", "03", "04", "05", "06"]
    assert h1["payload"]["day"] == list(DAYS)
    assert h1["payload"]["time"] == list(HOURS)
    assert h1["payload"]["data_format"] == HOURLY_PRECIPITATION_DATA_FORMAT
    assert h1["payload"]["download_format"] == HOURLY_PRECIPITATION_DOWNLOAD_FORMAT
    assert h1["payload"]["area"] == EXPECTED_RBMN_BBOX_NWSE
    h2 = by_id["era5_hourly_pr__2000_H2"]
    assert h2["payload"]["month"] == ["07", "08", "09", "10", "11", "12"]
    assert h2["output_path"] == "raw/era5_land/hourly_precipitation/2000_H2.nc"


# --- whole download manifest ---------------------------------------------


def test_build_download_manifest_carries_region_provenance():
    manifest = build_download_manifest(
        region_manifest=_stub_region_manifest(),
        region_manifest_path=Path("runs/dev_region/region_manifest.json"),
        start_year=2000,
        end_year=2000,
        created_by="tests",
    )
    assert manifest["manifest_type"] == "era5_land_download_plan"
    assert manifest["region_id"] == "rbmn"
    assert manifest["region_geometry_hash"] == EXPECTED_RBMN_GEOMETRY_HASH
    assert manifest["bbox_north_west_south_east"] == EXPECTED_RBMN_BBOX_NWSE
    assert manifest["start_year"] == 2000
    assert manifest["end_year"] == 2000
    assert manifest["requires_network"] is False
    assert manifest["download_execution_status"] == "planned_only"
    assert manifest["region_manifest_path"] == "runs/dev_region/region_manifest.json"
    assert manifest["created_by"] == "tests"
    daily = manifest["datasets"][DAILY_STATISTICS_DATASET]
    precip = manifest["datasets"][HOURLY_PRECIPITATION_DATASET]
    assert daily["request_count"] == len(DAILY_STATISTIC_VARIABLES)
    assert precip["request_count"] == 2


def test_canonical_rbmn_download_manifest_matches_region_manifest_bbox():
    manifest = plan_downloads(
        region_manifest_path=RBMN_REGION_MANIFEST,
        output_path=Path("runs/dev_region/download_manifest.json"),
        start_year=2000,
        end_year=2024,
        created_by="tests",
    )
    assert manifest["bbox_north_west_south_east"] == EXPECTED_RBMN_BBOX_NWSE
    assert manifest["region_geometry_hash"] == EXPECTED_RBMN_GEOMETRY_HASH
    assert manifest["start_year"] == 2000 and manifest["end_year"] == 2024
    assert manifest["datasets"][DAILY_STATISTICS_DATASET]["request_count"] == (
        len(DAILY_STATISTIC_VARIABLES) * 25
    )
    assert manifest["datasets"][HOURLY_PRECIPITATION_DATASET]["request_count"] == 25 * 2
    project_variables = {
        v
        for request in manifest["requests"]
        for v in request["project_variables"]
    }
    assert project_variables == {"tmax", "tmin", "tmean", "u10m", "v10m", "pr"}


def test_write_download_manifest_is_deterministic(tmp_path: Path):
    manifest = build_download_manifest(
        region_manifest=_stub_region_manifest(),
        region_manifest_path=Path("runs/dev_region/region_manifest.json"),
        start_year=2000,
        end_year=2001,
        created_by="tests",
    )
    a = tmp_path / "a" / "download_manifest.json"
    b = tmp_path / "b" / "download_manifest.json"
    write_download_manifest(a, manifest)
    write_download_manifest(b, manifest)
    assert a.read_bytes() == b.read_bytes()
    loaded = json.loads(a.read_text(encoding="utf-8"))
    assert loaded["download_execution_status"] == "planned_only"


# --- script smoke --------------------------------------------------------


def _load_script_main():
    import importlib.util

    script_path = REPO_ROOT / "scripts" / "01_plan_downloads.py"
    spec = importlib.util.spec_from_file_location("plan_downloads_script", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main


def test_script_main_writes_canonical_download_manifest(tmp_path: Path, capsys):
    main = _load_script_main()
    output = tmp_path / "download_manifest.json"
    rc = main(
        [
            "--region-manifest",
            str(RBMN_REGION_MANIFEST),
            "--output",
            str(output),
            "--start-year",
            "2000",
            "--end-year",
            "2024",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "wrote download plan" in captured.out
    assert "planned_only" in captured.out
    loaded = json.loads(output.read_text(encoding="utf-8"))
    assert loaded["bbox_north_west_south_east"] == EXPECTED_RBMN_BBOX_NWSE
    assert loaded["region_geometry_hash"] == EXPECTED_RBMN_GEOMETRY_HASH
    assert loaded["requires_network"] is False
    assert loaded["download_execution_status"] == "planned_only"


def test_script_main_returns_error_for_missing_region_manifest(tmp_path: Path, capsys):
    main = _load_script_main()
    rc = main(
        [
            "--region-manifest",
            str(tmp_path / "missing.json"),
            "--output",
            str(tmp_path / "out.json"),
            "--start-year",
            "2000",
            "--end-year",
            "2024",
        ]
    )
    assert rc == 2
    captured = capsys.readouterr()
    assert "download planning failed" in captured.err


def test_script_main_returns_error_for_inverted_year_range(tmp_path: Path, capsys):
    main = _load_script_main()
    rc = main(
        [
            "--region-manifest",
            str(RBMN_REGION_MANIFEST),
            "--output",
            str(tmp_path / "out.json"),
            "--start-year",
            "2024",
            "--end-year",
            "2000",
        ]
    )
    assert rc == 2
    captured = capsys.readouterr()
    assert "download planning failed" in captured.err


def _synthetic_region(tmp_path, region_id="west_rbmnn", box=(2, 1, 1, 2)):
    north, west, south, east = box
    digest = hashlib.sha256(json.dumps(box).encode()).hexdigest()
    region = _stub_region_manifest(
        region_id=region_id,
        geometry_path=f"{region_id}.geojson",
        geometry_hash=f"sha256:{digest}",
        bbox_north_west_south_east=list(box),
        bbox_west_south_east_north=[west, south, east, north],
    )
    path = tmp_path / "region.json"
    path.write_text(json.dumps(region), encoding="utf-8")
    return path


def _ecofill_plan(tmp_path, region_path, start, end, *options):
    output = tmp_path / "plan.json"
    assert _load_script_main()([
        "--region-manifest", str(region_path), "--output", str(output),
        "--profile", "ecofill-t2m", "--start-date", start, "--end-date", end,
        *options,
    ]) == 0
    return json.loads(output.read_text(encoding="utf-8"))


def _requested_days(requests):
    days = []
    for request in requests:
        payload = request["payload"]
        days.extend(
            date(int(payload["year"]), int(month), int(day))
            for month in payload["month"] for day in payload["day"]
        )
    return sorted(days)


def test_ecofill_cli_plans_two_regions_and_an_append_exactly_once(tmp_path):
    ids, paths = set(), set()
    for label, box in [("west_rbmnn", (2, 1, 1, 2)), ("east_rbrl_redb", (2, 3, 1, 4))]:
        region = _synthetic_region(tmp_path, label, box)
        requests = []
        for start, end in [("2023-12-30", "2024-03-02"), ("2024-03-03", "2024-03-04")]:
            plan = _ecofill_plan(tmp_path, region, start, end, "--lag-hours", "0")
            assert plan["region_id"] == label
            assert plan["fit_window"] is None
            assert plan["query_window"]["start_date"] == start
            assert plan["query_window"]["end_date"] == end
            first, last = date.fromisoformat(start), date.fromisoformat(end)
            assert _requested_days(plan["requests"]) == [
                first + timedelta(days=i) for i in range((last - first).days + 1)
            ]
            requests.extend(plan["requests"])
        for request in requests:
            assert request["request_id"] not in ids
            ids.add(request["request_id"])
            assert request["output_path"] not in paths
            paths.add(request["output_path"])
            assert request["dataset"] == "reanalysis-era5-land"
            assert request["request_kind"] == "hourly_temperature"
            assert request["payload"]["variable"] == ["2m_temperature"]
            assert request["payload"]["time"] == [f"{hour:02d}:00" for hour in range(24)]
            assert request["payload"]["area"] == list(box)


def test_ecofill_request_identity_binds_region_and_payload(tmp_path):
    def request(label, box):
        region = _synthetic_region(tmp_path, label, box)
        return _ecofill_plan(
            tmp_path, region, "2024-10-10", "2024-10-10", "--lag-hours", "0"
        )["requests"][0]

    original = request("west_rbmnn", (2, 1, 1, 2))
    assert request("west_rbmnn", (2, 1, 1, 2)) == original
    for changed in [request("east_rbrl_redb", (2, 1, 1, 2)), request("west_rbmnn", (2, 3, 1, 4))]:
        assert changed["request_id"] != original["request_id"]
        assert changed["output_path"] != original["output_path"]


@pytest.mark.parametrize("options,first_hour,last_hour", [
    ([], "2024-02-29T00:00:00Z", "2024-03-02T23:00:00Z"),
    (["--exterior-hour"], "2024-02-29T00:00:00Z", "2024-03-03T00:00:00Z"),
    (["--cadence-minutes", "30"], "2024-02-29T00:00:00Z", "2024-03-03T00:00:00Z"),
    (["--alignment", "left_mean"], "2024-02-29T00:00:00Z", "2024-03-03T00:00:00Z"),
    (["--alignment", "end_mean"], "2024-02-28T23:00:00Z", "2024-03-02T23:00:00Z"),
    (["--fit-start-date", "2024-02-27", "--fit-end-date", "2024-03-04", "--exterior-hour"],
     "2024-02-27T00:00:00Z", "2024-03-05T00:00:00Z"),
])
def test_ecofill_reports_query_and_exact_hourly_support(tmp_path, options, first_hour, last_hour):
    plan = _ecofill_plan(tmp_path, _synthetic_region(tmp_path), "2024-03-01", "2024-03-02", *options)
    assert plan["query_window"]["start_date"] == "2024-03-01"
    assert plan["query_window"]["end_date"] == "2024-03-02"
    if "--fit-start-date" in options:
        assert plan["fit_window"]["start_date"] == "2024-02-27"
        assert plan["fit_window"]["end_date"] == "2024-03-04"
    [raw] = plan["raw_windows"]
    assert raw["start_utc"].endswith("Z") and raw["end_utc"].endswith("Z")
    assert datetime.fromisoformat(raw["start_utc"]) == datetime.fromisoformat(first_hour)
    assert datetime.fromisoformat(raw["end_utc"]) == datetime.fromisoformat(last_hour)
    first, last = date.fromisoformat(first_hour[:10]), date.fromisoformat(last_hour[:10])
    assert _requested_days(plan["requests"]) == [
        first + timedelta(days=i) for i in range((last - first).days + 1)
    ]


def test_disjoint_fit_and_prediction_report_only_required_hours(tmp_path, capsys):
    plan = _ecofill_plan(tmp_path, _synthetic_region(tmp_path), "2024-03-01", "2024-03-01",
                         "--fit-start-date", "2024-01-01", "--fit-end-date", "2024-01-01",
                         "--lag-hours", "0")
    expected = [
        {"start_utc": f"2024-{month}-01T00:00:00Z", "end_utc": f"2024-{month}-01T23:00:00Z"}
        for month in ("01", "03")
    ]
    assert plan["raw_windows"] == expected
    assert _requested_days(plan["requests"]) == [date(2024, 1, 1), date(2024, 3, 1)]
    raw_lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("required raw")]
    assert raw_lines == [
        f"required raw hours (UTC): {window['start_utc']} through {window['end_utc']}"
        for window in expected
    ]


@pytest.mark.parametrize("options", [
    ["--start-year", "2024", "--end-year", "2024"],
    ["--include-hourly-temperature"],
    ["--fit-start-date", "2024-02-01"],
    ["--fit-end-date", "2024-02-28"],
    ["--fit-start-date", "2024-03-02", "--fit-end-date", "2024-02-28"],
])
def test_ecofill_cli_refuses_incompatible_options(tmp_path, options):
    output = tmp_path / "plan.json"
    result = subprocess.run([
        sys.executable, "-B", REPO_ROOT / "scripts/01_plan_downloads.py",
        "--region-manifest", str(_synthetic_region(tmp_path)), "--output", str(output),
        "--profile", "ecofill-t2m", "--start-date", "2024-03-01", "--end-date", "2024-03-01",
        *options,
    ], capture_output=True)
    assert result.returncode == 2, result.stderr
    assert not output.exists()
