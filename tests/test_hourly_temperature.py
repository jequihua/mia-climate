"""Hourly temperature planning and acquisition, without contacting CDS."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from lib import acquisition, preprocessing
from lib.download_plan import (
    DownloadPlanError,
    build_download_manifest,
    build_hourly_temperature_requests,
    write_download_manifest,
)
from lib.regions import load_region_manifest
from lib.hourly_assets import inspect_hourly_asset


REPO_ROOT = Path(__file__).resolve().parent.parent
REGION_PATH = Path("runs/dev_region/region_manifest.json")


@pytest.fixture
def region_manifest():
    return load_region_manifest(REPO_ROOT / REGION_PATH)


def _plan(region_manifest, **kwargs):
    return build_download_manifest(
        region_manifest=region_manifest,
        region_manifest_path=REGION_PATH,
        start_year=2000,
        end_year=2001,
        **kwargs,
    )


def _load_script(filename):
    spec = importlib.util.spec_from_file_location(
        f"hourly_temperature_test_{Path(filename).stem}", REPO_ROOT / "scripts" / filename
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_hourly_temperature_payloads_cover_each_semester_and_hour(region_manifest):
    requests = build_hourly_temperature_requests(
        region_manifest=region_manifest, start_year=2000, end_year=2001
    )
    assert [r["request_id"] for r in requests] == [
        "era5_hourly_t2m__2000_H1", "era5_hourly_t2m__2000_H2",
        "era5_hourly_t2m__2001_H1", "era5_hourly_t2m__2001_H2",
    ]
    for request in requests:
        assert request["dataset"] == "reanalysis-era5-land"
        assert request["request_kind"] == "hourly_temperature"
        assert request["project_variables"] == ["t2m"]
        assert request["cds_variables"] == ["2m_temperature"]
        expected_months = range(1, 7) if request["chunk_id"] == "H1" else range(7, 13)
        assert request["payload"] == {
            "variable": ["2m_temperature"],
            "year": str(request["year"]),
            "month": [f"{m:02d}" for m in expected_months],
            "day": [f"{d:02d}" for d in range(1, 32)],
            "time": [f"{h:02d}:00" for h in range(24)],
            "data_format": "netcdf",
            "download_format": "unarchived",
            "area": region_manifest["bbox_north_west_south_east"],
        }
        assert request["output_path"] == (
            f"raw/era5_land/hourly_temperature/{request['year']}_{request['chunk_id']}.nc"
        )


@pytest.mark.parametrize("start,end", [(2001, 2000), (1800, 2000), (2000, 2101), (True, 2000)])
def test_hourly_temperature_rejects_invalid_years(region_manifest, start, end):
    with pytest.raises(DownloadPlanError):
        build_hourly_temperature_requests(
            region_manifest=region_manifest, start_year=start, end_year=end
        )


def test_hourly_temperature_requires_region_provenance():
    with pytest.raises(DownloadPlanError, match="missing required fields"):
        build_hourly_temperature_requests(region_manifest={}, start_year=2000, end_year=2000)


def test_default_plan_still_matches_canonical_bytes(tmp_path):
    region = tmp_path / REGION_PATH
    region.parent.mkdir(parents=True)
    shutil.copyfile(REPO_ROOT / REGION_PATH, region)
    subprocess.run(
        [sys.executable, "-B", REPO_ROOT / "scripts/01_plan_downloads.py",
         "--region-manifest", REGION_PATH, "--output", "default.json",
         "--start-year", "2000", "--end-year", "2024"],
        cwd=tmp_path, check=True,
    )
    expected = (REPO_ROOT / "runs/dev_region/download_manifest.json").read_bytes()
    actual = (tmp_path / "default.json").read_bytes()
    assert hashlib.sha256(expected).hexdigest() == "7615b1db3115ff18ab3c6629caae7e9dd575073afffaa761f6042de0aabe1d78"
    assert actual == expected
    requests = json.loads(actual)["requests"]
    assert len(requests) == 175
    assert [r["payload"] for r in requests] == [r["payload"] for r in json.loads(expected)["requests"]]


def test_opt_in_appends_requests_and_updates_shared_dataset_summary(region_manifest, tmp_path):
    default = _plan(region_manifest)
    extended = _plan(region_manifest, include_hourly_temperature=True)
    assert extended["requests"][:len(default["requests"])] == default["requests"]
    assert len(extended["requests"]) == 18  # (5 daily + 2 precipitation + 2 temperature) * 2
    assert extended["region_geometry_hash"] == region_manifest["geometry_hash"]
    assert extended["bbox_north_west_south_east"] == region_manifest["bbox_north_west_south_east"]
    assert extended["requires_network"] is False
    assert extended["download_execution_status"] == "planned_only"
    hourly = extended["datasets"]["reanalysis-era5-land"]
    assert hourly["request_count"] == 8
    assert hourly["project_variables"] == ["pr", "t2m"]
    assert hourly["cds_variables"] == ["total_precipitation", "2m_temperature"]
    assert hourly["request_kind"] == "hourly_precipitation_and_temperature"
    assert hourly["temperature_time_zone"] == "UTC"
    assert hourly["temperature_units"] == "K"
    for key in ("request_id", "output_path"):
        assert len({r[key] for r in extended["requests"]}) == len(extended["requests"])
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    write_download_manifest(first, extended)
    write_download_manifest(second, _plan(region_manifest, include_hourly_temperature=True))
    assert first.read_bytes() == second.read_bytes()


def test_opt_in_must_be_boolean(region_manifest):
    with pytest.raises(DownloadPlanError, match="must be a bool"):
        _plan(region_manifest, include_hourly_temperature="false")


def test_cli_plans_then_dry_runs_only_selected_hourly_temperature(tmp_path, monkeypatch, capsys):
    planner = _load_script("01_plan_downloads.py")
    acquirer = _load_script("02_download_era5_land.py")

    def unexpected_client():
        pytest.fail("dry-run must not create a CDS client")

    monkeypatch.setattr(acquirer, "load_cdsapi_client", unexpected_client)
    plan_path, acquisition_path = tmp_path / "plan.json", tmp_path / "acquisition.json"
    assert planner.main([
        "--region-manifest", str(REPO_ROOT / REGION_PATH), "--output", str(plan_path),
        "--start-year", "2000", "--end-year", "2000", "--include-hourly-temperature",
    ]) == 0
    assert "hourly_temperature" in capsys.readouterr().out
    assert len(json.loads(plan_path.read_text())["requests"]) == 9
    assert acquirer.main([
        "--download-manifest", str(plan_path), "--output", str(acquisition_path),
        "--output-root", str(tmp_path),
        "--request-id", "era5_hourly_t2m__2000_H1",
        "--request-id", "era5_hourly_t2m__2000_H2",
    ]) == 0
    manifest = json.loads(acquisition_path.read_text())
    assert manifest["planned_count"] == manifest["request_count"] == 2
    assert manifest["requires_network"] is False
    assert manifest["execution_status"] == "planned_only"
    assert all(r["status"] == "planned" for r in manifest["results"])
    assert not list(tmp_path.rglob("*.nc"))
    assert not (tmp_path / "raw").exists()


def test_acquisition_forwards_hourly_temperature_payloads_unchanged(region_manifest, tmp_path, monkeypatch):
    plan_path = tmp_path / "plan.json"
    region_manifest = dict(region_manifest, region_id="west_rbmnn", geometry_hash="sha256:" + "1" * 64,
                           bbox_north_west_south_east=[1.0, 2.0, 0.9, 2.1],
                           bbox_west_south_east_north=[2.0, 0.9, 2.1, 1.0])
    write_download_manifest(plan_path, _plan(region_manifest, include_hourly_temperature=True))
    requests = acquisition.select_requests(
        acquisition.load_download_manifest(plan_path)["requests"],
        request_ids=["era5_hourly_t2m__2000_H1", "era5_hourly_t2m__2000_H2"],
    )
    calls = []

    class Client:
        def retrieve(self, dataset, payload, target):
            calls.append((dataset, payload))
            start, end = ("2000-01-01", "2000-07-01") if payload["month"][0] == "01" else (
                "2000-07-01", "2001-01-01"
            )
            timestamps = np.arange(np.datetime64(start), np.datetime64(end), np.timedelta64(1, "h"))
            _temperatures(timestamps).to_netcdf(target, engine="h5netcdf")

    acquirer = _load_script("02_download_era5_land.py")
    monkeypatch.setattr(acquirer, "load_cdsapi_client", lambda **kwargs: Client())
    output = tmp_path / "acquisition.json"
    assert acquirer.main([
        "--download-manifest", str(plan_path), "--output", str(output),
        "--output-root", str(tmp_path), "--mode", "execute",
        "--request-id", "era5_hourly_t2m__2000_H1",
        "--request-id", "era5_hourly_t2m__2000_H2",
    ]) == 0
    assert calls == [(r["dataset"], r["payload"]) for r in requests]
    manifest = json.loads(output.read_text())
    assert manifest["downloaded_count"] == 2
    assert manifest["execution_status"] == "downloaded"


def _temperatures(timestamps):
    samples = np.full((2, len(timestamps), 2), 280.5, dtype="float32")
    samples[0, :, 0] = np.nan  # One coastal cell.
    return xr.Dataset(
        {"t2m": (("lon", "valid_time", "lat"), samples, {"units": "K"})},
        coords={"valid_time": timestamps,
                "lon": ("lon", [2.0, 2.1], {"units": "degrees_east"}),
                "lat": ("lat", [1.0, 0.9], {"units": "degrees_north"})},
    )


def _one_day_request():
    return {"dataset": "reanalysis-era5-land", "payload": {
        "variable": ["2m_temperature"], "year": "2024", "month": ["02"], "day": ["29"],
        "time": [f"{h:02d}:00" for h in range(24)], "area": [1.0, 2.0, 0.9, 2.1],
    }}


@pytest.mark.parametrize("engine,packaging", [("scipy", "netcdf3"), ("h5netcdf", "netcdf4")])
def test_inspect_packed_kelvin_nonstandard_dimension_order_and_missing_coastal_cell(tmp_path, engine, packaging):
    path = tmp_path / "input.part"
    hours = np.arange("2024-02-29", "2024-03-01", dtype="datetime64[h]")
    data = _temperatures(hours)
    data["t2m"].encoding.update(dtype="int16", _FillValue=-32768, scale_factor=0.1, add_offset=273.15)
    data.to_netcdf(path, engine=engine)
    report = inspect_hourly_asset(path, _one_day_request())
    assert report["packaging"] == packaging
    assert report["coverage"] == "complete"
    assert report["hour_ranges"] == [["2024-02-29T00:00:00Z", "2024-02-29T23:00:00Z"]]
    assert report["missing_values"] == 24
    assert report["missing_hours"] == 0
    assert report["service_lag_hours"] == 0


def _packed_day():
    hours = np.arange("2024-02-29", "2024-03-01", dtype="datetime64[h]")
    data = _temperatures(hours)
    codes = np.full(data.t2m.shape, 16, dtype=np.int16)
    for hour, code in ((0, 10), (1, 20), (4, 9), (5, 21), (7, 12), (8, -32768)):
        codes[:, hour, :] = code
    codes[0, 10, 0] = 12  # The remaining cells still supply hour 10.
    data["t2m"] = (data.t2m.dims, codes, {
        "units": "K", "scale_factor": -0.5, "add_offset": 290.0,
        "_FillValue": np.int16(-32768), "missing_value": np.int16(12),
    })
    return data


@pytest.mark.parametrize("bounds,unavailable", [
    ({"valid_range": np.array([10, 20], dtype="int16")}, {4, 5, 7, 8}),
    ({"valid_min": np.int16(10), "valid_max": np.int16(20)}, {4, 5, 7, 8}),
    ({"valid_min": np.int16(10)}, {4, 7, 8}),
    ({"valid_max": np.int16(20)}, {5, 7, 8}),
])
def test_packed_validity_bounds_apply_to_external_codes(tmp_path, bounds, unavailable):
    path = tmp_path / "temperature.nc"
    data = _packed_day()
    data.t2m.attrs.update(bounds)
    data.to_netcdf(path, engine="scipy")
    report = inspect_hourly_asset(path, _one_day_request())
    assert report["coverage"] == "partial"
    assert report["service_lag_hours"] == 0
    assert report["observed_hours"] == 24
    assert report["missing_hours"] == len(unavailable)
    assert report["missing_values"] == 4 * len(unavailable) + 1
    available = {
        hour for hour in range(24)
        if any(start <= f"2024-02-29T{hour:02d}:00:00Z" <= end
               for start, end in report["available_hour_ranges"])
    }
    assert available == set(range(24)) - unavailable


@pytest.mark.parametrize("bounds", [
    {"valid_range": [10, 15, 20]}, {"valid_range": [20, 10]},
    {"valid_min": [10, 11]}, {"valid_max": "unknown"}, {"valid_min": np.nan},
    {"valid_min": 20, "valid_max": 10}, {"valid_range": [10, 20], "valid_max": 19},
])
def test_reject_malformed_temperature_bounds(tmp_path, bounds):
    path = tmp_path / "temperature.nc"
    data = _packed_day()
    data.t2m.attrs.update(bounds)
    data.to_netcdf(path, engine="scipy")
    with pytest.raises(ValueError) as caught:
        inspect_hourly_asset(path, _one_day_request())
    assert str(tmp_path) not in str(caught.value)


def test_unsigned_packed_bounds_use_the_declared_external_domain(tmp_path):
    path = tmp_path / "unsigned.nc"
    data = _packed_day()
    variable = data.t2m
    variable.attrs.update(_Unsigned="true", valid_range=np.array([33000, 43000], "u2").view("i2"))
    variable.values[:] = np.array(40000, "u2").view("i2")
    variable.values[:, 7, :] = np.array(44000, "u2").view("i2")
    data.to_netcdf(path, engine="scipy")
    report = inspect_hourly_asset(path, _one_day_request())
    assert report["coverage"] == "partial"
    assert report["missing_hours"] == 1
    assert report["missing_values"] == 4


def test_declared_invalid_grid_center_cannot_establish_extent(tmp_path):
    path = tmp_path / "bad-grid.nc"
    data = _packed_day()
    data.lon.attrs["valid_max"] = 2.0
    data.to_netcdf(path, engine="scipy")
    with pytest.raises(ValueError, match="coordinate outside"):
        inspect_hourly_asset(path, _one_day_request())


def test_decoder_warning_does_not_expose_local_paths_on_stderr(tmp_path):
    path = tmp_path / "portable-test.nc"
    data = _packed_day()
    data.lat.attrs["missing_value"] = np.array([-99.0, -98.0])
    data.to_netcdf(path, engine="scipy")
    result = subprocess.run(
        [sys.executable, "-B", "-W", "always", "-c",
         "import json, sys\nfrom pathlib import Path\n"
         "from lib.hourly_assets import inspect_hourly_asset\n"
         "report = inspect_hourly_asset(Path(sys.argv[1]), json.loads(sys.argv[2]))\n"
         "print(json.dumps(report))",
         str(path), json.dumps(_one_day_request())],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    )
    assert json.loads(result.stdout)["missing_hours"] == 2
    for location in (tmp_path, REPO_ROOT, Path(xr.__file__).parent, Path(sys.prefix), Path(sys.base_prefix)):
        assert str(location) not in result.stderr


def test_inspect_separates_service_tail_from_interior_missing_hours(tmp_path):
    path = tmp_path / "partial.nc"
    hours = np.arange("2024-02-29", "2024-02-29T22", dtype="datetime64[h]")
    data = _temperatures(np.delete(hours, 9))
    data["t2m"].values[:, -1, :] = np.nan
    data.to_netcdf(path, engine="h5netcdf")
    report = inspect_hourly_asset(path, _one_day_request())
    assert report["coverage"] == "partial"
    assert report["expected_hours"] == 24
    assert report["observed_hours"] == 21
    assert report["missing_hours"] == 4
    assert report["service_lag_hours"] == 2
    assert report["first_utc"] == "2024-02-29T00:00:00Z"
    assert report["last_utc"] == "2024-02-29T21:00:00Z"
    assert report["hour_ranges"] == [
        ["2024-02-29T00:00:00Z", "2024-02-29T08:00:00Z"],
        ["2024-02-29T10:00:00Z", "2024-02-29T21:00:00Z"],
    ]
    assert report["available_hour_ranges"] == [
        ["2024-02-29T00:00:00Z", "2024-02-29T08:00:00Z"],
        ["2024-02-29T10:00:00Z", "2024-02-29T20:00:00Z"],
    ]


def test_all_fill_day_reports_unavailable_temperatures_without_service_lag(tmp_path):
    path = tmp_path / "temperature.nc"
    data = _temperatures(np.arange("2024-02-29", "2024-03-01", dtype="datetime64[h]"))
    data["t2m"].values[:] = np.nan
    data.to_netcdf(path, engine="scipy")
    report = inspect_hourly_asset(path, _one_day_request())
    assert report["coverage"] == "partial"
    assert report["available_hour_ranges"] == []
    assert report["missing_hours"] == 24
    assert report["service_lag_hours"] == 0


@pytest.mark.parametrize("clock_attrs", [{"standard_name": "time"}, {"axis": "T"}])
@pytest.mark.parametrize("methods,instantaneous", [
    ("t: mean", False), ("step: maximum", False), ("time: mean", False),
    ("valid_time: sum", False), ("t: lon: mean", False), ("lat: t: mean", False),
    ("lat: mean (interval: 0.1 degrees) t: point", True),
    ("t: lon: point lat: mean (comment: time: mean in another product)", True),
    ("event_time: mean step: point", True),
])
def test_cf_cell_methods_follow_time_coordinate_and_dimension(tmp_path, clock_attrs, methods, instantaneous):
    path = tmp_path / "temperature.nc"
    hours = np.arange("2024-02-29", "2024-03-01", dtype="datetime64[h]")
    data = _temperatures(hours).rename_dims(valid_time="step").rename_vars(valid_time="t")
    data["t"].attrs.update(clock_attrs)
    data["t2m"].attrs["cell_methods"] = methods
    data.to_netcdf(path, engine="scipy")
    if instantaneous:
        assert inspect_hourly_asset(path, _one_day_request())["coverage"] == "complete"
    else:
        with pytest.raises(ValueError, match="instantaneous air temperature"):
            inspect_hourly_asset(path, _one_day_request())


@pytest.mark.parametrize("longitudes,valid", [
    ([270.2, 270.3], True), ([270.3, 270.2], True), ([270.21, 270.3], False),
    ([270.2, 270.2], False), ([270.2, 270.4], False),
])
def test_float32_longitudes_compare_native_grid_centers(tmp_path, longitudes, valid):
    path = tmp_path / "temperature.nc"
    hours = np.arange("2024-02-29", "2024-03-01", dtype="datetime64[h]")
    data = _temperatures(hours).assign_coords(lon=np.array(longitudes, dtype="float32"))
    data.to_netcdf(path, engine="scipy")
    request = _one_day_request()
    request["payload"]["area"] = [1.0, -89.8, 0.9, -89.7]
    if valid:
        assert inspect_hourly_asset(path, request)["coverage"] == "complete"
    else:
        with pytest.raises(ValueError, match="off the ERA5-Land grid|discontinuous"):
            inspect_hourly_asset(path, request)


@pytest.mark.parametrize("defect", [
    "wrong_var", "celsius", "duplicate_time", "wrong_date", "subhour", "shifted_grid",
    "missing_edge", "bad_dimension", "bad_axis_units", "infinity", "corrupt", "zip",
])
def test_reject_invalid_temperature_assets(tmp_path, defect):
    path = tmp_path / "temperature.nc"
    stamps = np.arange("2024-02-29", "2024-03-01", dtype="datetime64[h]")
    data = _temperatures(stamps)
    if defect == "wrong_var":
        data = data.rename(t2m="temperature")
    elif defect == "celsius":
        data["t2m"].attrs["units"] = "degC"
    elif defect == "duplicate_time":
        data = data.assign_coords(valid_time=np.append(stamps[:-1], stamps[-2]))
    elif defect == "wrong_date":
        data = data.assign_coords(valid_time=stamps + np.timedelta64(1, "D"))
    elif defect == "subhour":
        data = data.assign_coords(valid_time=stamps + np.timedelta64(30, "m"))
    elif defect == "shifted_grid":
        data = data.assign_coords(lat=data.lat + 0.1)
    elif defect == "missing_edge":
        data = data.isel(lon=slice(0, 1))
    elif defect == "bad_dimension":
        data = data.expand_dims(level=[1])
    elif defect == "bad_axis_units":
        data.lat.attrs["units"] = "metres"
    elif defect == "infinity":
        data["t2m"].values[0, 0, 1] = np.inf
    if defect in ("zip", "corrupt"):
        path.write_bytes(b"PK\x03\x04" if defect == "zip" else b"truncated")
    else:
        data.to_netcdf(path, engine="h5netcdf")
    with pytest.raises(ValueError) as caught:
        inspect_hourly_asset(path, _one_day_request())
    assert str(tmp_path) not in str(caught.value)


@pytest.mark.parametrize("mode", ["dry-run", "execute"])
def test_hourly_temperature_is_deferred_by_daily_preprocessing(region_manifest, tmp_path, monkeypatch, mode):
    import xarray as xr

    def unexpected_open(*args, **kwargs):
        pytest.fail("daily preprocessing must not open hourly temperature files")

    monkeypatch.setattr(xr, "open_dataset", unexpected_open)
    requests = build_hourly_temperature_requests(
        region_manifest=region_manifest, start_year=2000, end_year=2000
    )
    joined = [
        {"request": r, "result": {
            "request_id": r["request_id"], "status": "downloaded",
            "target_path": str(tmp_path / r["output_path"]),
        }} for r in requests
    ]
    if mode == "execute":
        results = preprocessing.execute_results(joined, output_root=tmp_path, region_geojson={})
    else:
        results = preprocessing.plan_results(joined, output_root=tmp_path)
    assert len(results) == 2
    assert all(r.status == "deferred" for r in results)
    assert all(r.reason == "unsupported_request_kind:hourly_temperature" for r in results)
    assert not (tmp_path / "intermediate").exists()
