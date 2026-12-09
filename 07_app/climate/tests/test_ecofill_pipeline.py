"""Exercise the local hourly workflow through its public entry points."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import xarray as xr

from lib.download_plan import build_ecofill_manifest

PRODUCT = Path(__file__).resolve().parents[1]
DEMO = PRODUCT / "configs" / "ecofill_demo"
CLI = "10_prepare_ecofill_predictors.py"
RUNNER = "05_run_pipeline.py"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def cli(workdir, script, *args, success=True):
    result = subprocess.run(
        [sys.executable, "-B", PRODUCT / "scripts" / script, *args],
        cwd=workdir, capture_output=True, text=True, timeout=90,
    )
    if success:
        assert result.returncode == 0, (result.stderr, result.stdout)
    else:
        assert result.returncode != 0, result.stdout


@pytest.fixture
def example(tmp_path):
    return shutil.copytree(DEMO, tmp_path / "example")


def snapshot(folder):
    members = read(folder / "manifest.json")["members"]
    return {name: digest(folder / name) for name in ("manifest.json", *members)}


def requests_for_day(example, region, day):
    region["plan"].update(start_date=day.isoformat(), end_date=day.isoformat())
    return build_ecofill_manifest(
        region_manifest=read(example / region["region_manifest"]), region_manifest_path=Path(region["region_manifest"]),
        **dict(region["plan"], start_date=day, end_date=day),
        fit_start_date=None, fit_end_date=None, created_by="synthetic_example",
    )["requests"]


@pytest.mark.parametrize("scope,script,prefix,offset,pairs,origin,t_first", [
    ("application", CLI, ["run"], 4, 3, "supplied", 21.25),
    ("evaluation", RUNNER, ["--mode", "ecofill"], 2, 2, "ERA", 15.25),
])
def test_examples_plan_fit_and_reopen(example, tmp_path, scope, script, prefix, offset, pairs, origin, t_first):
    config = example / (scope + ".json")
    folder = tmp_path / "version"
    cli(tmp_path, script, *prefix, "--config", config, "--output", folder)
    manifest = read(folder / "manifest.json")
    cli(tmp_path, CLI, "validate", "--exchange", folder, "--scope", scope, "--version", manifest["version_id"])
    assert manifest["scope"] == scope
    receipt, = manifest["availability"]["requests"]["west"].values()
    raw = example / "synthetic_hourly.nc"
    assert receipt["sha256"] == digest(raw)
    assert receipt["missing_hours"] == 2
    assert receipt["service_lag_hours"] == 2
    fit = read(folder / "calibration.json")["targets"]["demo-target"]
    assert fit["scope"] == scope
    assert fit["pair_count"] == pairs
    assert fit["coefficients"] == [offset]
    table = pq.read_table(folder / "predictors.parquet").to_pydict()
    assert table["era_raw_c"] == [13.25, 13.375, None, None]
    assert table["E_c"] == [13.25 + offset, 13.375 + offset, None, None]
    assert table["T_c"][0] == t_first
    assert table["T_origin"][0] == origin
    assert all(table["E_c_cause"][i] for i in (2, 3))
    wrong = "evaluation" if scope == "application" else "application"
    cli(tmp_path, CLI, "validate", "--exchange", folder, "--scope", wrong, success=False)


def test_append_reads_prior_archive_and_pinned_fit_without_mutating_previous_version(example):
    cfg = read(example / "application.json")
    prior = example / "first"
    cli(example, CLI, "run", "--config", "application.json", "--output", prior)
    manifest = read(prior / "manifest.json")
    before = snapshot(prior)
    assert "calibration.json" in before and "predictors.parquet" in before
    assert any(n.startswith("raw/") for n in before)
    # The only copy of the January 2 hourly inputs now available is in the prior exchange.
    source = example / "synthetic_hourly.nc"
    with xr.open_dataset(source) as original:
        new = original.isel(valid_time=slice(0, 20)).load()
    new = new.assign_coords(valid_time=new.valid_time + np.timedelta64(2, "D"))
    new["t2m"] += 6  # Same series on January 3: 48 extra hours, 1/8 degree per hour.
    source.unlink()
    appended_raw = example / "new_hours.nc"
    new.to_netcdf(appended_raw, engine="scipy")
    region = cfg["regions"]["west"]
    request, = requests_for_day(example, region, date(2025, 1, 3))
    region["assets"] = {request["request_id"]: {"path": appended_raw.name, "sha256": digest(appended_raw)}}
    cfg["prior_exchange"] = {"path": "first", "version_id": manifest["version_id"]}
    cfg["availability"].update(acquired_utc="2025-01-04T00:00:00Z", limitation="Synthetic January 3 ends at 19 UTC.")
    target, = cfg["targets"]
    del target["fit"]
    target["saved_calibration_id"] = manifest["targets"]["demo-target"]["calibration_id"]
    target["query_utc"] = ["2025-01-03T03:00:00Z", "2025-01-03T23:00:00Z"]
    config = example / "append.json"
    config.write_text(json.dumps(cfg), encoding="utf-8")
    folder = example / "second"
    cli(example, CLI, "run", "--config", config, "--output", folder)
    cli(example, CLI, "validate", "--exchange", folder, "--scope", "application")
    next_manifest = read(folder / "manifest.json")
    assert next_manifest["version_id"] != manifest["version_id"]
    assert next_manifest["targets"]["demo-target"]["calibration_id"] == target["saved_calibration_id"]
    assert digest(folder / "calibration.json") == before["calibration.json"]
    raw_hashes = {v["sha256"] for n, v in next_manifest["members"].items() if n.startswith("raw/")}
    assert raw_hashes == {v for n, v in before.items() if n.startswith("raw/")} | {digest(appended_raw)}
    assert next_manifest["availability"]["requests"]["west"][request["request_id"]]["service_lag_hours"] == 4
    rows = pq.read_table(folder / "predictors.parquet").to_pydict()
    assert rows["E_c"] == [20.375, None]
    assert rows["T_lag24h_c"][0] == 17.375
    assert snapshot(prior) == before

    cli(example, CLI, "run", "--config", config, "--output", prior, success=False)
    assert snapshot(prior) == before
    for changes in ({"scope": "evaluation"}, {"prior_exchange": {"path": "first", "version_id": "wrong"}}):
        config.write_text(json.dumps(dict(cfg, **changes)), encoding="utf-8")
        cli(example, CLI, "run", "--config", config, "--output", "invalid", success=False)
        assert not (example / "invalid" / "manifest.json").exists()
    target["saved_calibration_id"] = "wrong-fit"
    config.write_text(json.dumps(cfg), encoding="utf-8")
    cli(example, CLI, "run", "--config", config, "--output", "wrong-fit", success=False)
    assert snapshot(prior) == before


def test_append_within_one_request_reuses_then_extends_its_archived_hours(example):
    config = example / "application.json"
    cfg = read(config)
    target, = cfg["targets"]
    target["query_utc"] = target["query_utc"][:2]
    config.write_text(json.dumps(cfg), encoding="utf-8")
    first = example / "first"
    cli(example, CLI, "run", "--config", config, "--output", first)
    before = snapshot(first)
    manifest = read(first / "manifest.json")
    region = cfg["regions"]["west"]
    request_id, = region["assets"]
    raw = example / "synthetic_hourly.nc"
    with xr.open_dataset(raw) as original:
        later = original.isel(valid_time=slice(-2, None)).load()
    later = later.assign_coords(valid_time=later.valid_time + np.timedelta64(2, "h"))
    later["t2m"] += 0.25
    raw.unlink()
    cfg["prior_exchange"] = {"path": "first", "version_id": manifest["version_id"]}
    del target["fit"]
    target["saved_calibration_id"] = manifest["targets"]["demo-target"]["calibration_id"]
    region["assets"] = {}
    target["query_utc"] = ["2025-01-02T21:00:00Z"]
    config.write_text(json.dumps(cfg), encoding="utf-8")
    saved = example / "saved"
    cli(example, CLI, "run", "--config", config, "--output", saved)
    assert pq.read_table(saved / "predictors.parquet")["E_c"].to_pylist() == [19.625]
    saved_manifest = read(saved / "manifest.json")
    assert saved_manifest["availability"]["requests"] == manifest["availability"]["requests"]
    assert saved_manifest["regions"] == manifest["regions"]
    saved_before = snapshot(saved)

    next_raw = example / "last_two_hours.nc"
    later.to_netcdf(next_raw, engine="scipy")
    cfg["prior_exchange"] = {"path": "saved", "version_id": saved_manifest["version_id"]}
    cfg["availability"].update(acquired_utc="2025-01-03T02:00:00Z", limitation="Final two synthetic hours supplied.")
    region["assets"] = {request_id: {"path": next_raw.name, "sha256": digest(next_raw)}}
    target["query_utc"] = ["2025-01-02T22:00:00Z", "2025-01-02T23:00:00Z"]
    config.write_text(json.dumps(cfg), encoding="utf-8")
    complete = example / "complete"
    cli(example, CLI, "run", "--config", config, "--output", complete)
    assert pq.read_table(complete / "predictors.parquet")["E_c"].to_pylist() == [19.75, 19.875]
    complete_manifest = read(complete / "manifest.json")
    raw_hashes = {v for n, v in before.items() if n.startswith("raw/")} | {digest(next_raw)}
    assert {v["sha256"] for n, v in complete_manifest["members"].items() if n.startswith("raw/")} == raw_hashes
    coverage = complete_manifest["availability"]["requests"]["west"][request_id]
    assert {v["sha256"] for v in coverage["responses"]} == raw_hashes
    assert coverage["available_hour_ranges"] == [["2025-01-01T00:00:00Z", "2025-01-02T23:00:00Z"]]
    assert coverage["missing_hours"] == 0
    assert coverage["service_lag_hours"] == 0
    assert snapshot(first) == before
    assert snapshot(saved) == saved_before


def synthetic_days(example, start, days):
    """Make daily grids with distinguishable temperatures for testing lag ancestry."""
    with xr.open_dataset(example / "synthetic_hourly.nc") as template:
        day = template.isel(valid_time=slice(0, 24)).load()
    dates = np.datetime64(start, "h") + np.arange(24 * days).astype("timedelta64[h]")
    pieces = []
    for i in range(days):
        part = day.assign_coords(valid_time=dates[i * 24:(i + 1) * 24]).copy(deep=True)
        part["t2m"].values.fill(273.15 + 10 + 6 * i)
        pieces.append(part)
    return pieces


@pytest.mark.parametrize("name_archived_input", [False, True])
def test_month_boundary_append_reuses_narrower_january_request(example, name_archived_input):
    config = example / "application.json"
    cfg = read(config)
    target, = cfg["targets"]
    region = cfg["regions"]["west"]
    pieces = synthetic_days(example, "2025-01-30", 3)
    jan, feb = example / "january.nc", example / "february.nc"
    xr.concat(pieces[:2], dim="valid_time").to_netcdf(jan, engine="scipy")
    pieces[2].to_netcdf(feb, engine="scipy")
    january_hash = digest(jan)
    old_request, = requests_for_day(example, region, date(2025, 1, 31))
    region["assets"] = {old_request["request_id"]: {"path": jan.name, "sha256": january_hash}}
    target["query_utc"] = ["2025-01-31T12:00:00Z"]
    target["reference"]["utc"] = [f"2025-01-31T{h:02d}:00:00Z" for h in range(3)]
    target["reference"]["values_c"] = [18, 18, 18]
    cfg["availability"].update(acquired_utc="2025-02-01T00:00:00Z", limitation="Synthetic January archive.")
    config.write_text(json.dumps(cfg), encoding="utf-8")
    first = example / "first"
    cli(example, CLI, "run", "--config", config, "--output", first)
    before = snapshot(first)
    old_manifest = read(first / "manifest.json")
    jan.unlink()

    narrow, february = requests_for_day(example, region, date(2025, 2, 1))
    assert narrow["request_id"] != old_request["request_id"]
    assert narrow["payload"]["day"] == ["31"]
    region["assets"] = {february["request_id"]: {"path": feb.name, "sha256": digest(feb)}}
    if name_archived_input:
        archived_name, = [name for name in old_manifest["members"] if name.startswith("raw/")]
        region["assets"][narrow["request_id"]] = {"path": f"first/{archived_name}", "sha256": january_hash}
    cfg["prior_exchange"] = {"path": "first", "version_id": old_manifest["version_id"]}
    cfg["availability"].update(acquired_utc="2025-02-02T00:00:00Z", limitation="Synthetic February archive.")
    del target["fit"]
    target["saved_calibration_id"] = old_manifest["targets"]["demo-target"]["calibration_id"]
    target["query_utc"] = ["2025-02-01T12:00:00Z"]
    config.write_text(json.dumps(cfg), encoding="utf-8")
    second = example / "second"
    cli(example, CLI, "run", "--config", config, "--output", second)
    next_manifest = read(second / "manifest.json")
    cli(example, CLI, "validate", "--exchange", second, "--scope", "application", "--version", next_manifest["version_id"])
    coverage = next_manifest["availability"]["requests"]["west"][narrow["request_id"]]
    assert coverage["expected_hours"] == 24
    assert coverage["missing_hours"] == 0
    assert coverage["available_hour_ranges"] == [["2025-01-31T00:00:00Z", "2025-01-31T23:00:00Z"]]
    assert {r["sha256"] for r in coverage.get("responses", [coverage])} == {january_hash}
    rows = pq.read_table(second / "predictors.parquet").to_pydict()
    assert rows["E_c"] == [24]
    assert rows["T_lag24h_c"] == [18]
    assert rows["calibration_id"] == [target["saved_calibration_id"]]
    assert next_manifest["regions"]["west"]["raw_hashes"] == sorted([january_hash, digest(feb)])
    assert digest(second / "calibration.json") == before["calibration.json"]
    assert snapshot(first) == before


def test_expanded_request_accepts_identical_archived_response_and_reports_missing_day(example):
    config = example / "application.json"
    cfg = read(config)
    target, = cfg["targets"]
    region = cfg["regions"]["west"]
    requests = requests_for_day(example, region, date(2025, 2, 1))
    january, february = requests
    inputs = {}
    for data, request in zip(synthetic_days(example, "2025-01-31", 2), requests, strict=True):
        path = example / (request["chunk_id"] + ".nc")
        data.to_netcdf(path, engine="scipy")
        inputs[request["request_id"]] = {"path": path.name, "sha256": digest(path)}
    region["assets"] = inputs
    target["reference"]["utc"] = [f"2025-02-01T{h:02d}:00:00Z" for h in range(3)]
    target["reference"]["values_c"] = [18, 18, 18]
    target["query_utc"] = ["2025-02-01T12:00:00Z"]
    cfg["availability"].update(acquired_utc="2025-02-02T00:00:00Z", limitation="Synthetic archive through February 1.")
    config.write_text(json.dumps(cfg), encoding="utf-8")
    first = example / "first"
    cli(example, CLI, "run", "--config", config, "--output", first)
    original = read(first / "manifest.json")
    before = snapshot(first)
    expanded, = requests_for_day(example, region, date(2025, 2, 2))
    request_id = expanded["request_id"]
    february_id = february["request_id"]
    assert request_id != february_id
    assert expanded["payload"]["day"] == ["01", "02"]
    feb_hash = inputs[february_id]["sha256"]
    archived, = [name for name, binding in original["members"].items()
                 if name.startswith("raw/") and binding["sha256"] == feb_hash]
    for binding in inputs.values():
        (example / binding["path"]).unlink()
    region["assets"] = {request_id: {"path": "first/" + archived, "sha256": feb_hash}}
    target["saved_calibration_id"] = original["targets"]["demo-target"]["calibration_id"]
    del target["fit"]
    cfg["availability"].update(acquired_utc="2025-02-03T00:00:00Z", limitation="February 2 has not arrived.")

    previous, pinned = first, original
    for hour, name in [(12, "expanded"), (13, "reused")]:
        cfg["prior_exchange"] = {"path": previous.name, "version_id": pinned["version_id"]}
        target["query_utc"] = [f"2025-02-02T{hour:02d}:00:00Z"]
        config.write_text(json.dumps(cfg), encoding="utf-8")
        hashes = snapshot(previous)
        out = example / name
        cli(example, CLI, "run", "--config", config, "--output", out)
        manifest = read(out / "manifest.json")
        cli(example, CLI, "validate", "--exchange", out, "--scope", "application", "--version", manifest["version_id"])
        receipts = manifest["availability"]["requests"]["west"]
        assert receipts[february_id] == original["availability"]["requests"]["west"][february_id]
        assert receipts[january["request_id"]] == original["availability"]["requests"]["west"][january["request_id"]]
        report = receipts[request_id]
        assert report["requested_dates"] == ["2025-02-01", "2025-02-02"]
        assert report["expected_hours"] == 48
        assert report["available_hours"] == 24
        assert report["missing_hours"] == 24
        assert report["service_lag_hours"] == 24
        assert report["available_hour_ranges"] == [["2025-02-01T00:00:00Z", "2025-02-01T23:00:00Z"]]
        assert sorted((r["source_request_id"], r["source_requested_dates"], r["sha256"]) for r in report["responses"]) == sorted([
            (february_id, ["2025-02-01"], feb_hash), (request_id, ["2025-02-01", "2025-02-02"], feb_hash),
        ])
        assert manifest["regions"] == original["regions"]
        rows = pq.read_table(out / "predictors.parquet").to_pydict()
        assert rows["era_raw_c"] == [None]
        assert rows["E_c"] == [None]
        assert rows["T_lag24h_c"] == [18]
        assert rows["calibration_id"] == [target["saved_calibration_id"]]
        assert snapshot(previous) == hashes
        assert snapshot(first) == before
        region["assets"] = {}
        previous, pinned = out, manifest


def test_reopening_rejects_an_incomplete_export(example):
    folder = example / "version"
    cli(example, CLI, "run", "--config", "application.json", "--output", folder)
    (folder / "predictors.parquet").unlink()
    cli(example, CLI, "validate", "--exchange", folder, "--scope", "application", success=False)
    (folder / "manifest.json").unlink()
    cli(example, CLI, "validate", "--exchange", folder, "--scope", "application", success=False)


def test_default_runner_keeps_daily_and_precipitation_stages(tmp_path):
    default = read(PRODUCT / "configs" / "rbmn_local.json")
    geometry = tmp_path / default["region"]["geometry_path"]
    geometry.parent.mkdir(parents=True)
    shutil.copyfile(DEMO / "region.geojson", geometry)
    cli(tmp_path, RUNNER)
    summary = read(tmp_path / default["run"]["pipeline_manifest_path"])
    assert summary["execution_status"] == "completed_dry_run"
    assert summary["succeeded_count"] == 8
    plan = read(tmp_path / default["run"]["download_manifest_path"])
    assert plan["requests"][0]["request_id"] == "era5_daily_stats__tmax__2000"
    assert {r["request_kind"] for r in plan["requests"]} == {"daily_statistics", "hourly_precipitation"}
