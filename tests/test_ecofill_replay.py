"""Synthetic controls for the offline M029 replay. No archive access is required."""

import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import xarray as xr

from lib.ecofill_v2.alignment import align_grids
from lib.ecofill_v2.correction import correct_grids
from .test_v2_correction import ENGINE, EPOCH, HOUR, REF_ID, admit, encoded, iso, observation, request_config, saved_record


def _grib_case(tmp_path, change="none"):
    region = tmp_path / "synthetic-region"
    region.mkdir()
    path = region / "raw.nc"
    times = np.array(["2024-01-01T00", "2024-01-01T01"], dtype="datetime64[h]")
    attrs = dict(units="K", standard_name="unknown", GRIB_shortName="2t", GRIB_paramId=167, GRIB_stepType="instant")
    if change == "parameter":
        attrs["GRIB_paramId"] = 168
    elif change == "step":
        attrs["GRIB_stepType"] = "avg"
    values = np.array([[[303.0, 273.25]], [[304.0, 275.0]]], dtype=np.float32)
    cube = xr.DataArray(values, dims=("valid_time", "latitude", "longitude"),
                        coords=dict(valid_time=times, latitude=[10.0], longitude=[30.0, 30.1]), attrs=attrs)
    cube.transpose("longitude", "valid_time", "latitude").to_dataset(name="t2m").to_netcdf(path, engine="h5netcdf")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    member = dict(path=path.relative_to(tmp_path).as_posix(), sha256=digest, hourly_samples=2,
                  start_utc=iso(EPOCH), end_utc=iso(EPOCH + HOUR))
    index = dict(era_archives=[member], geography={"sha256": "a" * 64})
    geography = dict(region=region.name, status="mapped", latitude_index=0, longitude_index=1,
                     latitude=10.0, longitude=30.0 if change == "cell" else 30.1)
    case = dict(station="test-station", reference_id=REF_ID, geography=geography)
    return index, case


@pytest.mark.parametrize("change", ["none", "parameter", "step", "cell"])
def test_frozen_grib_cell_requires_archived_identity_and_geography(tmp_path, change):
    from lib.ecofill_replay import _frozen_cell

    index, case = _grib_case(tmp_path, change)
    member, = index["era_archives"]
    digest = member["sha256"]

    if change != "none":
        with pytest.raises(ValueError):
            _frozen_cell(tmp_path, index, case, "test-map")
        return
    extracted, mapping = _frozen_cell(tmp_path, index, case, "test-map")
    assert extracted["utc"] == ["2024-01-01T00:00:00Z", "2024-01-01T01:00:00Z"]
    assert extracted["era_raw_c"]["test-map"] == pytest.approx([0.1, 1.85], rel=0, abs=1e-10)
    assert mapping["grid_index"] == [0, 1]
    assert mapping["source_grid_indices"] == {digest: [0, 1]}
    assert mapping["raw_source_ids"] == [digest]
    assert hashlib.sha256((tmp_path / member["path"]).read_bytes()).hexdigest() == digest


def test_case_export_reopens_separate_grids_and_mask_columns(tmp_path):
    from lib.ecofill_replay import _case_product

    index, case = _grib_case(tmp_path)
    target_keys = np.array([EPOCH + HOUR // 2], dtype=np.int64)
    reference_keys = np.array([EPOCH, EPOCH + HOUR // 2], dtype=np.int64)
    request = admit(tmp_path, request_config(query=target_keys.tolist()))
    profile, = request["target_profiles"]
    record = saved_record(profile, request, "constant", [2.0])
    support_path = tmp_path / "synthetic-support.json"
    support_path.write_bytes(encoded([EPOCH]))
    record["fit_support"]["member"] = support_path.name
    member = dict(path=support_path.name, sha256=hashlib.sha256(support_path.read_bytes()).hexdigest())
    members = {support_path.name: member, "reference_profiles.json": {"path": "reference_profiles.json"}}
    index.update(portable_export={"members": members}, software={"shared_helper": {"sha256": ENGINE["source_sha256"]}},
                 accepted_manifest={"sha256": "1" * 64}, catalogue={"path": "catalogue.parquet"})
    case.update(target_id=profile["target_series_id"], selected_kind="constant", family="synthetic", variable="temperature",
                cadence_minutes=30, timestamp_convention="instant",
                target_array=dict(start_utc=iso(EPOCH + HOUR // 2), end_utc=iso(EPOCH + HOUR // 2), sha256="2" * 64),
                reference_temperature_array=dict(start_utc=iso(EPOCH), end_utc=iso(EPOCH + HOUR // 2), sha256="3" * 64),
                application_result={"sha256": "4" * 64}, support={"sha256": "5" * 64})
    target = pa.table(dict(truth=[False], present=[True]))
    ref = pa.table(dict(truth=[True, False], present=[True, False]))
    catalogue = dict(series_id=REF_ID, identity=case["station"], cadence_minutes=30, era_convention="left_mean",
                     era_status="mapped")
    pq.write_table(pa.Table.from_pylist([catalogue]), tmp_path / "catalogue.parquet")
    ref_profile = dict(reference_series_id=REF_ID, mapping_id="v6-map-" + case["station"], cadence_minutes=30,
                       timestamp_convention="left_mean", source_sha256="3" * 64, mapping_status="mapped",
                       fit_support=record["fit_support"], required_timestamp_count=2, support_start_utc=iso(EPOCH),
                       support_end_utc=iso(EPOCH + HOUR // 2))
    (tmp_path / "reference_profiles.json").write_bytes(encoded([ref_profile]))
    exchange = tmp_path / "product"
    _case_product(tmp_path, index, case, record, target_keys, reference_keys, (target, ref),
                  ([False], [False, False]), np.array([True, False]), exchange)

    exported = pq.read_table(exchange / "predictors.parquet")
    assert exported["timestamp_utc"].cast(pa.int64()).to_pylist() == target_keys.tolist()
    assert exported["era_raw_c"].to_pylist() == pytest.approx([0.975], rel=0, abs=1e-10)
    assert exported["E_c"].to_pylist() == pytest.approx([2.975], rel=0, abs=1e-10)
    assert exported["truth_mask"].to_pylist() == [False]
    assert exported["source_present"].to_pylist() == [True]
    reference = pq.read_table(exchange / "reference_era.parquet")
    assert reference["timestamp_utc"].cast(pa.int64()).to_pylist() == reference_keys.tolist()
    assert reference["era_raw_c"].to_pylist() == pytest.approx([0.5375, 1.4125], rel=0, abs=1e-10)
    assert reference["fit_support"].to_pylist() == [True, False]
    assert reference["application_excluded"].to_pylist() == [False, False]
    calibration, = json.loads((exchange / "calibration.json").read_bytes())["records"]
    assert calibration["mode"] == "saved_application"
    assert calibration["fit_support"] == record["fit_support"]


def test_historical_fit_support_hash_binds_positions_and_array_representation():
    from lib.ecofill_replay import _support_rows_sha256

    original = np.array([False, True, False, True])
    shifted = np.array([True, False, False, True])
    assert _support_rows_sha256(original) == hashlib.sha256(b"int64(2,)" + struct.pack("<qq", 1, 3)).hexdigest()
    assert _support_rows_sha256(shifted) == hashlib.sha256(b"int64(2,)" + struct.pack("<qq", 0, 3)).hexdigest()
    assert _support_rows_sha256(np.zeros(4, dtype=bool)) == hashlib.sha256(b"int64(0,)").hexdigest()


@pytest.mark.parametrize("actual,expected,finite,max_error,mask_errors,value_errors", [
    ([0.0, None], [1e-10, None], 1, 1e-10, 0, 0),
    ([0.0], [1.01e-10], 1, 1.01e-10, 0, 1),
    ([1e6], [1e6 + 1.0], 1, 1.0, 0, 1),
    ([None], [None], 0, None, 0, 0),
    ([1.0, None], [None, 1.0], 0, None, 2, 0),
])
def test_comparison_checks_masks_then_per_pair_absolute_tolerance(
        actual, expected, finite, max_error, mask_errors, value_errors):
    from lib.ecofill_replay import _compare_temperatures

    receipt = _compare_temperatures(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float))
    assert receipt["rows"] == len(expected)
    assert receipt["finite"] == finite
    assert receipt["max_abs_error_c"] == max_error
    assert receipt["mask_mismatches"] == mask_errors
    assert receipt["value_mismatches"] == value_errors
    assert receipt["passed"] == (mask_errors == value_errors == 0)


@pytest.mark.parametrize("kind,coef,expected", [
    ("raw", [], [10.0, 20.0]),
    ("constant", [1.5], [11.5, 21.5]),
    ("seasonal", [1.0, 2.0, 3.0], [14.0, 23.0]),
])
def test_saved_recipe_reconstruction_at_epoch_and_quarter_year(kind, coef, expected):
    from lib.ecofill_replay import _reconstructed_e

    quarter_year_ns = 3652425 * 24 * HOUR // 40000
    keys = np.asarray([EPOCH, EPOCH + quarter_year_ns, EPOCH + quarter_year_ns + HOUR], dtype=np.int64)
    actual = _reconstructed_e(keys, np.array([10.0, 20.0, np.nan]), dict(kind=kind, coef=coef, n=2))
    np.testing.assert_allclose(actual[:2], expected, rtol=0, atol=1e-10)
    assert np.isnan(actual[2])


def test_replay_cli_rejects_an_unpinned_delivery_before_reading_children(tmp_path):
    root = tmp_path / "archive"
    manifest = root / "local_state/experiments/m029/delivery-v6/bundle_manifest.json"
    manifest.parent.mkdir(parents=True)
    original = b'{"members":[]}\r\n'
    manifest.write_bytes(original)
    scratch = tmp_path / "private"
    scratch.mkdir()
    cli = Path(__file__).resolve().parents[1] / "scripts/10_prepare_ecofill_predictors.py"
    result = subprocess.run(
        [sys.executable, "-B", cli, "replay-m029", "--archive", root, "--scratch", scratch],
        capture_output=True, text=True, timeout=30, cwd=tmp_path,
    )
    assert result.returncode == 2
    assert not result.stdout
    assert "accepted M029 delivery manifest digest mismatch" in result.stderr
    assert manifest.read_bytes() == original
    assert not list(scratch.iterdir())


@pytest.mark.parametrize("change", ["none", "same_size_bytes", "parent_digest", "size", "escape"])
def test_archive_member_requires_both_raw_hash_bindings_and_containment(tmp_path, change):
    from lib.ecofill_replay import _bound_file

    root = tmp_path / "archive"
    root.mkdir()
    payload = b'{"revision":1}\r\n'
    path = root / "child.json"
    path.write_bytes(payload)
    parent_digest = hashlib.sha256(payload).hexdigest()
    record = dict(path=path.name, bytes=len(payload), sha256=parent_digest)
    if change == "none":
        assert _bound_file(root, record, parent_digest) == path
        return
    if change == "same_size_bytes":
        path.write_bytes(payload.replace(b"1", b"2"))
    elif change == "parent_digest":
        parent_digest = "0" * 64
    elif change == "size":
        record["bytes"] += 1
    else:
        (tmp_path / "outside.json").write_bytes(payload)
        record["path"] = "../outside.json"
    with pytest.raises(ValueError):
        _bound_file(root, record, parent_digest)


@pytest.mark.parametrize("original,effective,coef,support_keys,reason", [
    (True, "constant", [3.0], [EPOCH], "unidentifiable: seasonal"),
    (False, "raw", [], [], "unidentifiable: seasonal, constant"),
])
def test_synthetic_replay_preserves_fallback_at_coverage_exhaustion(
        tmp_path, original, effective, coef, support_keys, reason):
    endpoint = EPOCH + HOUR
    config = request_config(kind="seasonal", fit=[EPOCH], query=[EPOCH, endpoint])
    snapshot = encoded([observation(EPOCH, 13.0, original=original)])
    request = admit(tmp_path, config, observations=snapshot)
    extraction = {
        "utc": [iso(EPOCH), iso(endpoint)],
        "mapping_records": {
            "tower-grid": dict(physical_series_id="synthetic-tower", status="mapped"),
            "reference-grid": dict(reference_series_id=REF_ID, status="mapped"),
        },
        "era_raw_c": {"tower-grid": [20.0, 21.0], "reference-grid": [10.0, 11.0]},
    }
    aligned = align_grids(request, {"test-region": extraction},
                          {"tower-grid": "test-region", "reference-grid": "test-region"})
    application = correct_grids(request, aligned, observations=snapshot, exclusions=b"[]")
    saved = encoded(application["calibrations"])
    config["context"]["kind"] = "replay"
    config["target_profiles"][0]["fit_action"] = "reuse"
    replay = admit(tmp_path, config, observations=snapshot, saved=saved, saved_support=application["support"])
    result = correct_grids(replay, aligned, saved=saved, saved_support=application["support"])

    record, = result["calibrations"]["records"]
    assert record["mode"] == "saved_application"
    assert record["selected_kind"] == "seasonal"
    assert record["effective_kind"] == effective
    assert record["coef"] == coef
    assert record["fallback_reason"] == reason
    assert record["fit_support"]["utc_ns"] == support_keys
    assert record["fit_support"]["n"] == len(support_keys)
    assert record["fit_support"]["rows_sha256"] == hashlib.sha256(encoded(support_keys)).hexdigest()

    supported, exhausted = result["predictors"]
    assert supported["timestamp_utc"] == EPOCH
    assert supported["era_raw_c"] == 20.0
    assert supported["E_c"] == (23.0 if original else 20.0)
    assert supported["availability"] == "available"
    assert exhausted["timestamp_utc"] == endpoint
    assert exhausted["era_raw_c"] is None
    assert exhausted["E_c"] is None
    assert exhausted["availability"] == "outside_raw_coverage"
