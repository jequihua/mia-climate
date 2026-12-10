"""Offline station extraction, frozen replay and append contracts."""

import hashlib
import json
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
import xarray as xr

from lib.ecofill_temperature import (
    align_hourly_temperature, apply_correction, extract_hourly_temperature, fit_correction,
)
from lib.hourly_assets import HourlyAssetError


STATIONS = {
    "coast": {"coordinate_source": "synthetic-survey", "latitude": 10, "longitude": -70},
    "unlocated": {"coordinate_source": "unresolved-register", "unresolved_cause": "sign_disputed"},
}
ORIGIN = np.datetime64("2025-01-01T00", "h")


def write_chunk(path, offsets, planes, *, packed=False, reverse=False, attrs=None):
    """The nearest cell is ocean. Native axes and coordinate names differ."""
    cube = np.array(planes, dtype=float).reshape(len(offsets), 2, 2)
    y = [10.0, 10.1]
    x = [290.0, 290.1]
    if reverse:
        y, x, cube = y[::-1], x[::-1], cube[:, ::-1, ::-1]
    data = xr.DataArray(cube, dims=("step", "row", "col"), attrs={"units": "K", **(attrs or {})}, coords={
        "when": ("step", ORIGIN + np.array(offsets, dtype="timedelta64[h]"), {"axis": "T"}),
        "north": ("row", y, {"standard_name": "latitude", "units": "degrees_north"}),
        "east": ("col", x, {"standard_name": "longitude", "units": "degrees_east"}),
    }).transpose("col", "step", "row")
    encoding = {"dtype": "int16", "_FillValue": -32768, "scale_factor": 0.25, "add_offset": 270.0}
    data.to_dataset(name="t2m").to_netcdf(path, engine="h5netcdf",
                                         encoding={"t2m": encoding} if packed else {})
    return path


GRIB_TEMPERATURE = {
    "standard_name": "unknown",
    "GRIB_paramId": 167,
    "GRIB_shortName": "2t",
    "GRIB_name": "2 metre temperature",
    "GRIB_stepType": "instant",
}


@pytest.mark.parametrize("attrs", [{"standard_name": "air_temperature"}, GRIB_TEMPERATURE])
def test_extract_legacy_and_archive_temperature(tmp_path, attrs):
    path = write_chunk(tmp_path / "hourly.nc", [0], [[280, 281, 282, 283]], attrs=attrs)
    raw = path.read_bytes()
    result = extract_hourly_temperature([path], STATIONS)
    assert result["utc"] == ["2025-01-01T00:00:00Z"]
    assert result["era_raw_c"]["coast"] == pytest.approx([6.85])
    assert result["mapping"]["raw_hashes"] == ["sha256:" + hashlib.sha256(raw).hexdigest()]
    assert path.read_bytes() == raw


@pytest.mark.parametrize("field,value", [
    ("GRIB_paramId", None), ("GRIB_shortName", None), ("GRIB_name", None), ("GRIB_stepType", None),
    ("GRIB_paramId", 130), ("GRIB_shortName", "t"), ("GRIB_name", "Temperature"),
    ("standard_name", "surface_temperature"), ("GRIB_stepType", "avg"),
    ("cell_methods", "when: mean"), ("units", "degC"),
])
def test_extract_rejects_unqualified_archive_temperature(tmp_path, field, value):
    attrs = {**GRIB_TEMPERATURE, field: value}
    path = write_chunk(tmp_path / "hourly.nc", [0], [[280, 281, 282, 283]],
                       attrs={key: item for key, item in attrs.items() if item is not None})
    message = "in kelvin" if field == "units" else "instantaneous air temperature"
    with pytest.raises(HourlyAssetError, match=message):
        extract_hourly_temperature([path], STATIONS)


@pytest.mark.parametrize("packed", [False, True])
def test_multichunk_coastal_mapping_and_replay(tmp_path, packed):
    first = write_chunk(tmp_path / "a.nc", [0, 1],
                        [[np.nan, 280, 284, 286], [np.nan, 281, 285, 287]], packed=packed)
    later = write_chunk(tmp_path / "b.nc", [1, 2],
                        [[np.nan, 281, 285, 287], [np.nan, np.nan, 286, 288]], reverse=True)
    result = extract_hourly_temperature([later, first], dict(STATIONS, absent=None))
    mapping = result["mapping"]
    assert mapping["raw_hashes"] == sorted("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
                                           for path in (first, later))
    record = mapping["stations"]["coast"]
    assert record["status"] == "mapped"
    assert record["coordinate_source"] == "synthetic-survey"
    assert record["cell"] == [10.1, -70.0]
    assert record["distance_km"] == pytest.approx(11.119508)
    assert result["utc"] == [f"2025-01-01T0{n}:00:00Z" for n in range(3)]
    assert result["era_raw_c"]["coast"] == pytest.approx([10.85, 11.85, 12.85])
    assert result["era_raw_c"]["unlocated"] == [None] * 3
    assert result["era_raw_c"]["absent"] == [None] * 3
    assert mapping["stations"]["absent"] == {
        "status": "unresolved", "cause": "missing_or_invalid_coordinate_metadata",
        "cell": None, "distance_km": None, "coordinate_source": None,
    }
    assert mapping["stations"]["unlocated"]["cause"] == "sign_disputed"
    assert extract_hourly_temperature([first, later], frozen_mapping=json.loads(json.dumps(mapping))) == result


def test_append_preserves_old_mapping_and_exposes_missing_hour(tmp_path):
    a = write_chunk(tmp_path / "one.nc", [0], [[np.nan, 280, 284, 286]])
    b = write_chunk(tmp_path / "two.nc", [1], [[np.nan, np.nan, 285, 287]], packed=True)
    initial = extract_hourly_temperature([a], STATIONS)
    frozen = initial["mapping"]
    assert frozen["stations"]["coast"]["cell"] == [10.0, -69.9]
    appended = extract_hourly_temperature([a, b], frozen_mapping=frozen)
    assert appended["mapping"] == frozen
    assert appended["asset_version"] != initial["asset_version"]
    assert appended["era_raw_c"]["coast"] == initial["era_raw_c"]["coast"] + [None]
    remap = extract_hourly_temperature([a, b], STATIONS)
    assert remap["mapping"]["stations"]["coast"]["cell"] == [10.1, -70.0]
    assert remap["mapping"]["mapping_version"] != frozen["mapping_version"]
    assert remap["asset_version"] != appended["asset_version"]
    with pytest.raises(ValueError, match="missing original raw asset"):
        extract_hourly_temperature([b], frozen_mapping=frozen)
    changed = json.loads(json.dumps(frozen))
    changed["stations"]["coast"]["cell"] = [10.1, -70.0]
    with pytest.raises(ValueError, match="version mismatch"):
        extract_hourly_temperature([a], frozen_mapping=changed)


def test_absent_candidates_invalid_metadata_and_conflicting_revisions(tmp_path):
    a = write_chunk(tmp_path / "a.nc", [0], [[np.nan] * 4], packed=True)
    result = extract_hourly_temperature([a], dict(STATIONS, bad={"latitude": 91, "longitude": 70}))
    assert result["mapping"]["stations"]["coast"]["cause"] == "no_complete_land_cell"
    assert result["mapping"]["stations"]["bad"]["cause"] == "missing_or_invalid_coordinate_metadata"
    assert result["era_raw_c"] == {"bad": [None], "coast": [None], "unlocated": [None]}
    b = write_chunk(tmp_path / "b.nc", [0], [[np.nan, 280, 284, 286]])
    with pytest.raises(ValueError):
        extract_hourly_temperature([a, b], STATIONS)


def utc(clock):
    return "2025-01-01T" + clock + ":00Z"


@pytest.mark.parametrize("convention,cadence,queries,expected", [
    ("instant", 30, ["00:00", "00:30", "01:30"], [0, 2, 8]),
    ("left_mean", 30, ["00:00", "00:30", "01:30"], [1, 3, 10]),
    ("end_mean", 30, ["00:30", "01:00", "01:30"], [1, 3, 6]),
    ("left_mean", 60, ["00:30"], [4.5]),
    ("end_mean", 60, ["01:30"], [4.5]),
])
def test_query_conventions_on_sloping_extracted_celsius(tmp_path, convention, cadence, queries, expected):
    planes = [[np.nan, 273.15 + value, 285, 286] for value in (0, 4, 12)]
    path = write_chunk(tmp_path / "hourly.nc", [0, 1, 2], planes)
    extracted = extract_hourly_temperature([path], STATIONS)
    aligned = align_hourly_temperature(extracted["utc"], extracted["era_raw_c"]["coast"],
                                       map(utc, queries), cadence_minutes=cadence, convention=convention)
    assert aligned["utc"] == list(map(utc, queries))
    assert aligned["convention"] == convention
    assert aligned["cadence_minutes"] == cadence
    assert aligned["era_raw_c"] == pytest.approx(expected)
    assert aligned["E_c"] == pytest.approx(expected)
    assert aligned["unavailable_cause"] == [None] * len(queries)


@pytest.mark.parametrize("convention,cadence,query,replay,expected,cause", [
    ("instant", 30, "04:00", False, 12, None),
    ("instant", 30, "04:00", True, None, "missing_endpoint"),
    ("instant", 120, "00:00", True, None, "missing_internal_hour"),
    ("left_mean", 120, "00:00", True, None, "missing_internal_hour"),
    ("left_mean", 30, "04:00", True, None, "outside_hourly_range"),
    ("instant", 30, "01:30", False, None, "missing_endpoint"),
    ("left_mean", 60, "02:30", False, None, "missing_internal_hour"),
    ("end_mean", 60, "00:30", False, None, "outside_hourly_range"),
    ("instant", 30, "05:00", False, None, "outside_hourly_range"),
])
def test_unavailable_support(convention, cadence, query, replay, expected, cause):
    # Hour 1 is absent from the source. Hour 3 exists with a missing cell.
    aligned = align_hourly_temperature(map(utc, ["00:00", "02:00", "03:00", "04:00"]),
                                       [0, 4, None, 12], [utc(query)], cadence_minutes=cadence,
                                       convention=convention, replay=replay)
    assert aligned["era_raw_c"] == [expected]
    assert aligned["E_c"] == [expected]
    assert aligned["unavailable_cause"] == [cause]


@pytest.mark.parametrize("convention,raw,endpoint_cause", [
    ("instant", 2, "missing_endpoint"),
    ("left_mean", 4.5, "outside_hourly_range"),
])
def test_replay_adds_the_correction_only_at_supported_query_instants(convention, raw, endpoint_cause):
    calls = []

    def residual(stamp):
        calls.append(stamp.isoformat())
        return (stamp.hour + stamp.minute / 60) ** 2

    result = align_hourly_temperature(
        map(utc, ["00:00", "01:00", "02:00"]), [0, 4, 12],
        ["2025-01-01T01:30:00+01:00", utc("02:00")],
        cadence_minutes=60, convention=convention, replay=True, correction=residual)
    assert result["utc"] == [utc("00:30"), utc("02:00")]
    assert result["era_raw_c"] == [raw, None]
    assert result["E_c"] == [raw + 0.25, None]
    assert result["unavailable_cause"] == [None, endpoint_cause]
    assert calls == ["2025-01-01T00:30:00+00:00"]


EPOCH = datetime(2024, 1, 1, tzinfo=UTC)
QUARTER = timedelta(seconds=7_889_238)  # one quarter of 365.2425 days


@pytest.mark.parametrize("kind,bias,expected", [
    ("raw", [40, 50, 60, 70], []),
    ("constant", [1, 2, 3, 4], [2.5]),
    ("seasonal", [5, 3, -3, -1], [1, 2, 4]),
])
def test_frozen_correction_kinds(kind, bias, expected):
    stamps = [EPOCH + i * QUARTER for i in range(4)]
    raw = np.array([3, -5, 8, 11], dtype=np.float32)
    fit = fit_correction("target-A", kind, stamps, raw, raw + bias, original_value_id="observed-A",
                         authenticated=[True] * 4, permitted=[True] * 4)
    assert fit["target_id"] == "target-A"
    assert fit["requested_kind"] == kind
    assert fit["effective_kind"] == kind
    assert fit["reason"] is None
    assert fit["coefficients"] == pytest.approx(expected, abs=1e-13)
    assert fit["pair_count"] == 4
    assert fit["fit_start_utc"] == "2024-01-01T00:00:00Z"
    assert fit["fit_end_utc"] == stamps[-1].strftime("%Y-%m-%dT%H:%M:%SZ")
    assert fit["fit_months_utc"] == [1, 4, 7, 9]
    applied = apply_correction("target-A", stamps, raw, fit, calibration_id=fit["calibration_id"])
    residual = {"raw": [0] * 4, "constant": [2.5] * 4, "seasonal": bias}[kind]
    assert applied["E_c"] == pytest.approx(raw + residual, abs=1e-13)
    assert applied["out_of_fit_period"] == [False] * 4


def test_fit_pairs_use_only_finite_permitted_authenticated_originals():
    stamps = [EPOCH + timedelta(days=i) for i in range(6)]
    options = dict(original_value_id="reference-A", authenticated=[True, False, True, True, True, True],
                   permitted=[True, True, False, True, True, True])
    raw = [1, 1, 2, None, 4, 5]
    reference = [11, 40, 900, 2, np.nan, 7]
    fit = fit_correction("target", "constant", stamps, raw, reference, **options)
    assert fit["original_value_id"] == "reference-A"
    assert fit["pair_count"] == 2
    assert fit["fit_start_utc"] == "2024-01-01T00:00:00Z"
    assert fit["fit_end_utc"] == "2024-01-06T00:00:00Z"
    assert fit["coefficients"] == [6]
    reference[1:3] = [-500, 300]
    assert fit_correction("target", "constant", stamps, raw, reference, **options) == fit
    with pytest.raises(ValueError, match="boolean"):
        fit_correction("target", "constant", stamps, raw, reference,
                       **dict(options, authenticated=["False"] * 6))


@pytest.mark.parametrize("masked_field", ["era_raw_c", "original_reference_c", "authenticated", "permitted"])
def test_masked_fit_entry_excludes_its_pair(masked_field):
    stamps = [EPOCH, EPOCH + timedelta(days=1)]
    inputs = dict(era_raw_c=[2, 4], original_reference_c=[3, 100],
                  authenticated=[True, True], permitted=[True, True])
    inputs[masked_field] = np.ma.array(inputs[masked_field], mask=[False, True])
    fit = fit_correction("target", "constant", stamps, original_value_id="originals", **inputs)
    assert fit["pair_count"] == 1
    assert fit["fit_end_utc"] == "2024-01-01T00:00:00Z"
    assert fit["coefficients"] == [1]


@pytest.mark.parametrize("kind,minutes,reduced,effective,reason", [
    ("seasonal", [0, 1], False, "constant", "insufficient_pairs"),
    # Distinct half-day phases have mathematical rank three but fail M029's tolerance.
    ("seasonal", [0, 720, 1440], False, "constant", "rank_deficient"),
    ("seasonal", [0, 720, 1440], True, "raw", "rank_deficient"),
    ("seasonal", [0, 2880, 5760], False, "seasonal", None),
    ("seasonal", [], False, "raw", "insufficient_pairs"),
    ("constant", [], False, "raw", "insufficient_pairs"),
])
def test_fit_fallback_depends_on_actual_support_and_block(kind, minutes, reduced, effective, reason):
    stamps = [EPOCH + timedelta(minutes=m) for m in minutes]
    n = len(stamps)
    fit = fit_correction("target", kind, stamps, [4] * n, [6] * n, original_value_id="observations",
                         authenticated=[True] * n, permitted=[True] * n, reduced_block=reduced)
    assert fit["requested_kind"] == kind
    assert fit["effective_kind"] == effective
    expected = {"raw": [], "constant": [2], "seasonal": [2, 0, 0]}[effective]
    assert fit["coefficients"] == pytest.approx(expected, abs=1e-8)
    assert fit["reason"] == reason
    assert fit["pair_count"] == n
    if not n:
        assert fit["fit_start_utc"] is None
        assert fit["fit_end_utc"] is None
        assert fit["fit_months_utc"] == []
        applied = apply_correction("target", [EPOCH], [8], fit, calibration_id=fit["calibration_id"])
        assert applied["out_of_fit_period"] == [None]


def test_saved_application_at_native_half_hour_preserves_missing_raw_and_marks_period():
    record = dict(target_id="target", original_value_id="originals", requested_kind="seasonal",
                  effective_kind="seasonal", coefficients=[2.0, 3.0, 4.0], reason=None,
                  reduced_block=False, pair_count=4, fit_start_utc="2024-01-01T00:00:00Z",
                  fit_end_utc="2024-12-31T23:00:00Z", fit_months_utc=[1, 4, 7, 9],
                  fit_rows_id="synthetic-pair-identity")
    digest = hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    artifact_id = "sha256:" + digest
    saved = dict(record, calibration_id=artifact_id)
    queries = ["2024-01-01T01:30:00+01:00", "2023-12-31T00:00:00Z", "2025-01-02T00:00:00Z"]
    aligned_raw = np.ma.array([10, 4, 100], mask=[False, False, True])
    applied = apply_correction("target", queries, aligned_raw, saved, calibration_id=artifact_id)
    phase = 2 * np.pi * 0.5 / (365.2425 * 24)
    assert applied["utc"][0] == "2024-01-01T00:30:00Z"
    assert applied["E_c"][0] == pytest.approx(12 + 3*np.sin(phase) + 4*np.cos(phase), abs=1e-13)
    prior = -2 * np.pi / 365.2425
    assert applied["E_c"][1] == pytest.approx(6 + 3*np.sin(prior) + 4*np.cos(prior), abs=1e-13)
    assert applied["E_c"][2] is None
    assert applied["out_of_fit_period"] == [False, True, True]
    with pytest.raises(ValueError, match="target mismatch"):
        apply_correction("other", queries, [10, 4, None], saved, calibration_id=artifact_id)
    with pytest.raises(ValueError, match="identity mismatch"):
        apply_correction("target", queries, [10, 4, None], dict(saved, coefficients=[0, 0, 0]),
                         calibration_id=artifact_id)
