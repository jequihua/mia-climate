"""V2 hourly acquisition and native-grid alignment on synthetic inputs."""

import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from lib.acquisition import execute_results, load_download_manifest
from lib.download_plan import DownloadPlanError, build_v2_region_plan
from lib.ecofill_v2.alignment import align_grids
from lib.ecofill_v2.extraction import extract_region
from lib.ecofill_v2.profiles import admit_request, utc_ns
from .test_acquisition import _TemperatureClient, _hour_owners, _published_bytes, _temperature_region
from .test_ecofill_temperature import STATIONS, write_chunk
from .test_v2_profiles import pin_recipe


EXAMPLE = Path(__file__).resolve().parents[1] / "configs" / "ecofill_v2" / "application.json"


def _plan(request, regions, region_id="west"):
    return build_v2_region_plan(request, region_manifest=_temperature_region(region_id),
                                region_manifest_path=Path("region.json"), mapping_regions=regions)


def test_sparse_hourly_support_uses_both_admitted_grids_and_each_region(tmp_path):
    data = EXAMPLE.read_bytes()
    context = json.loads(data)["context"]
    request = admit_request(EXAMPLE, request_sha256=hashlib.sha256(data).hexdigest(),
                            context_id=context["id"], kind="application", recipe_sha256=context["recipe_sha256"])
    regions = {"tower-grid": "west", "reference-grid": "west"}
    plan = _plan(request, regions)
    assert plan["raw_windows"] == [
        {"start_utc": "2024-01-01T00:00:00Z", "end_utc": "2024-01-01T02:00:00Z"},
        {"start_utc": "2024-02-02T00:00:00Z", "end_utc": "2024-02-02T01:00:00Z"},
        {"start_utc": "2024-02-02T23:00:00Z", "end_utc": "2024-02-03T01:00:00Z"},
    ]
    assert [(r["payload"]["month"], r["payload"]["day"]) for r in plan["requests"]] == [
        (["01"], ["01"]), (["02"], ["02"]), (["02"], ["03"]),
    ]
    path = tmp_path / "v2-plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    assert load_download_manifest(path) == plan
    with pytest.raises(DownloadPlanError, match="missing region"):
        _plan(request, {"tower-grid": "west"})
    regions["reference-grid"] = "east"
    reference = _plan(request, regions, "east")
    assert reference["raw_windows"] == [
        {"start_utc": "2024-01-01T00:00:00Z", "end_utc": "2024-01-01T02:00:00Z"},
        {"start_utc": "2024-02-02T23:00:00Z", "end_utc": "2024-02-03T00:00:00Z"},
    ]
    assert _plan(request, regions)["raw_windows"][0]["end_utc"] == "2024-01-01T01:00:00Z"


def test_instant_endpoint_rounds_outward_at_nanosecond_precision():
    request = {"target_profiles": [{"mapping_id": "tower", "cadence_minutes": 60,
                                    "required_utc_ns": [utc_ns("2024-02-29T23:00:00.000000001Z")]}],
               "reference_profiles": []}
    plan = _plan(request, {"tower": "west"})
    assert plan["raw_windows"] == [{"start_utc": "2024-02-29T23:00:00Z", "end_utc": "2024-03-01T01:00:00Z"}]
    assert [r["payload"]["day"] for r in plan["requests"]] == [["29"], ["01"]]


def test_lag_padded_append_reuses_owned_days_and_rejects_bad_publication(tmp_path):
    def run(lag_day, query_day, client):
        profile = {"mapping_id": "tower", "cadence_minutes": 60,
                   "required_utc_ns": [utc_ns(f"2024-03-{day}T08:00:00Z") for day in (lag_day, query_day)]}
        plan = _plan({"target_profiles": [profile], "reference_profiles": []}, {"tower": "west"})
        results = execute_results(plan["requests"], client=client, output_root=tmp_path, region=plan)
        return [r.to_dict() for r in results]

    client = _TemperatureClient()
    first = run("01", "02", client)
    assert [r["status"] for r in first] == ["downloaded", "downloaded"]
    initial_bytes = _published_bytes(tmp_path, first)
    initial_owners = _hour_owners(tmp_path)

    class BadUnitClient(_TemperatureClient):
        def temperature_dataset(self, times):
            ds = super().temperature_dataset(times)
            ds.t2m.attrs["units"] = "Celsius"
            return ds

    reused, rejected = run("02", "03", BadUnitClient())
    assert reused == {**first[1], "status": "skipped_existing"}
    assert rejected["status"] == "failed"
    assert not (tmp_path / rejected["output_path"]).exists()
    assert json.loads((tmp_path / rejected["receipt_path"]).read_bytes())["status"] == "failed"
    assert _hour_owners(tmp_path) == initial_owners
    assert _published_bytes(tmp_path, first) == initial_bytes

    class InteriorHoleClient(_TemperatureClient):
        def temperature_dataset(self, times):
            return super().temperature_dataset(np.delete(times, 8))

    _, partial = run("02", "03", InteriorHoleClient())
    assert partial["status"] == "partial"
    assert partial["asset"]["missing_hours"] == 1
    assert partial["asset"]["service_lag_hours"] == 0
    assert partial["asset"]["hour_ranges"] == [
        ["2024-03-03T00:00:00Z", "2024-03-03T07:00:00Z"], ["2024-03-03T09:00:00Z", "2024-03-03T23:00:00Z"],
    ]
    assert not (tmp_path / partial["output_path"]).exists()
    partial_archive = (tmp_path / partial["target_path"]).read_bytes()
    station = dict(physical_series_id="tower", reference_series_id=None, coordinate_source="survey",
                   latitude=1.0, longitude=2.0)
    extracted = extract_region([tmp_path / partial["target_path"]], {"tower": station})
    key = utc_ns("2024-03-03T08:00:00Z")
    previous = key - _VECTOR_HOUR
    target = dict(raw_profile([previous, key], mapping="tower"), reference_series_id=None)
    aligned = align_grids(dict(target_profiles=[target], reference_profiles=[]),
                          {"west": extracted}, {"tower": "west"})
    before_hole, hole = aligned["target_rows"]
    assert before_hole["availability"] == "available"
    assert before_hole["era_raw_c"] == pytest.approx(281.0 - 273.15, rel=0, abs=1e-10)
    assert hole["availability"] == "raw_missing"
    assert aligned["target_coverage"][0]["holes_utc_ns"] == [key]

    reused, appended = run("02", "03", client)
    assert reused == {**first[1], "status": "skipped_existing"}
    assert appended["status"] == "downloaded"
    assert len(client.calls) == 3
    assert _published_bytes(tmp_path, first) == initial_bytes
    assert (tmp_path / partial["target_path"]).read_bytes() == partial_archive
    owners = _hour_owners(tmp_path)
    new_owner = json.loads((tmp_path / appended["receipt_path"]).read_bytes())["request_identity"]
    expected = dict(initial_owners)
    for hour in range(24):
        expected[datetime.fromisoformat(f"2024-03-03T{hour:02d}:00:00Z")] = [new_owner]
    assert owners == expected
    final_bytes = _published_bytes(tmp_path, [*first, appended])
    assert run("02", "03", client) == [{**r, "status": "skipped_existing"} for r in [reused, appended]]
    assert len(client.calls) == 3
    assert _published_bytes(tmp_path, [*first, appended]) == final_bytes
    assert _hour_owners(tmp_path) == owners


_VECTOR_START = 1_704_067_200_000_000_000
_VECTOR_HOUR = 3_600_000_000_000


def coastal_source(path, hours, *, reverse=False):
    # write_chunk's epoch is 2025-01-01. Use the M034 vector epoch one leap year earlier.
    planes = [[float("nan"), 283.15 + 4 * (h % 24), 303.15 + 2 * (h % 24), 305.15] for h in hours]
    return write_chunk(path, [h - 366 * 24 for h in hours], planes, reverse=reverse)


def v2_stations():
    return {
        "coast": dict(STATIONS["coast"], physical_series_id="tower", reference_series_id="ref"),
        "inland": dict(STATIONS["coast"], latitude=10.1, physical_series_id="sensor", reference_series_id="ref"),
        "unknown": dict(STATIONS["unlocated"], physical_series_id="unknown", reference_series_id=None),
    }


def aligned_profiles(extraction, targets, references):
    request = dict(target_profiles=targets, reference_profiles=references)
    mapping_regions = {key: "synthetic-region" for key in v2_stations()}
    return align_grids(request, {"synthetic-region": extraction}, mapping_regions)


def raw_profile(keys, *, cadence=60, convention="instant", mapping="coast", reference=False):
    profile = dict(mapping_id=mapping, required_utc_ns=keys,
                   cadence_minutes=cadence, timestamp_convention=convention)
    if reference:
        return dict(profile, reference_series_id="ref")
    return dict(profile, target_series_id=mapping, physical_series_id="unknown" if mapping == "unknown" else "tower",
                reference_series_id=None if mapping == "unknown" else "ref", calibration_id="cal-" + mapping)


@pytest.mark.parametrize("minute,cadence,convention,value", [
    (0, 60, "instant", 10.0), (30, 30, "instant", 12.0),
    (0, 30, "left_mean", 11.0), (30, 30, "left_mean", 13.0),
    (120, 60, "instant", None), (30, 60, "left_mean", 14.0),
])
def test_m034_alignment_at_query_on_transposed_coastal_cell(tmp_path, minute, cadence, convention, value):
    path = coastal_source(tmp_path / "coast.nc", [0, 1, 2])
    extraction = extract_region([path], v2_stations())
    key = _VECTOR_START + minute * _VECTOR_HOUR // 60
    result = aligned_profiles(extraction, [raw_profile([key], cadence=cadence, convention=convention)], [])
    row, = result["target_rows"]
    assert row["timestamp_utc"] == key
    assert row["availability"] == ("outside_raw_coverage" if value is None else "available")
    if value is None:
        assert row["era_raw_c"] is None
    else:
        assert row["era_raw_c"] == pytest.approx(value, rel=0, abs=1e-10)
    assert result["reference_rows"] == []
    assert result["reference_coverage"] == []


def test_frozen_source_indices_and_distinct_grids_report_holes(tmp_path):
    earlier = coastal_source(tmp_path / "before.nc", [-24, -23, 0, 1])
    later = coastal_source(tmp_path / "after.nc", [3, 4], reverse=True)
    frozen = extract_region([earlier], v2_stations())
    extraction = extract_region([earlier, later], frozen_mapping=frozen["mapping"])
    mapping = extraction["mapping_records"]["coast"]
    original = hashlib.sha256(earlier.read_bytes()).hexdigest()
    extension = hashlib.sha256(later.read_bytes()).hexdigest()
    assert mapping["grid_latitude"] == 10.0
    assert mapping["grid_longitude"] == -69.9
    assert mapping["grid_index"] == [0, 1]
    assert mapping["grid_index_source_id"] == original
    assert mapping["source_grid_indices"] == {original: [0, 1], extension: [1, 0]}
    assert sorted(mapping["raw_source_ids"]) == sorted([original, extension])
    assert mapping["coordinate_source_id"] == "synthetic-survey"
    assert extraction["mapping_records"]["unknown"]["status"] == "unavailable"
    assert extraction["mapping_records"]["unknown"]["reason"] == "sign_disputed"

    lag = _VECTOR_START - 24 * _VECTOR_HOUR
    half = _VECTOR_START + _VECTOR_HOUR // 2
    missing = _VECTOR_START + 2 * _VECTOR_HOUR
    last = _VECTOR_START + 4 * _VECTOR_HOUR
    target_keys = [lag, half, missing, last]
    refs = [_VECTOR_START, missing, last]
    result = aligned_profiles(extraction, [
        raw_profile(target_keys, cadence=30), raw_profile([_VECTOR_START], mapping="unknown"),
    ], [raw_profile(refs, convention="left_mean", mapping="inland", reference=True)])
    assert [(r["timestamp_utc"], r["availability"]) for r in result["target_rows"]] == [
        (lag, "available"), (half, "available"), (missing, "raw_missing"), (last, "outside_raw_coverage"),
        (_VECTOR_START, "mapping_unavailable"),
    ]
    assert [r["era_raw_c"] for r in result["target_rows"][:2]] == pytest.approx([10, 12], rel=0, abs=1e-10)
    assert all(r["era_raw_c"] is None for r in result["target_rows"][2:])
    assert [r["timestamp_utc"] for r in result["reference_rows"]] == refs
    assert [r["availability"] for r in result["reference_rows"]] == ["available", "raw_missing", "outside_raw_coverage"]
    assert result["reference_rows"][0]["era_raw_c"] == pytest.approx(31, rel=0, abs=1e-10)
    assert all(r["era_raw_c"] is None for r in result["reference_rows"][1:])

    records = [*result["target_coverage"], *result["reference_coverage"]]
    for report, asked, actual, holes in zip(records, [target_keys, [_VECTOR_START], refs],
                                             [[lag, half], [], [_VECTOR_START]],
                                             [[missing, last], [_VECTOR_START], [missing, last]], strict=True):
        assert report["requested_utc_ns"] == asked
        assert report["actual_utc_ns"] == actual
        assert report["holes_utc_ns"] == holes
        assert report["requested_count"] == len(asked)
        assert report["actual_count"] == len(actual)
        assert report["requested_start_utc_ns"] == asked[0]
        assert report["requested_end_utc_ns"] == asked[-1]
        assert report["actual_start_utc_ns"] == (actual[0] if actual else None)
        assert report["actual_end_utc_ns"] == (actual[-1] if actual else None)


def test_one_nanosecond_past_endpoint_is_outside_even_for_an_instant(tmp_path):
    path = coastal_source(tmp_path / "coast.nc", [0, 1, 2])
    extraction = extract_region([path], v2_stations())
    key = _VECTOR_START + _VECTOR_HOUR + 1
    result = aligned_profiles(extraction, [raw_profile([key])], [])
    row, = result["target_rows"]
    assert row["timestamp_utc"] == key
    assert row["availability"] == "outside_raw_coverage"
    assert row["era_raw_c"] is None


def test_region_without_qualified_assets_preserves_both_grids_and_other_regions(tmp_path):
    source = coastal_source(tmp_path / "west.nc", [0, 1, 2])
    west = extract_region([source], v2_stations())
    key = _VECTOR_START
    request = dict(target_profiles=[raw_profile([key], mapping="east-tower"), raw_profile([key])],
                   reference_profiles=[raw_profile([key], mapping="east-reference", reference=True),
                                       raw_profile([key], mapping="inland", reference=True)])
    regions = {"east-tower": "east", "east-reference": "east", "coast": "west", "inland": "west"}
    aligned = align_grids(request, {"west": west}, regions)
    for kind, expected in (("target", 10.0), ("reference", 30.0)):
        unavailable, available = aligned[kind + "_rows"]
        assert unavailable["timestamp_utc"] == available["timestamp_utc"] == key
        assert unavailable["availability"] == "outside_raw_coverage"
        assert unavailable["era_raw_c"] is None
        assert available["availability"] == "available"
        assert available["era_raw_c"] == pytest.approx(expected, rel=0, abs=1e-10)
        east_report, west_report = aligned[kind + "_coverage"]
        assert east_report["holes_utc_ns"] == [key]
        assert east_report["actual_count"] == 0
        assert west_report["actual_utc_ns"] == [key]
        assert west_report["holes_utc_ns"] == []


def test_admitted_raw_only_request_keeps_lag_and_empty_reference(tmp_path):
    request = json.loads(EXAMPLE.read_bytes())
    profile = request["target_profiles"][0]
    history = "2024-01-01T00:00:00Z"
    query = "2024-01-02T00:00:00Z"
    profile.update(physical_series_id="tower", reference_series_id=None, reference_mapping_id=None,
                   selected_kind="raw", fit_action="reuse", mapping_id="coast",
                   model_support_start_utc=history, model_support_end_utc=query, required_timestamp_count=2,
                   timestamps=dict(history=[history], lag_24h=[history], query=[query], lag_1h=[], boundary=[]))
    request.update(target_profiles=[profile], reference_profiles=[])
    request["context"]["reference_snapshot_sha256"] = None
    request["source_identities"] = [s for s in request["source_identities"] if s["role"] != "reference_snapshot"]
    pin_recipe(request)
    config = tmp_path / "request.json"
    config.write_text(json.dumps(request), encoding="utf-8")
    admitted = admit_request(config, request_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
                             context_id=request["context"]["id"], kind="application",
                             recipe_sha256=request["context"]["recipe_sha256"])
    source = coastal_source(tmp_path / "source.nc", [0, 1, 24, 25])
    stations = v2_stations()
    stations["coast"]["reference_series_id"] = None
    extraction = extract_region([source], stations)
    result = align_grids(admitted, {"west": extraction}, {"coast": "west"})
    assert [r["timestamp_utc"] for r in result["target_rows"]] == [_VECTOR_START, _VECTOR_START + 24 * _VECTOR_HOUR]
    assert [r["availability"] for r in result["target_rows"]] == ["available", "available"]
    assert result["reference_rows"] == []
    assert result["reference_coverage"] == []
