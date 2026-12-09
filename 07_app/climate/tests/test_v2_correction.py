"""Verify the admitted correction engine through the climate application and replay paths."""

import hashlib
import json
import math
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from lib.ecofill_v2 import correction
from lib.ecofill_v2.alignment import align_grids
from lib.ecofill_v2.profiles import admit_request, utc_ns
from lib.ecofill_v2.records import _calibration
from lib.ecofill_v2.saved import profile_binding
from .test_v2_profiles import EXAMPLE, pin_recipe


ROOT = Path(__file__).resolve().parents[3]
PACKET = ROOT / "00_brief" / "mia-climate-era5-helper"
RELEASE = "651699a75f63aafe4a5781cb076fe5c1398c27569191da08d296c6639ac84059"
ENGINE = {"id": "ecofill.era5_math/1", "source_sha256": RELEASE}
EPOCH = utc_ns("2024-01-01T00:00:00Z")
HOUR = 3_600_000_000_000
DAY = 24 * HOUR
REF_ID = "reference-air"
CSV_SUPPORT_PATH = "prior/march-fit.csv"
CSV_SUPPORT_BYTES = b"series,utc_ns\r\nreference-air,1704067200000000000\r\n"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def iso(key):
    return np.datetime_as_string(np.datetime64(key, "ns"), unit="ns") + "Z"


def request_config(*, kind="constant", query=(EPOCH,), fit=(EPOCH,), support=(), action="refit"):
    config = json.loads(EXAMPLE.read_bytes())
    target, _ = config["target_profiles"]
    target.update(selected_kind=kind, fit_action=action, timestamp_convention="instant",
                  selection_evidence="frozen synthetic selection",
                  model_support_start_utc=iso(min(query)), model_support_end_utc=iso(max(query)),
                  required_timestamp_count=len(query), timestamps=dict(query=list(map(iso, query)), history=[],
                                                                       boundary=[], lag_1h=[], lag_24h=[]))
    config["target_profiles"] = [target]
    reference, = config["reference_profiles"]
    keys = sorted(set(fit) | set(support))
    reference.update(support_start_utc=iso(keys[0]), support_end_utc=iso(keys[-1]),
                     required_timestamp_count=len(keys), timestamps=dict(fit=list(map(iso, fit)), support=list(map(iso, support))))
    return config


def admit(tmp_path, config, *, observations=b"[]", exclusions=b"[]", saved=None, saved_support=None):
    request = deepcopy(config)
    context = request["context"]
    context.update(reference_snapshot_sha256=sha(observations), exclusions_sha256=sha(exclusions))
    sources = {"reference_snapshot": observations, "exclusions": exclusions}
    if saved is not None:
        sources["saved_application"] = saved
    request["source_identities"] = [dict(id=role, role=role, sha256=sha(data)) for role, data in sources.items()]
    for path, data in (saved_support or {}).items():
        request["source_identities"].append(dict(id=path, role="saved_support", sha256=sha(data)))
    pin_recipe(request)
    path = tmp_path / "request.json"
    data = encoded(request)
    path.write_bytes(data)
    return admit_request(path, request_sha256=sha(data), context_id=context["id"],
                         kind=context["kind"], recipe_sha256=context["recipe_sha256"])


def aligned_rows(request, raw_reference):
    targets = [dict(target_series_id=t["target_series_id"], mapping_id=t["mapping_id"],
                    calibration_id=t["calibration_id"], timestamp_utc=k, era_raw_c=20.0, availability="available")
               for t in request["target_profiles"] for k in t["required_utc_ns"]]
    refs = [dict(reference_series_id=p["reference_series_id"], mapping_id=p["mapping_id"], timestamp_utc=k,
                 era_raw_c=raw_reference.get(k), availability="available" if raw_reference.get(k) is not None else "raw_missing")
            for p in request["reference_profiles"] for k in p["required_utc_ns"]]
    return dict(target_rows=targets, reference_rows=list(reversed(refs)))


def observation(key, value, *, original=True):
    return dict(reference_series_id=REF_ID, timestamp_utc=iso(key), value_c=value, original=original)


def saved_record(target, request, kind, coef):
    fit = request["reference_profiles"][0]["required_utc_ns"]
    support = (dict(n=len(fit), start_utc=iso(fit[0]), end_utc=iso(fit[-1]),
                    rows_sha256=sha(encoded(fit)), member=None) if coef else None)
    return dict(calibration_id=target["calibration_id"], target_series_id=target["target_series_id"],
                reference_series_id=target["reference_series_id"], selected_kind=target["selected_kind"],
                effective_kind=kind, coef=coef, fit_support=support, epoch_utc=iso(EPOCH), period_days=365.2425,
                mode="saved_application", selection_evidence="frozen synthetic selection", fallback_reason=None,
                exclusions_sha256=request["context"]["exclusions_sha256"],
                reference_snapshot_sha256=request["context"]["reference_snapshot_sha256"],
                profile_binding=profile_binding(target, request))


def saved_document(records):
    return encoded(dict(schema="ecofill.climate_calibrations/1", context_kind="application",
                        correction_engine=ENGINE, records=records))


def test_effective_source_bytes_and_drift_before_execution(tmp_path, monkeypatch):
    source = (PACKET / "ecofill_era5_math.py").read_bytes()
    assert sha(source) == RELEASE
    assert correction.ENGINE_PATH.read_bytes() == source
    module, identity = correction.load_engine()
    assert identity == ENGINE
    assert Path(module.fit_correction.__code__.co_filename).resolve() == correction.ENGINE_PATH.resolve()
    altered = tmp_path / "ecofill_era5_math.py"
    altered.write_bytes(source + b'\nraise AssertionError("unverified helper executed")\n')
    monkeypatch.setattr(correction, "ENGINE_PATH", altered)
    with pytest.raises(ValueError):
        correction.load_engine()


def test_packaged_vectors_after_native_alignment_at_each_target_key(tmp_path):
    manifest = json.loads((PACKET / "manifest.json").read_bytes())
    (fixture_name,) = [name for name in manifest["sha256"] if name.startswith("fixtures/")]
    data = (PACKET / fixture_name).read_bytes()
    assert sha(data) == manifest["sha256"][fixture_name]
    fixture = json.loads(data)
    assert len(fixture["correction_cases"]) == 5
    assert fixture["numeric_absolute_tolerance_c"] == 1e-10
    for case in fixture["correction_cases"]:
        key = EPOCH + int(Decimal(str(case["elapsed_days"])) * DAY)
        floor = key // HOUR * HOUR
        config = request_config(kind=case["kind"], query=[key], fit=[EPOCH, EPOCH + 90 * DAY, EPOCH + 180 * DAY],
                                action="reuse")
        config["context"]["kind"] = "replay"
        request = admit(tmp_path, config)
        target = request["target_profiles"][0]
        saved = saved_document([saved_record(target, request, case["kind"], case["coef"])])
        request = admit(tmp_path, config, saved=saved)
        first = case["aligned_raw_c"] - 4.0 * ((key - floor) / HOUR)
        extraction = dict(utc=[iso(floor + i * HOUR) for i in range(3)],
                          mapping_records={"tower-grid": dict(physical_series_id="synthetic-tower", status="mapped")},
                          era_raw_c={"tower-grid": [first + 4.0 * i for i in range(3)]})
        aligned = align_grids(request, {"target": extraction}, {"tower-grid": "target", "reference-grid": "ref"})
        result = correction.correct_grids(request, aligned, saved=saved)
        row, = result["predictors"]
        assert row["timestamp_utc"] == key
        assert row["era_raw_c"] == pytest.approx(case["aligned_raw_c"], rel=0, abs=1e-10)
        assert row["E_c"] == pytest.approx(case["expected_E_c"], rel=0, abs=1e-10)
        assert row["availability"] == "available"
        assert result["correction_engine"] == ENGINE


@pytest.mark.parametrize("kind", ["constant", "seasonal"])
def test_permissible_refit_and_excluded_label_perturbation(tmp_path, kind):
    keys = [EPOCH + d * DAY for d in (0, 28, 56, 84, 112, 140, 168, 196, 224)]
    queries = [EPOCH + HOUR // 2, EPOCH + 210 * DAY + HOUR // 2]
    config = request_config(kind=kind, query=queries, fit=keys[:-1], support=keys[-1:])
    raw = {k: 8.0 + i / 2 for i, k in enumerate(keys)}
    raw[keys[4]] = None

    def residual(k):
        phase = 2 * math.pi * (k - EPOCH) / DAY / 365.2425
        return 2.5 if kind == "constant" else 1 + 2 * math.sin(phase) - 3 * math.cos(phase)

    observations = [observation(k, (raw[k] or 0) + residual(k)) for k in keys]
    observations[2]["original"] = False
    observations[6]["value_c"] = None
    excluded = encoded([dict(reference_series_id=REF_ID, timestamp_utc=iso(keys[3]))])
    results = []
    for perturb in (False, True):
        if perturb:
            for i in (2, 3, 4, 8):
                observations[i]["value_c"] = -800 - i
        snapshot = encoded(list(reversed(observations)))
        request = admit(tmp_path, config, observations=snapshot, exclusions=excluded)
        aligned = aligned_rows(request, raw)
        result = correction.correct_grids(request, aligned, observations=snapshot, exclusions=excluded)
        cal, = result["calibrations"]["records"]
        assert cal["selected_kind"] == cal["effective_kind"] == kind
        assert cal["mode"] == "refit"
        assert cal["fallback_reason"] is None
        assert cal["selection_evidence"] == "frozen synthetic selection"
        assert cal["reference_series_id"] == REF_ID
        assert cal["reference_snapshot_sha256"] == sha(snapshot)
        assert cal["exclusions_sha256"] == sha(excluded)
        assert cal["out_of_fit_period_utc_ns"] == [queries[-1]]
        eligible = [keys[i] for i in (0, 1, 5, 7)]
        support = cal["fit_support"]
        assert support["n"] == len(eligible)
        assert utc_ns(support["start_utc"]) == eligible[0]
        assert utc_ns(support["end_utc"]) == eligible[-1]
        assert support["rows_sha256"] == sha(encoded(eligible))
        assert result["support"][support["member"]] == encoded(eligible)
        values = [r["E_c"] for r in result["predictors"]]
        assert values == pytest.approx([20.0 + residual(k) for k in queries], rel=0, abs=1e-10)
        assert cal["coef"] == pytest.approx([2.5] if kind == "constant" else [1, 2, -3], rel=0, abs=1e-10)
        results.append((cal["coef"], values))
    assert results[0] == results[1]


@pytest.mark.parametrize("n,eligible,expected_kind", [(2, True, "constant"), (4, True, "constant"), (4, False, "raw")])
def test_rank_condition_and_empty_support_fallback(tmp_path, n, eligible, expected_kind):
    keys = [EPOCH + i * HOUR for i in range(n)]
    config = request_config(kind="seasonal", fit=keys)
    snapshot = encoded([observation(k, 13.0, original=eligible) for k in keys])
    request = admit(tmp_path, config, observations=snapshot)
    aligned = aligned_rows(request, dict.fromkeys(keys, 10.0))
    if n == 4:
        engine, _ = correction.load_engine()
        matrix = engine.design(np.array(keys, dtype=np.int64), "seasonal")
        xtx = matrix.T @ matrix
        assert np.linalg.cond(xtx) > 1e10
        assert np.linalg.matrix_rank(xtx, tol=1e-9 * np.abs(xtx).max()) < 3
    result = correction.correct_grids(request, aligned, observations=snapshot, exclusions=b"[]")
    cal, = result["calibrations"]["records"]
    assert cal["selected_kind"] == "seasonal"
    assert cal["effective_kind"] == expected_kind
    assert cal["coef"] == pytest.approx([3] if eligible else [], rel=0, abs=1e-10)
    assert cal["fallback_reason"]
    assert cal["fit_support"]["n"] == (n if eligible else 0)
    assert result["predictors"][0]["E_c"] == pytest.approx(23.0 if eligible else 20.0, rel=0, abs=1e-10)


@pytest.mark.parametrize("context_kind", ["application", "replay"])
def test_saved_raw_none_missing_and_fitted_targets_are_isolated(tmp_path, context_kind):
    keys = [EPOCH, EPOCH + HOUR]
    config = request_config(action="reuse", query=keys)
    config["context"]["kind"] = context_kind
    base = config["target_profiles"][0]
    config["target_profiles"] = [
        dict(base, target_series_id=name, calibration_id="cal-" + name, selected_kind=kind)
        for name, kind in (("saved-raw", "raw"), ("saved-none", "seasonal"), ("absent", "constant"), ("saved-fit", "constant"))
    ]
    snapshot = encoded([observation(EPOCH, 27.0)])
    request = admit(tmp_path, config, observations=snapshot)
    raw, historical, _, fitted = request["target_profiles"]
    raw_record = saved_record(raw, request, "raw", [])
    raw_record.update(reference_snapshot_sha256=None, selection_evidence="saved raw selection")
    historical_record = saved_record(historical, request, None, [])
    historical_record.update(reference_snapshot_sha256=None, selection_evidence="historical selection")
    fitted_record = saved_record(fitted, request, "constant", [7.0])
    fitted_record["selection_evidence"] = "saved constant selection"
    saved_records = [raw_record, historical_record, fitted_record]
    saved = saved_document(saved_records)
    request = admit(tmp_path, config, observations=snapshot, saved=saved)
    extraction = dict(utc=[iso(EPOCH + i * HOUR) for i in range(3)],
                      mapping_records={"tower-grid": dict(physical_series_id="synthetic-tower", status="mapped")},
                      era_raw_c={"tower-grid": [20.0, 24.0, 28.0]})
    aligned = align_grids(request, {"target": extraction}, {"tower-grid": "target", "reference-grid": "ref"})
    unchanged = deepcopy((request, aligned))
    result = correction.correct_grids(request, aligned, saved=saved)
    records = {c["target_series_id"]: c for c in result["calibrations"]["records"]}
    rows = {name: [r for r in result["predictors"] if r["target_series_id"] == name] for name in records}
    for target in request["target_profiles"]:
        name = target["target_series_id"]
        _calibration(records[name], target, request["context"], set(result["support"]))
        assert [r["timestamp_utc"] for r in rows[name]] == keys
        assert [r["era_raw_c"] for r in rows[name]] == [20.0, 24.0]
    for prior in (raw_record, historical_record):
        name = prior["target_series_id"]
        record = records[name]
        assert record["mode"] == "saved_application"
        assert record["effective_kind"] == "raw"
        assert record["saved_effective_kind"] == prior["effective_kind"]
        assert record["selection_evidence"] == prior["selection_evidence"]
        assert record["reference_snapshot_sha256"] is None
        assert record["fit_support"] is None
        assert [r["E_c"] for r in rows[name]] == [20.0, 24.0]
        assert [r["availability"] for r in rows[name]] == ["available", "available"]
    assert records["saved-none"]["fallback_reason"] == "historical_none_application"
    fitted_cal = records["saved-fit"]
    assert fitted_cal["mode"] == "saved_application"
    assert fitted_cal["effective_kind"] == "constant"
    assert fitted_cal["coef"] == [7.0]
    assert fitted_cal["reference_snapshot_sha256"] == sha(snapshot)
    assert fitted_cal["fit_support"] == fitted_record["fit_support"]
    assert fitted_cal["selection_evidence"] == fitted_record["selection_evidence"]
    assert fitted_cal["out_of_fit_period_utc_ns"] == [EPOCH + HOUR]
    assert [r["E_c"] for r in rows["saved-fit"]] == [27.0, 31.0]
    assert [r["availability"] for r in rows["saved-fit"]] == ["available", "available"]
    assert records["absent"]["mode"] == "unavailable"
    assert records["absent"]["selection_evidence"] == base["selection_evidence"]
    assert [r["E_c"] for r in rows["absent"]] == [None, None]
    assert [r["availability"] for r in rows["absent"]] == ["correction_unavailable", "correction_unavailable"]
    assert (request, aligned) == unchanged
    assert saved == saved_document(saved_records)
    assert sha(saved) == next(s["sha256"] for s in request["source_identities"] if s["role"] == "saved_application")
    fields = request, result["calibrations"], result["predictors"]
    assert result["correction_id"] == correction.product_identity(ENGINE, *fields)
    assert result["correction_id"] != correction.product_identity(dict(ENGINE, source_sha256="1" * 64), *fields)
    with pytest.raises(ValueError):
        correction.correct_grids(request, aligned, saved=saved + b" ")


@pytest.mark.parametrize("context_kind", ["application", "replay"])
@pytest.mark.parametrize("with_inline_keys", [False, True])
def test_reuse_preserves_separately_bound_support_bytes(tmp_path, context_kind, with_inline_keys):
    config = request_config(action="reuse")
    config["context"]["kind"] = context_kind
    request = admit(tmp_path, config)
    target, = request["target_profiles"]
    record = saved_record(target, request, "constant", [7.0])
    path = CSV_SUPPORT_PATH
    data = CSV_SUPPORT_BYTES
    record["fit_support"]["member"] = path
    # This producer hashes its CSV rows. The named file includes a header.
    record["fit_support"]["rows_sha256"] = sha(data.split(b"\r\n", 1)[1])
    if with_inline_keys:
        record["fit_support"]["utc_ns"] = [EPOCH]
    saved = saved_document([record])
    request = admit(tmp_path, config, saved=saved, saved_support={path: data})
    aligned = aligned_rows(request, {EPOCH: 100.0})
    result = correction.correct_grids(request, aligned, saved=saved, saved_support={path: data})
    assert result["predictors"][0]["E_c"] == 27.0
    assert result["calibrations"]["records"][0]["fit_support"] == record["fit_support"]
    assert result["support"] == {path: data}
    missing = correction.correct_grids(request, aligned, saved=saved)
    assert missing["predictors"][0]["availability"] == "correction_unavailable"
    assert missing["calibrations"]["records"][0]["selection_evidence"] == target["selection_evidence"]
    with pytest.raises(ValueError, match="support bytes"):
        correction.correct_grids(request, aligned, saved=saved, saved_support={path: data + b" "})


@pytest.mark.parametrize("context_kind", ["application", "replay"])
def test_missing_unpinned_csv_support_leaves_other_target_correctable(tmp_path, context_kind):
    config = request_config(action="reuse")
    config["context"]["kind"] = context_kind
    base = config["target_profiles"][0]
    config["target_profiles"].append(dict(
        base, target_series_id="other-target", calibration_id="cal-other-target",
        model_support_end_utc=iso(EPOCH + HOUR),
        required_timestamp_count=2, timestamps=dict(base["timestamps"], query=[iso(EPOCH), iso(EPOCH + HOUR)]),
    ))
    request = admit(tmp_path, config)
    missing, other = request["target_profiles"]
    missing_record = saved_record(missing, request, "constant", [2.0])
    missing_record["selection_evidence"] = "selection from the saved application"
    missing_record["fit_support"].update(
        member=CSV_SUPPORT_PATH, utc_ns=[EPOCH],
        rows_sha256=sha(CSV_SUPPORT_BYTES.split(b"\r\n", 1)[1]),
    )
    other_record = saved_record(other, request, "constant", [7.0])
    saved = saved_document([missing_record, other_record])
    request = admit(tmp_path, config, saved=saved)
    result = correction.correct_grids(request, aligned_rows(request, {EPOCH: 100.0}), saved=saved)

    unavailable, *corrected = result["predictors"]
    assert unavailable["target_series_id"] == missing["target_series_id"]
    assert unavailable["timestamp_utc"] == EPOCH
    assert unavailable["era_raw_c"] == 20.0
    assert unavailable["E_c"] is None
    assert unavailable["availability"] == "correction_unavailable"
    assert [row["target_series_id"] for row in corrected] == [other["target_series_id"]] * 2
    assert [row["timestamp_utc"] for row in corrected] == [EPOCH, EPOCH + HOUR]
    assert [row["E_c"] for row in corrected] == [27.0, 27.0]
    assert [row["availability"] for row in corrected] == ["available", "available"]
    unavailable_cal, valid_cal = result["calibrations"]["records"]
    assert unavailable_cal["mode"] == "unavailable"
    assert unavailable_cal["fallback_reason"] == "missing_saved_fit_support_member"
    assert unavailable_cal["selection_evidence"] == missing_record["selection_evidence"]
    assert unavailable_cal["fit_support"] is None
    assert valid_cal["calibration_id"] == other_record["calibration_id"]
    assert valid_cal["mode"] == "saved_application"
    assert valid_cal["effective_kind"] == "constant"
    assert valid_cal["coef"] == [7.0]
    assert valid_cal["fit_support"] == other_record["fit_support"]
    assert valid_cal["selection_evidence"] == other_record["selection_evidence"]
    assert valid_cal["out_of_fit_period_utc_ns"] == [EPOCH + HOUR]
    assert result["support"] == {}
    assert saved == saved_document([missing_record, other_record])


@pytest.mark.parametrize("field", ["observations", "exclusions"])
def test_rejects_changed_refit_inputs_before_using_labels(tmp_path, field):
    snapshot = encoded([observation(EPOCH, 12.0)])
    request = admit(tmp_path, request_config(), observations=snapshot)
    inputs = dict(observations=snapshot, exclusions=b"[]")
    inputs[field] += b" "
    with pytest.raises(ValueError):
        correction.correct_grids(request, aligned_rows(request, {EPOCH: 10.0}), **inputs)


def test_prior_fitted_version_replays_and_new_refit_leaves_it_immutable(tmp_path):
    config = request_config()
    snapshot = encoded([observation(EPOCH, 12)])
    request = admit(tmp_path, config, observations=snapshot)
    aligned = aligned_rows(request, {EPOCH: 10.0})
    first = correction.correct_grids(request, aligned, observations=snapshot, exclusions=b"[]")
    saved = encoded(first["calibrations"])
    assert first["predictors"][0]["E_c"] == 22.0
    cal, = first["calibrations"]["records"]
    assert cal["coef"] == [2.0]
    assert cal["fit_support"]["n"] == 1
    assert cal["mode"] == "refit"

    updated = encoded([observation(EPOCH, 15)])
    fresh_request = admit(tmp_path, config, observations=updated)
    fresh = correction.correct_grids(fresh_request, aligned, observations=updated, exclusions=b"[]")
    assert fresh["correction_id"] != first["correction_id"]
    assert fresh["calibrations"]["records"][0]["coef"] == [5.0]
    assert fresh["predictors"][0]["E_c"] == 25.0

    config["context"]["kind"] = "replay"
    config["target_profiles"][0]["fit_action"] = "reuse"
    replay_request = admit(tmp_path, config, observations=snapshot, saved=saved)
    replay = correction.correct_grids(replay_request, aligned, saved=saved)
    restored, = replay["calibrations"]["records"]
    assert restored["mode"] == "saved_application"
    assert restored["saved_mode"] == "refit"
    assert restored["coef"] == [2.0]
    assert restored["fit_support"] == cal["fit_support"]
    assert replay["support"] == first["support"]
    assert replay["predictors"] == first["predictors"]
    assert encoded(first["calibrations"]) == saved


@pytest.mark.parametrize("mismatch,kind,coef", [
    ("profile", "constant", [2.0]),
    ("snapshot", "constant", [2.0]),
    ("snapshot", "raw", []),
    ("null_snapshot", "constant", [2.0]),
    ("null_snapshot", "seasonal", [2.0, 1.0, 3.0]),
    ("exclusions", "constant", [2.0]),
    ("exclusions", "raw", []),
    ("engine", "constant", [2.0]),
    ("context_kind", "constant", [2.0]),
])
def test_repinned_saved_evidence_must_match_its_context_and_grid(tmp_path, mismatch, kind, coef):
    config = request_config(kind=kind, action="reuse")
    request = admit(tmp_path, config)
    target, = request["target_profiles"]
    record = saved_record(target, request, kind, coef)
    document = json.loads(saved_document([record]))
    if mismatch == "profile":
        document["records"][0]["profile_binding"]["reference"]["mapping_id"] = "other-grid"
    elif mismatch == "engine":
        document["correction_engine"]["source_sha256"] = "f" * 64
    elif mismatch == "context_kind":
        document["context_kind"] = "replay"
    elif mismatch == "exclusions":
        document["records"][0]["exclusions_sha256"] = "f" * 64
    else:
        document["records"][0]["reference_snapshot_sha256"] = None if mismatch == "null_snapshot" else "f" * 64
    saved = encoded(document)
    request = admit(tmp_path, config, saved=saved)
    with pytest.raises(ValueError):
        correction.correct_grids(request, aligned_rows(request, {EPOCH: 10.0}), saved=saved)
