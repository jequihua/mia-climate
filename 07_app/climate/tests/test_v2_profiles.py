"""Exercise the caller's frozen v2 request through script 10."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest


PRODUCT = Path(__file__).resolve().parents[1]
CLI = PRODUCT / "scripts" / "10_prepare_ecofill_predictors.py"
EXAMPLE = PRODUCT / "configs" / "ecofill_v2" / "application.json"
CONTRACT_FILES = {
    "climate_predictors_v2.md": "5e3c7b9f6ef35533c63dd62f1a5e87f8be062f25e6a4e76815810d7af8edcda7",
    "contract_v2.json": "f2c045789f1317c3c6173eb065919c30957b05477280d5886a19787242e4e92d",
    "conformance_v2.json": "87e777d2772563be8e9554062b62f4fe42660244a9664600e2e39c431d90e5ed",
    "era5_math_api_v1.md": "30f28e09b5cd4f977aa6020157011979cdcf17c3142fa3646e788114e02e39b8",
}


@pytest.fixture
def request_config():
    return json.loads(EXAMPLE.read_bytes())


def pin_recipe(config):
    fields = ("calibration_id", "selected_kind", "fit_action", "reference_series_id", "reference_mapping_id")
    recipe = {p["target_series_id"]: {k: p[k] for k in fields} for p in config["target_profiles"]}
    payload = json.dumps(recipe, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    config["context"]["recipe_sha256"] = hashlib.sha256(payload).hexdigest()


def admit(tmp_path, config, *, text=None, success=True, **pins):
    path = tmp_path / "request.json"
    payload = (json.dumps(config) if text is None else text).encode()
    path.write_bytes(payload)
    context = config["context"]
    expected = {
        "request-sha256": hashlib.sha256(payload).hexdigest(),
        "context-id": context["id"], "recipe-sha256": context["recipe_sha256"], "kind": context["kind"],
    }
    expected.update(pins)
    args = [sys.executable, "-B", CLI, "admit-v2", "--config", path]
    for key, value in expected.items():
        args.extend(("--" + key, value))
    result = subprocess.run(args, cwd=tmp_path, capture_output=True, text=True, timeout=30)
    if success:
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)
    assert result.returncode == 2, (result.stderr, result.stdout)
    assert "Traceback" not in result.stderr


def test_application_binds_both_recipes_and_all_four_contracts(tmp_path, request_config):
    result = admit(tmp_path, request_config)
    assert result["contract_sha256"] == CONTRACT_FILES
    assert result["context"] == request_config["context"]
    assert result["source_identities"] == request_config["source_identities"]
    air, soil = result["target_profiles"]
    assert air["physical_series_id"] == soil["physical_series_id"]
    assert air["variable"] != soil["variable"]
    assert air["calibration_id"] != soil["calibration_id"]
    assert air["selected_kind"] == "constant"
    assert air["fit_action"] == "refit"
    assert soil["selected_kind"] == "seasonal"
    assert soil["fit_action"] == "reuse"
    reference, = result["reference_profiles"]
    for target in (air, soil):
        assert target["reference_series_id"] == reference["reference_series_id"]
        assert target["reference_mapping_id"] == reference["mapping_id"]
        assert target["cadence_minutes"] == 30
    assert reference["cadence_minutes"] == 60


def test_exact_union_on_each_native_grid(tmp_path, request_config):
    # One shared native phase, offset 7 ns from the hour. The purposes overlap.
    history = "2024-01-01T00:00:00.000000007Z"
    lag_day = "2024-01-07T01:00:00.000000007Z"
    lag_hour = "2024-01-08T00:00:00.000000007Z"
    boundary = "2024-01-08T00:30:00.000000007Z"
    query = "2024-01-08T01:00:00.000000007Z"
    for target in request_config["target_profiles"]:
        target.update(
            timestamps=dict(history=[history, lag_hour], boundary=[boundary], query=[query],
                            lag_1h=[lag_hour], lag_24h=[lag_day]),
            model_support_start_utc=history, model_support_end_utc=query, required_timestamp_count=5,
        )
    reference, = request_config["reference_profiles"]
    reference.update(
        timestamps=dict(fit=[history, lag_day], support=[lag_day, lag_hour]),
        support_start_utc=history, support_end_utc=lag_hour, required_timestamp_count=3,
    )
    result = admit(tmp_path, request_config)
    jan1 = 1_704_067_200_000_000_007
    hour = 3_600_000_000_000
    for target in result["target_profiles"]:
        assert target["required_utc_ns"] == [
            jan1, jan1 + 145 * hour, jan1 + 168 * hour,
            jan1 + 168 * hour + hour // 2, jan1 + 169 * hour,
        ]
    assert result["reference_profiles"][0]["required_utc_ns"] == [jan1, jan1 + 145 * hour, jan1 + 168 * hour]


def test_replay_reuses_every_selected_recipe(tmp_path, request_config):
    request_config["context"]["kind"] = "replay"
    for target in request_config["target_profiles"]:
        target["fit_action"] = "reuse"
    pin_recipe(request_config)
    result = admit(tmp_path, request_config)
    assert result["context"]["kind"] == "replay"
    assert [t["fit_action"] for t in result["target_profiles"]] == ["reuse", "reuse"]


def test_raw_only_request_without_reference(tmp_path, request_config):
    request_config["reference_profiles"] = []
    del request_config["target_profiles"][1:]
    target, = request_config["target_profiles"]
    target.update(selected_kind="raw", fit_action="reuse", reference_series_id=None, reference_mapping_id=None)
    request_config["context"]["reference_snapshot_sha256"] = None
    request_config["source_identities"] = [
        item for item in request_config["source_identities"] if item["role"] != "reference_snapshot"
    ]
    pin_recipe(request_config)
    result = admit(tmp_path, request_config)
    assert result["reference_profiles"] == []
    raw, = result["target_profiles"]
    assert raw["selected_kind"] == "raw"
    assert raw["reference_series_id"] is None


@pytest.mark.parametrize("filename", CONTRACT_FILES)
def test_rejects_each_drifted_contract(tmp_path, request_config, filename):
    request_config["contract_sha256"][filename] = "0" * 64
    admit(tmp_path, request_config, success=False)


@pytest.mark.parametrize("field,value", [
    ("request-sha256", "0" * 64), ("context-id", "other-context"),
    ("recipe-sha256", "0" * 64), ("kind", "replay"),
])
def test_rejects_disagreement_with_caller(tmp_path, request_config, field, value):
    admit(tmp_path, request_config, success=False, **{field: value})


@pytest.mark.parametrize("key", ["kind", "id"])
def test_rejects_duplicate_json_fields(tmp_path, request_config, key):
    original = json.dumps(request_config)
    token = json.dumps(key) + ": "
    duplicate = original.replace(token, token + '"shadow", ' + token, 1)
    assert original != duplicate
    admit(tmp_path, request_config, text=duplicate, success=False)


@pytest.mark.parametrize("collection", ["target_profiles", "reference_profiles", "source_identities"])
def test_rejects_duplicate_identities(tmp_path, request_config, collection):
    records = request_config[collection]
    records.append(records[0])
    admit(tmp_path, request_config, success=False)


@pytest.mark.parametrize("field", ["reference_snapshot_sha256", "exclusions_sha256"])
def test_rejects_drift_from_bound_source(tmp_path, request_config, field):
    request_config["context"][field] = "0" * 64
    admit(tmp_path, request_config, success=False)


def test_rejects_recipe_change_even_if_context_keeps_pinned_digest(tmp_path, request_config):
    request_config["target_profiles"][0]["fit_action"] = "reuse"
    admit(tmp_path, request_config, success=False)


@pytest.mark.parametrize("kind", ["evaluation", "replay"])
def test_rejects_evaluation_and_replay_with_refit(tmp_path, request_config, kind):
    request_config["context"]["kind"] = kind
    admit(tmp_path, request_config, success=False)


@pytest.mark.parametrize("collection,purpose", [("target_profiles", "query"), ("reference_profiles", "fit")])
def test_rejects_duplicate_utc_keys_within_a_purpose(tmp_path, request_config, collection, purpose):
    times = request_config[collection][0]["timestamps"][purpose]
    times.append(times[0].replace("Z", "+00:00"))
    admit(tmp_path, request_config, success=False)


@pytest.mark.parametrize("collection,field", [
    ("target_profiles", "model_support_start_utc"), ("target_profiles", "model_support_end_utc"),
    ("reference_profiles", "support_start_utc"), ("reference_profiles", "support_end_utc"),
    ("target_profiles", "required_timestamp_count"), ("reference_profiles", "required_timestamp_count"),
])
def test_rejects_incorrect_native_grid_extent(tmp_path, request_config, collection, field):
    profile = request_config[collection][0]
    profile[field] = 900 if field == "required_timestamp_count" else "2022-01-01T00:00:00Z"
    admit(tmp_path, request_config, success=False)


def test_delivery_only_timestamps_cannot_satisfy_model_request(tmp_path, request_config):
    timestamps = request_config["target_profiles"][0]["timestamps"]
    for purpose in ("history", "boundary", "lag_1h", "lag_24h"):
        timestamps[purpose] = []
    admit(tmp_path, request_config, success=False)


@pytest.mark.parametrize("collection,cadence", [("target_profiles", 60), ("reference_profiles", 120)])
def test_rejects_mixed_native_phases_with_correct_span_and_count(tmp_path, request_config, collection, cadence):
    request_config[collection][0]["cadence_minutes"] = cadence
    admit(tmp_path, request_config, success=False)
