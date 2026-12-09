"""Use the real hourly CLI and an in-memory create-only object store."""

import json
from pathlib import Path
import sys
from unittest.mock import MagicMock, Mock

import pytest


ROOT = Path(__file__).resolve().parents[3]
PRODUCT = ROOT / "07_app/climate"
sys.path.insert(0, str(ROOT / "06_infra/cloudrun"))
import transfer
from offline_pilot import Store, check_pilot, input_set, pilot_config

DEMO = PRODUCT / "configs/ecofill_demo"
INPUT = "inputs/demo"
OUT = "versions/demo"
ARCHIVE = "archive/synthetic/base.nc"
ENGINE = "651699a75f63aafe4a5781cb076fe5c1398c27569191da08d296c6639ac84059"


@pytest.fixture
def job(monkeypatch):
    monkeypatch.setattr(transfer, "CLI", PRODUCT / "scripts/10_prepare_ecofill_predictors.py")
    store = Store()
    names = ("application.json", "region.json", "region.geojson", "synthetic_hourly.nc")
    pin = input_set(store, INPUT, {name: (DEMO / name).read_bytes() for name in names})
    return store, pin


def test_pilot_entry_point_and_pinned_reader(monkeypatch, tmp_path):
    monkeypatch.setattr(transfer, "CLI", PRODUCT / "scripts/10_prepare_ecofill_predictors.py")
    check_pilot(DEMO, tmp_path / "reader")


@pytest.mark.parametrize("case,error,calls", [
    ("two regions", "one region", 0), ("two months", "one request", 0),
    ("two days", "one UTC day", 0), ("failed retrieval", "complete hourly response", 1),
])
def test_pilot_refuses_before_publication(monkeypatch, case, error, calls):
    store = Store()
    config = pilot_config(DEMO)
    region = config["regions"]["west"]
    documents = {name: (DEMO / name).read_bytes() for name in ("region.json", "region.geojson")}
    if case == "two regions":
        config["regions"]["east"] = dict(region, region_manifest="east.json")
        documents["east.json"] = json.dumps(dict(json.loads(documents["region.json"]), region_id="east")).encode()
    elif case == "two months":
        region["plan"]["end_date"] = "2025-02-01"
    elif case == "two days":
        region["plan"]["end_date"] = "2025-01-03"
    documents["application.json"] = json.dumps(config).encode()
    pin = input_set(store, INPUT, documents)
    factory = Mock()
    factory.return_value.retrieve.side_effect = TimeoutError
    monkeypatch.setattr(transfer, "load_cdsapi_client", factory)
    with pytest.raises(ValueError, match=error):
        transfer.execute(store, INPUT, pin, OUT, "application", mode="pilot")
    assert factory.call_count == calls
    assert factory.return_value.retrieve.call_count == calls
    assert not any(key.startswith(OUT + "/") for key in store.objects)


def test_interrupted_upload_retry_duplicate_and_fresh_reader(job, tmp_path):
    store, pin = job
    store.stop_at = OUT + "/exchange/predictors.parquet"
    with pytest.raises(InterruptedError):
        transfer.execute(store, INPUT, pin, OUT, "application")
    assert OUT + "/exchange/calibration.json" in store.objects
    assert OUT + "/manifest.json" not in store.objects
    with pytest.raises(KeyError):
        transfer.read_version(store, OUT, pin, tmp_path / "incomplete", "application")
    assert not (tmp_path / "incomplete").exists()
    partial = store.objects.copy()
    store.stop_at = None
    result = transfer.execute(store, INPUT, pin, OUT, "application")
    assert list(store.objects)[-1] == OUT + "/manifest.json"
    assert partial.items() <= store.objects.items()
    complete = store.objects.copy()
    assert transfer.execute(store, INPUT, pin, OUT, "application") == result
    assert store.objects == complete
    verified = transfer.read_version(store, OUT, result["manifest"], tmp_path / "reader", "application")
    assert verified["version_id"] == result["version_id"]
    assert verified["scope"] == "application"
    assert verified["unavailable_query_rows"] == 2


@pytest.mark.parametrize("name", ["exchange/predictors.parquet", "manifest.json"])
def test_conflicting_object_is_preserved(job, name):
    store, pin = job
    key = OUT + "/" + name
    gen = store.create(key, b"other content")
    with pytest.raises(ValueError, match="digest mismatch"):
        transfer.execute(store, INPUT, pin, OUT, "application")
    assert store.read(key, gen) == b"other content"
    if name != "manifest.json":
        assert OUT + "/manifest.json" not in store.objects


@pytest.mark.parametrize("field,value,error", [
    ("generation", "999", KeyError), ("sha256", "sha256:" + "0" * 64, ValueError),
])
def test_rejects_unpinned_input_before_publishing(job, field, value, error):
    store, pin = job
    with pytest.raises(error):
        transfer.execute(store, INPUT, dict(pin, **{field: value}), OUT, "application")
    assert not any(key.startswith(OUT + "/") for key in store.objects)


@pytest.mark.parametrize("name", ["../outside", "C:/outside", "path\\alias", "a//b", "sub/CON"])
def test_rejects_unsafe_paths(name):
    with pytest.raises(ValueError):
        transfer.portable(name)


def test_corrupt_pinned_member_is_rejected_before_cli(job):
    store, pin = job
    key = INPUT + "/sources/synthetic_hourly.nc"
    store.objects[key] = (store.current(key), b"corrupt")
    with pytest.raises(ValueError, match="digest mismatch"):
        transfer.execute(store, INPUT, pin, OUT, "application")
    assert not any(key.startswith(OUT + "/") for key in store.objects)


def test_gcs_create_uses_generation_zero_and_distinguishes_precondition_failure(monkeypatch):
    http = Mock()
    http.headers = {}
    http.get.return_value.json.return_value = {"access_token": "fixture"}
    monkeypatch.setattr(transfer.requests, "Session", lambda: http)
    store = transfer.Bucket("example")
    response = http.post.return_value
    response.status_code = 200
    response.json.return_value = {"generation": "27"}
    assert store.create("versions/v/file", b"bytes") == "27"
    assert http.post.call_args.kwargs["params"] == {
        "uploadType": "media", "name": "versions/v/file", "ifGenerationMatch": 0}
    response.status_code = 412
    with pytest.raises(FileExistsError):
        store.create("versions/v/file", b"bytes")


@pytest.fixture
def v2_job(monkeypatch, tmp_path):
    monkeypatch.setattr(transfer, "CLI", PRODUCT / "scripts/10_prepare_ecofill_predictors.py")
    case = ROOT / "04_delivery/m007"
    store = Store()

    def bind(key, data, name=None):
        return {"object": key if name is None else name, "generation": store.create(key, data),
                "sha256": transfer.digest(data)}

    archive = bind(ARCHIVE, (case / "inputs/base.nc").read_bytes())
    inputs = json.loads((case / "application.inputs.json").read_bytes())
    inputs["regions"]["synthetic"]["assets"][0]["path"] = "hourly.nc"
    context = (case / "application.context.json").read_bytes()
    context_path = tmp_path / "context.json"
    context_path.write_bytes(context)
    docs = {"request.json": (case / "application.request.json").read_bytes(),
            "inputs.json": json.dumps(inputs).encode(), "context.json": context}
    for name in ("alignment.nc", "exclusions.json", "observations.json", "seasonal_calibration.json"):
        path = "inputs/" + name
        docs[path] = (case / path).read_bytes()
    files = {name: bind(f"{INPUT}/sources/{name}", data, f"sources/{name}") for name, data in docs.items()}
    return store, {"archive": archive, "files": files}, context_path


def run_v2_job(store, manifest, context, **options):
    data = json.dumps(manifest).encode()
    key = INPUT + "/manifest.json"
    if key in store.objects:
        gen = store.current(key)
        assert store.read(key, gen) == data
    else:
        gen = store.create(key, data)
    pins = dict(context_sha256=transfer.digest(context.read_bytes()), engine_sha256=ENGINE)
    return transfer.execute(store, INPUT, {"generation": gen, "sha256": transfer.digest(data)}, OUT, None,
                            "staged-v2", **(pins | options))


def test_v2_interruption_resume_and_fresh_pinned_read(v2_job, tmp_path):
    store, manifest, context = v2_job
    store.stop_at = OUT + "/exchange/predictors.parquet"
    with pytest.raises(InterruptedError):
        run_v2_job(*v2_job)
    assert OUT + "/exchange/calibration.json" in store.objects
    assert OUT + "/manifest.json" not in store.objects
    partial = store.objects.copy()
    store.stop_at = None
    result = run_v2_job(*v2_job)
    assert partial.items() <= store.objects.items()
    assert list(store.objects)[-1] == OUT + "/manifest.json"
    assert store.objects[ARCHIVE][0] == manifest["archive"]["generation"]

    class PinnedReader:
        def read(self, key, gen, max_bytes):
            return store.read(key, gen, max_bytes)

    folder = tmp_path / "readback"
    recovered = transfer.read_v2(PinnedReader(), OUT, result["receipt"], folder, context, ENGINE)
    assert recovered == {key: result[key] for key in ("product_id", "manifest_sha256")}
    assert (folder / "predictors.parquet").exists()
    assert (folder / "reference_era.parquet").exists()
    with pytest.raises(ValueError, match="publication exceeds transfer budget"):
        transfer.read_v2(PinnedReader(), OUT, result["receipt"], tmp_path / "oversize", context, ENGINE,
                         output_limit=result["output_bytes"] - 1)
    assert not (tmp_path / "oversize").exists()
    key = OUT + "/exchange/predictors.parquet"
    gen, data = store.objects[key]
    store.objects[key] = (gen, bytes([data[0] ^ 1]) + data[1:])
    with pytest.raises(ValueError, match="object digest mismatch"):
        transfer.read_v2(PinnedReader(), OUT, result["receipt"], tmp_path / "corrupt", context, ENGINE)
    assert not (tmp_path / "corrupt/manifest.json").exists()


def test_v2_preserves_conflicting_generation(v2_job):
    store, _, _ = v2_job
    key = OUT + "/exchange/predictors.parquet"
    pin = store.create(key, b"different bytes")
    with pytest.raises(transfer.PublicationConflict):
        run_v2_job(*v2_job)
    assert store.read(key, pin) == b"different bytes"
    assert OUT + "/manifest.json" not in store.objects


@pytest.mark.parametrize("problem,message", [
    ("archive digest", "object digest mismatch"),
    ("document digest", "object digest mismatch"),
    ("context pin", "context digest differs"),
    ("engine pin", "validate-v2 failed"),
    ("outside path", "invalid relative transfer path"),
    ("archive alias", "aliased transfer file"),
    ("undeclared recipe", "must be declared"),
    ("byte budget", "object exceeds transfer budget"),
])
def test_v2_rejects_bad_inputs_before_publication(v2_job, problem, message):
    store, manifest, _ = v2_job
    pins = {}
    if problem == "archive digest":
        manifest["archive"]["sha256"] = "sha256:" + "0" * 64
    elif problem == "document digest":
        manifest["files"]["request.json"]["sha256"] = "sha256:" + "0" * 64
    elif problem == "context pin":
        pins["context_sha256"] = "sha256:" + "0" * 64
    elif problem == "engine pin":
        pins["engine_sha256"] = "0" * 64
    elif problem == "outside path":
        manifest["archive"]["object"] = "../outside.nc"
    elif problem == "archive alias":
        manifest["files"]["Hourly.nc"] = manifest["files"]["request.json"]
    elif problem == "undeclared recipe":
        manifest["recipe"] = "unknown.json"
    else:
        pins["input_limit"] = 1
    with pytest.raises(ValueError, match=message):
        run_v2_job(*v2_job, **pins)
    assert not any(key.startswith(OUT + "/") for key in store.objects)


@pytest.mark.parametrize("name", ["INPUT_LIMIT_MIB", "OUTPUT_LIMIT_MIB"])
@pytest.mark.parametrize("value", ["", "0", "-1", "1.5", "2GiB"])
def test_invalid_limit_fails_before_bucket_access(monkeypatch, name, value, capsys):
    monkeypatch.setenv("EXPECTED_SCOPE", "application")
    monkeypatch.setenv("BUCKET", "synthetic")
    monkeypatch.setenv(name, value)
    bucket = Mock()
    monkeypatch.setattr(transfer, "Bucket", bucket)
    assert transfer.main() == 1
    assert json.loads(capsys.readouterr().err)["error"] == "ValueError"
    bucket.assert_not_called()


def test_independent_job_settings(monkeypatch):
    for name in ("INPUT_LIMIT_MIB", "OUTPUT_LIMIT_MIB"):
        monkeypatch.delenv(name, raising=False)
        assert transfer.configured_limit(name) == 64 * 1024**2
    monkeypatch.setenv("INPUT_LIMIT_MIB", "128")
    assert transfer.configured_limit("INPUT_LIMIT_MIB") == 128 * 1024**2
    assert transfer.configured_limit("OUTPUT_LIMIT_MIB") == 64 * 1024**2
    monkeypatch.setenv("OUTPUT_LIMIT_MIB", "256")
    assert transfer.configured_limit("OUTPUT_LIMIT_MIB") == 256 * 1024**2


def test_v2_exact_totals_and_independent_enforcement(v2_job):
    store, manifest, context = v2_job
    result = run_v2_job(store, manifest, context)
    input_bytes, output_bytes = result["input_bytes"], result["output_bytes"]
    assert run_v2_job(*v2_job, input_limit=input_bytes, output_limit=output_bytes) == result
    with pytest.raises(transfer.TransferLimitExceeded):
        run_v2_job(*v2_job, input_limit=input_bytes - 1, output_limit=output_bytes * 2)
    with pytest.raises(ValueError, match="publication exceeds transfer budget"):
        run_v2_job(*v2_job, input_limit=input_bytes * 2, output_limit=output_bytes - 1)


def test_staged_limits_include_input_manifest_and_output_receipt(job, tmp_path):
    store, pin = job
    inputs = sum(len(data) for _, data in store.objects.values())
    with pytest.raises(transfer.TransferLimitExceeded):
        transfer.execute(store, INPUT, pin, OUT, "application", input_limit=inputs - 1)
    assert not any(key.startswith(OUT + "/") for key in store.objects)
    result = transfer.execute(store, INPUT, pin, OUT, "application", input_limit=inputs)
    outputs = sum(len(data) for key, (_, data) in store.objects.items() if key.startswith(OUT + "/"))
    assert transfer.execute(store, INPUT, pin, OUT, "application", input_limit=inputs, output_limit=outputs) == result
    with pytest.raises(ValueError, match="publication exceeds transfer budget"):
        transfer.execute(store, INPUT, pin, "versions/limited", "application", output_limit=outputs - 1)
    assert "versions/limited/manifest.json" not in store.objects
    with pytest.raises(transfer.TransferLimitExceeded):
        transfer.read_version(store, OUT, result["manifest"], tmp_path / "limited", "application", outputs - 1)


def test_stream_stops_at_remaining_allowance(monkeypatch):
    http = Mock()
    http.headers = {}
    http.get.return_value.json.return_value = {"access_token": "fixture"}
    monkeypatch.setattr(transfer.requests, "Session", lambda: http)
    bucket = transfer.Bucket("example")
    response = MagicMock()
    http.get.return_value = response
    response.iter_content.return_value = [b"abc", b"de"]
    assert bucket.read("file", "1", 5) == b"abcde"
    with pytest.raises(transfer.TransferLimitExceeded):
        bucket.read("file", "1", 4)
