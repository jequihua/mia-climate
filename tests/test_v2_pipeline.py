"""Qualify the script 10 v2 producer through separate writer and reader processes."""

import hashlib
import json
import shutil
import subprocess
import sys

import pyarrow.parquet as pq
import pytest

from lib.ecofill_v2.profiles import CONTRACT_SHA256, utc_ns
from .layout import CONTRACTS, EXAMPLE, PRODUCT, REPLAY_FIXTURES

CLI = PRODUCT / "scripts/10_prepare_ecofill_predictors.py"
CONFORMANCE = CONTRACTS / "conformance_v2.json"
ENGINE = "651699a75f63aafe4a5781cb076fe5c1398c27569191da08d296c6639ac84059"
ORIGIN = "2024-01-01T00:00:00Z"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, doc):
    path.write_bytes(json.dumps(doc, sort_keys=True).encode())


def cli(root, *args, error=None):
    result = subprocess.run([sys.executable, "-B", CLI, *args], cwd=root, capture_output=True, text=True, timeout=60)
    if error is not None:
        assert result.returncode == 2, (result.stderr, result.stdout)
        assert error in result.stderr
        return None
    assert result.returncode == 0, (result.stderr, result.stdout)
    return json.loads(result.stdout)


@pytest.fixture
def example(tmp_path):
    shutil.copytree(EXAMPLE / "inputs", tmp_path / "inputs")
    for name in ("application", "replay", "append"):
        source = EXAMPLE if name == "application" else REPLAY_FIXTURES
        for kind in ("context", "request", "inputs"):
            path = source / f"{name}.{kind}.json"
            shutil.copyfile(path, tmp_path / path.name)
    return tmp_path


def run_version(root, name, *, request_pin=None, error=None):
    config = root / f"{name}.request.json"
    context = read(root / f"{name}.context.json")
    return cli(root, "run-v2", "--config", config, "--inputs", root / f"{name}.inputs.json", "--output", root / name,
               "--request-sha256", request_pin or sha(config), "--context-id", context["id"],
               "--kind", context["kind"], "--recipe-sha256", context["recipe_sha256"], error=error)


def pin_previous(root, name, prior):
    """Use the bytes from this test's earlier producer invocation as replay inputs."""
    inputs = root / f"{name}.inputs.json"
    sources = read(inputs)
    sources["previous"]["manifest_sha256"] = prior["manifest.json"]
    save(inputs, sources)
    request_path = root / f"{name}.request.json"
    request = read(request_path)
    for pin in request["source_identities"]:
        if pin["role"] == "saved_application":
            pin["sha256"] = prior["calibration.json"]
        elif pin["role"] == "saved_support":
            pin["sha256"] = prior[pin["path"]]
    save(request_path, request)


def file_hashes(folder):
    return {path.relative_to(folder).as_posix(): sha(path) for path in folder.rglob("*") if path.is_file()}


def at_time(path, id_field, series, key):
    table = pq.read_table(path)
    keys = table["timestamp_utc"].cast("int64").to_pylist()
    row, = (r for t, r in zip(keys, table.to_pylist(), strict=True) if t == utc_ns(key) and r[id_field] == series)
    return row


@pytest.mark.parametrize("name, expected", CONTRACT_SHA256.items())
def test_public_contract_pins(name, expected):
    assert sha(CONTRACTS / name) == expected


def test_offline_application_replay_and_append(example):
    ids, hashes = {}, {}
    alignment_cases = read(CONFORMANCE)["alignment_cases"]
    base = example / "inputs/base.nc"
    original_raw = sha(base)
    for name in ("application", "replay", "append"):
        if name != "application":
            pin_previous(example, name, hashes["application"])
        emitted = run_version(example, name)
        folder = example / name
        hashes[name] = file_hashes(folder)
        assert emitted["manifest_sha256"] == hashes[name]["manifest.json"]
        assert cli(example, "validate-v2", "--exchange", folder, "--manifest-sha256", hashes[name]["manifest.json"],
                   "--context", example / f"{name}.context.json", "--engine-sha256", ENGINE) == emitted
        ids[name] = emitted["product_id"]
        fitted = at_time(folder / "predictors.parquet", "target_series_id", "constant", ORIGIN)
        missing = at_time(folder / "predictors.parquet", "target_series_id", "missing-fit", ORIGIN)
        assert (fitted["era_raw_c"], fitted["E_c"], fitted["availability"]) == (20.0, 22.0, "available")
        assert (missing["era_raw_c"], missing["E_c"], missing["availability"]) == (20.0, None, "correction_unavailable")
        hole = at_time(folder / "reference_era.parquet", "reference_series_id", "reference-main", "2024-01-01T03:00:00Z")
        assert (hole["era_raw_c"], hole["availability"]) == (None, "raw_missing")
        for index, case in enumerate(alignment_cases, start=1):
            key = case["timestamp_utc"]
            raw = case["expected_raw_c"]
            status = case.get("reason", "available")
            target = at_time(folder / "predictors.parquet", "target_series_id", f"alignment-{index}", key)
            reference = at_time(folder / "reference_era.parquet", "reference_series_id", f"alignment-ref-{index}", key)
            assert (target["era_raw_c"], target["E_c"], target["availability"]) == (raw, raw, status)
            assert (reference["era_raw_c"], reference["availability"]) == (raw, status)
        cal = {r["target_series_id"]: r for r in read(folder / "calibration.json")["records"]}["constant"]
        support = cal["fit_support"]
        assert support["n"] == 2
        assert cal["coef"] == [2.0]
        assert cal["mode"] == ("refit" if name == "application" else "saved_application")
        assert hashes[name][support["member"]] == hashes["application"][support["member"]]

    assert len(set(ids.values())) == 3
    row = at_time(example / "append/predictors.parquet", "target_series_id", "constant", "2024-07-01T17:00:00Z")
    assert (row["era_raw_c"], row["E_c"]) == (25.0, 27.0)
    assert file_hashes(example / "application") == hashes["application"]
    assert file_hashes(example / "replay") == hashes["replay"]
    assert sha(base) == original_raw


@pytest.mark.parametrize("drift", ["request", "asset"])
def test_producer_rejects_drift_before_publication(example, drift):
    if drift == "request":
        run_version(example, "application", request_pin="0" * 64, error="request bytes differ from caller pin")
    else:
        raw = example / "inputs/base.nc"
        raw.write_bytes(raw.read_bytes() + b"changed")
        run_version(example, "application", error="raw asset bytes differ from caller pin")
    assert not (example / "application").exists()
