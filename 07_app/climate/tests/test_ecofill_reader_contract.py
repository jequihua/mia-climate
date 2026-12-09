"""Regression checks for the independent, hash-bound RF result readback."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest


MODULE = Path(__file__).resolve().parents[3] / "04_delivery/joint_rf/readback.py"
spec = importlib.util.spec_from_file_location("joint_readback", MODULE)
readback = importlib.util.module_from_spec(spec)
spec.loader.exec_module(readback)


def write(path, doc):
    path.write_text(json.dumps(doc), encoding="utf-8")
    return readback.sha(path)


@pytest.fixture
def inventory(tmp_path):
    inputs = tmp_path / "inputs"
    output = tmp_path / "output"
    product = inputs / "climate"
    run = output / "sample"
    product.mkdir(parents=True)
    run.mkdir(parents=True)
    bindings = {}
    observations = pa.table(dict(value=[10.0, None], truth_mask=[True, False]))
    for key in ("observations", "references", "recipes"):
        path = inputs / key
        if key == "observations":
            pq.write_table(observations, path)
        else:
            path.write_bytes(key.encode())
        bindings[key] = dict(path=f"/inputs/{key}", sha256=readback.sha(path))
    ctx = dict(kind="application", id="sample", recipe_sha256=bindings["recipes"]["sha256"],
               reference_snapshot_sha256=bindings["references"]["sha256"], exclusions_sha256="b" * 64)
    climate_files = []
    for role, name in (("predictors", "predictors.parquet"), ("reference_era", "reference_era.parquet"),
                       ("mappings", "station_mapping.json"), ("calibrations", "calibration.json"),
                       ("validation", "validation.json")):
        path = product / name
        path.write_bytes(role.encode())
        climate_files.append(dict(role=role, path=name, bytes=path.stat().st_size, sha256=readback.sha(path)))
    climate = dict(schema="ecofill.climate_predictors/2", product_id="fixture", context=ctx,
                   correction_engine={}, contract_sha256={}, source_identities=[], files=climate_files)
    bindings["climate"] = dict(path="climate/manifest.json", sha256=write(product / "manifest.json", climate))
    cfg = dict(context=ctx, targets=["temperature"], **bindings)
    write(inputs / "config.json", cfg)
    config_id = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    files = {}
    for name in ("filled.parquet", "ledger.parquet", "features.parquet", "query_predictions.parquet"):
        path = run / name
        if name == "filled.parquet":
            pq.write_table(observations.append_column("filled_value", pa.array([10.0, 7.0])), path)
        else:
            path.write_bytes(name.encode())
        files[name] = readback.sha(path)
    result = dict(schema="ecofill.v6_application_result/1", config_identity=config_id, context=ctx, engine={},
                  product_id="fixture", contract_sha256={}, source_identities=[], files=files,
                  **{role + "_sha256": binding["sha256"] for role, binding in bindings.items()})
    write(run / "manifest.json", result)
    return inputs, output


def test_reopens_and_hashes_both_sides(inventory):
    inputs, output = inventory
    config, _, result, receipt = readback.verify_files(inputs, output, "sample")
    assert receipt["input_sha256"]["recipes"] == config["recipes"]["sha256"]
    assert receipt["output_files_sha256"] == result["files"]
    assert receipt["output_manifest_sha256"] == readback.sha(output / "sample/manifest.json")
    assert receipt["reopened_fill_count"] == 1


@pytest.mark.parametrize(("column", "values", "diagnostic"), [
    ("truth_mask", [False, False], "changed original rows"),
    ("filled_value", [9.5, 7.0], "overwrote supplied target value"),
])
def test_fresh_output_hash_cannot_hide_observation_changes(inventory, column, values, diagnostic):
    inputs, output = inventory
    run = output / "sample"
    filled = pq.read_table(run / "filled.parquet")
    changed = filled.set_column(filled.schema.get_field_index(column), column, pa.array(values))
    pq.write_table(changed, run / "filled.parquet")
    result = readback.load(run / "manifest.json")
    result["files"]["filled.parquet"] = readback.sha(run / "filled.parquet")
    write(run / "manifest.json", result)
    with pytest.raises(ValueError, match=diagnostic):
        readback.verify_files(inputs, output, "sample")


@pytest.mark.parametrize(("path", "error"), [
    ("inputs/recipes", "recipes hash differs"),
    ("inputs/climate/manifest.json", "climate hash differs"),
    ("inputs/climate/predictors.parquet", "climate member differs"),
    ("output/sample/filled.parquet", "result member differs"),
])
def test_rejects_replaced_bytes(inventory, path, error):
    inputs, output = inventory
    file = inputs.parent / path
    data = file.read_bytes()
    file.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    with pytest.raises(ValueError, match=error):
        readback.verify_files(inputs, output, "sample")


def test_rejects_result_relabelled_as_another_scope(inventory):
    inputs, output = inventory
    path = output / "sample/manifest.json"
    result = readback.load(path)
    result["context"]["kind"] = "replay"
    write(path, result)
    with pytest.raises(ValueError, match="run context differs"):
        readback.verify_files(inputs, output, "sample")


@pytest.mark.parametrize("role", ["filled.parquet", "features.parquet", "ledger.parquet", "query_predictions.parquet"])
def test_rejects_partial_result_inventory(inventory, role):
    inputs, output = inventory
    path = output / "sample/manifest.json"
    result = readback.load(path)
    del result["files"][role]
    write(path, result)
    with pytest.raises(ValueError, match="incomplete result inventory"):
        readback.verify_files(inputs, output, "sample")


@pytest.mark.parametrize("name", ["../outside", "/absolute/name", "foreign\\file", "C:/outside"])
def test_rejects_members_outside_the_mounted_directory(tmp_path, name):
    with pytest.raises(ValueError, match="unsafe artifact path"):
        readback.relative_path(tmp_path, name)


def test_changed_target_bytes_are_rejected_before_climate_preparation(tmp_path, monkeypatch):
    prepare_spec = importlib.util.spec_from_file_location("joint_prepare", MODULE.with_name("prepare_application.py"))
    prepare = importlib.util.module_from_spec(prepare_spec)
    prepare_spec.loader.exec_module(prepare)
    recipes = tmp_path / "recipes.json"
    references = tmp_path / "references.parquet"
    observations = tmp_path / "observations.parquet"
    recipes.write_bytes(b"{}")
    references.write_bytes(b"original reference")
    observations.write_bytes(b"original target")
    request = {
        "context": {"kind": "application", "recipe_sha256": readback.sha(recipes),
                    "reference_snapshot_sha256": readback.sha(references)},
        "source_identities": [{"role": "target_observations", "sha256": readback.sha(observations)}],
    }
    request_sha = write(tmp_path / "request.json", request)
    write(tmp_path / "inputs.json", {"observations": references.name})
    observations.write_bytes(b"replaced target")
    monkeypatch.setattr(prepare.subprocess, "run", lambda *a, **k: pytest.fail("launched climate with changed observations"))
    with pytest.raises(ValueError, match="Target observation bytes differ"):
        prepare.prepare_application(tmp_path, request_sha256=request_sha)
    assert not (tmp_path / "config.json").exists()
    assert not (tmp_path / "climate").exists()


def test_rehashed_reference_cannot_expose_a_hidden_target_to_its_own_fit(tmp_path, monkeypatch):
    from datetime import date

    monkeypatch.syspath_prepend(str(MODULE.parent))
    import prepare_application
    import prepare_example
    import prepare_station

    root = tmp_path / "inputs"
    monkeypatch.setattr(prepare_station, "prepare_application", lambda *args, **kwargs: {})
    prepare_example.prepare_fixture(root, date(2025, 1, 1), 192)
    refs = root / "references.parquet"
    table = pq.ParquetFile(refs).read()
    rows = table.to_pylist()
    hidden = next(row for row in rows if row["value"] is None)
    hidden.update(value=23.0, truth_mask=True, source_present=True, fit_support=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), refs)
    request_path = root / "request.json"
    request = readback.load(request_path)
    digest = readback.sha(refs)
    request["context"]["reference_snapshot_sha256"] = digest
    for source in request["source_identities"]:
        if source["role"] == "reference_snapshot":
            source["sha256"] = digest
    write(request_path, request)
    with pytest.raises(ValueError, match="(?i)self.reference|hidden target"):
        prepare_application.prepare_application(root)
    assert not (root / "climate").exists()


@pytest.mark.parametrize(("descriptor", "architecture", "valid"), [
    ("index", "amd64", True), ("manifest", "amd64", True),
    ("other", "amd64", False), ("index", "arm64", False),
])
def test_local_docker_platform_identity(monkeypatch, descriptor, architecture, valid):
    spec = importlib.util.spec_from_file_location("joint_run", MODULE.with_name("run.py"))
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    digest = {"index": runner.IMAGE.split("@")[1], "manifest": runner.PLATFORM_MANIFEST,
              "other": "sha256:" + "0" * 64}[descriptor]
    fixture = {"Descriptor": {"digest": digest}, "Os": "linux", "Architecture": architecture,
               "Config": {"Labels": {"org.opencontainers.image.revision": runner.BUILD_COMMIT}}}
    def inspect(command, **kwargs):
        assert command == ["docker", "image", "inspect", "--platform", "linux/amd64", runner.IMAGE]
        return runner.subprocess.CompletedProcess(command, 0, stdout=json.dumps([fixture]))
    monkeypatch.setattr(runner.subprocess, "run", inspect)
    if valid:
        runner.checked_image()
    else:
        with pytest.raises(ValueError, match="qualified Linux/amd64"):
            runner.checked_image()
