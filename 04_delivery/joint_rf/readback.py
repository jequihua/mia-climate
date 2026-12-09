"""Independently reopen an ecofill result and check the joint RF example."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def relative_path(root, name):
    parts = PurePosixPath(name).parts
    require(parts and not PurePosixPath(name).is_absolute() and ".." not in parts
            and "\\" not in name and ":" not in name, "unsafe artifact path")
    path = root.joinpath(*parts).resolve()
    require(path.is_relative_to(root.resolve()) and path != root.resolve(), "artifact outside root")
    return path


def input_path(inputs, binding):
    return relative_path(inputs, binding["path"].removeprefix("/inputs/"))


def verify_files(inputs, output, run_id):
    """Verify all config bindings and product/result members without loading ecofill."""
    config_path = inputs / "config.json"
    config = load(config_path)
    run = relative_path(output, run_id)
    result = load(run / "manifest.json")
    require(result["schema"] == "ecofill.v6_application_result/1", "unknown result schema")
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    config_id = hashlib.sha256(canonical).hexdigest()
    require(result["config_identity"] == config_id, "result config identity differs")
    require(config["context"]["kind"] == "application", "expected an application result")
    roles = ["observations", "climate", "recipes"]
    if "references" in config:
        roles.append("references")
    input_hashes = {}
    for role in roles:
        actual = sha(input_path(inputs, config[role]))
        require(actual == config[role]["sha256"] == result[role + "_sha256"], f"{role} hash differs")
        input_hashes[role] = actual
    climate_path = input_path(inputs, config["climate"])
    climate = load(climate_path)
    require(climate["schema"] == "ecofill.climate_predictors/2", "unknown climate schema")
    require(result["context"] == config["context"] == climate["context"], "run context differs")
    require(climate["context"]["recipe_sha256"] == input_hashes["recipes"]
            and climate["context"]["reference_snapshot_sha256"] == input_hashes.get("references", input_hashes["observations"]),
            "climate context does not bind supplied files")
    for returned, produced in (("product_id", "product_id"), ("engine", "correction_engine"),
                               ("contract_sha256", "contract_sha256"), ("source_identities", "source_identities")):
        require(result[returned] == climate[produced], f"result differs from climate {produced}")
    climate_hashes = {}
    roles = {}
    for member in climate["files"]:
        name = member["path"]
        path = relative_path(climate_path.parent, name)
        role = member["role"]
        require(role not in roles and name not in climate_hashes and path.stat().st_size == member["bytes"],
                "duplicate or wrong-sized climate member")
        digest = sha(path)
        require(digest == member["sha256"], f"climate member differs: {name}")
        climate_hashes[name] = digest
        roles[role] = name
    expected_roles = dict(predictors="predictors.parquet", reference_era="reference_era.parquet",
                          mappings="station_mapping.json", calibrations="calibration.json", validation="validation.json")
    require(all(roles.get(role) == name for role, name in expected_roles.items()), "incomplete climate inventory")
    required = {"filled.parquet", "ledger.parquet", "features.parquet", "query_predictions.parquet"}
    require(result["files"].keys() == required, "incomplete result inventory")
    for name in sorted(required):
        require(sha(run / name) == result["files"][name], f"result member differs: {name}")
    observations = pq.ParquetFile(input_path(inputs, config["observations"])).read()
    filled = pq.ParquetFile(run / "filled.parquet").read()
    require(filled.column_names == [*observations.column_names, "filled_value"]
            and filled.select(observations.column_names).equals(observations),
            "readback lost or changed original rows, timestamps, values or masks")
    original = observations["value"]
    predictions = filled["filled_value"]
    present = pc.is_valid(original)
    equal = pc.fill_null(pc.equal(original, predictions), False)
    require(not pc.any(pc.and_(present, pc.invert(equal))).as_py(), "reader overwrote supplied target value")
    new_fills = pc.sum(pc.and_(pc.invert(present), pc.is_valid(predictions))).as_py() or 0
    receipt = dict(config_sha256=sha(config_path), config_identity=config_id, input_sha256=input_hashes,
                   climate_files_sha256=climate_hashes, output_manifest_sha256=sha(run / "manifest.json"),
                   output_files_sha256=result["files"], observation_rows=len(observations),
                   reopened_fill_count=new_fills, remaining_null_values=predictions.null_count)
    return config, climate, result, receipt


def table_rows(path):
    table = pq.ParquetFile(path).read()
    for i, field in enumerate(table.schema):
        if field.name.endswith("_utc"):
            require(pa.types.is_timestamp(field.type) and field.type.tz == "UTC", f"non-UTC field {field.name}")
            table = table.set_column(i, field.name, table[field.name].cast(pa.timestamp("ns", tz="UTC")).cast(pa.int64()))
    return table.to_pylist()


def offset_digest(offsets):
    indices = np.array(offsets, dtype="<i8")
    return hashlib.sha256(b"int64" + str(indices.shape).encode() + indices.tobytes()).hexdigest()


def check_example(inputs, output, run_id):
    cfg, climate, result, receipt = verify_files(inputs, output, run_id)
    sid, = cfg["targets"]
    require(sid in result["targets"], "missing target evidence")
    root = input_path(inputs, cfg["climate"]).parent
    run = relative_path(output, run_id)
    rows = table_rows(run / "filled.parquet")
    indexed = {r["timestamp_utc"]: r for r in rows}
    require(len(indexed) == len(rows) and all(r["target_series_id"] == sid for r in rows),
            "unexpected or duplicate observation key")
    filled_times = {t for t, r in indexed.items() if r["value"] is None and r["filled_value"] is not None}
    ledger = table_rows(run / "ledger.parquet")
    require(len(ledger) == len(filled_times) and {r["timestamp_utc"] for r in ledger} == filled_times
            and all(r["target_series_id"] == sid for r in ledger), "fill ledger differs from reopened fills")
    require(all(r["filled_value"] is not None and np.isfinite(r["filled_value"]) for r in rows),
            "joint RF example left a gap")

    profile, = climate["target_profiles"]
    ref, = climate["reference_profiles"]
    cal, = load(root / "calibration.json")["records"]
    require(profile["target_series_id"] == ref["reference_series_id"] == cal["reference_series_id"] == sid,
            "example must fit E against its own reference")
    refs = table_rows(input_path(inputs, cfg["references"]))
    climate_refs = table_rows(root / "reference_era.parquet")
    raw = {r["timestamp_utc"]: r["era_raw_c"] for r in climate_refs}
    refs = sorted(refs, key=lambda x: x["timestamp_utc"])
    stamps = [r["timestamp_utc"] for r in refs]
    require(len(set(stamps)) == len(stamps) and len(raw) == len(climate_refs)
            and set(raw) == set(stamps), "reference and climate UTC keys differ")
    require(all(r["reference_series_id"] == sid for r in refs + climate_refs)
            and all(r["mapping_id"] == ref["mapping_id"] for r in climate_refs), "reference identity differs")
    # This fixture has a single cell, so no interpolation or point selection
    # is needed to reconstruct the producer's hourly Celsius input.
    import xarray as xr

    weather_path = inputs / "hourly.nc"
    require(any(s["role"] == "hourly_era" and s["sha256"] == sha(weather_path) for s in climate["source_identities"]),
            "climate product did not bind the synthetic weather file")
    with xr.open_dataset(weather_path) as weather:
        hourly = weather["t2m"]
        require(hourly.attrs.get("units") == "K" and hourly.shape == (len(stamps) + 1, 1, 1),
                "example does not have a single hourly Kelvin source")
        require(hourly.time.values.astype("datetime64[ns]").astype("int64").tolist() == [*stamps, stamps[-1] + 3_600_000_000_000]
                and all(raw[t] is not None for t in stamps)
                and np.allclose(hourly.values[:-1, 0, 0] - 273.15, [raw[t] for t in stamps], rtol=0, atol=1e-10),
                "reference ERA differs in time or Celsius conversion from the hourly source")
    exclusion_path = inputs / "exclusions.json"
    require(sha(exclusion_path) == climate["context"]["exclusions_sha256"], "exclusion bytes differ")

    excluded = {pd.Timestamp(e["timestamp_utc"]).value for e in load(exclusion_path)
                if e["reference_series_id"] == sid}
    permitted = [i for i, r in enumerate(refs) if r["truth_mask"] and r["source_present"] and r["fit_support"]
                 and r["timestamp_utc"] not in excluded and r["value"] is not None and raw[r["timestamp_utc"]] is not None]
    times = [stamps[i] for i in permitted]
    support = cal["fit_support"]
    require(support["n"] == len(times) and load(relative_path(root, support["member"])) == times
            and support["rows_sha256"] == offset_digest(permitted), "fitted support differs from permitted native observations")
    differences = np.array([refs[i]["value"] - raw[stamps[i]] for i in permitted])
    coef = float(differences.mean())
    require(cal["effective_kind"] == "constant" and len(cal["coef"]) == 1
            and np.isclose(cal["coef"][0], coef, rtol=0, atol=1e-10) and abs(coef) > 0.1,
            "constant correction differs from independent reference fit")
    predictors = table_rows(root / "predictors.parquet")
    climate_e = {r["timestamp_utc"]: r for r in predictors}
    require(len(climate_e) == len(predictors) and set(climate_e) == set(stamps), "target climate UTC keys differ")
    features = table_rows(run / "features.parquet")
    require(len(features) == len(stamps) and {f["timestamp_utc"] for f in features} == set(stamps),
            "feature UTC keys differ")
    for feature in features:
        t = feature["timestamp_utc"]
        climate_row = climate_e[t]
        require(feature["feature"] == "E" and feature["origin"] == "ERA"
                and feature["training_reference_id"] == sid == feature["target_series_id"] == climate_row["target_series_id"]
                and feature["source_timestamp_utc"] == t
                and feature["calibration_id"] == climate_row["calibration_id"] == cal["calibration_id"],
                "climate feature provenance differs")
        require(feature["value"] == climate_row["E_c"] and np.isclose(feature["value"], raw[t] + coef, rtol=0, atol=1e-10),
                "reader E differs from once-corrected Celsius")

    evidence = result["targets"][sid]
    plan = load(output / "plan" / "plan.json")
    labels = [i for i, t in enumerate(stamps) if indexed[t]["truth_mask"]]
    ordinary = [r for r in ledger if r["recipe"].startswith("RF|")]
    boundary = [r for r in ledger if r["recipe"].startswith("RF-B|")]
    require(ordinary and boundary and excluded and any(indexed[t]["truth_mask"] for t in excluded)
            and any(r["value"] is not None and not r["truth_mask"] for r in rows),
            "fixture lacks one RF route, exclusion or finite nonoriginal label control")
    require(plan["config_identity"] == result["config_identity"] and plan["context"] == cfg["context"]
            and plan["targets"][sid]["eligible_labels"] == evidence["eligible_labels"] == len(labels),
            "plan or result label count differs")
    queries = table_rows(run / "query_predictions.parquet")
    predictions = {(q["recipe"], q["timestamp_utc"]): q["value"] for q in queries}
    require(len(predictions) == len(queries) and all(q["target_series_id"] == sid for q in queries), "duplicate prediction or wrong target")
    abs_errors = []
    for fill in ordinary + boundary:
        rid, t = fill["recipe"], fill["timestamp_utc"]
        attempt = evidence["attempts"][rid]
        require(attempt["panel_features"] == ["E"] and attempt["finite_cells"] > 0 and "backend_error" not in attempt
                and predictions[rid, t] == indexed[t]["filled_value"], "RF prediction does not explain fill")
        if rid.startswith("RF|"):
            require(attempt["training_rows_sha256"] == offset_digest(labels), "RF trained on an ineligible label")
        hour = (t - stamps[0]) / 3_600_000_000_000
        withheld_truth_c = 17 + 3 * np.sin(2 * np.pi * hour / 24) + 0.02 * hour + 2
        abs_errors.append(abs(indexed[t]["filled_value"] - withheld_truth_c))
    replays = evidence["boundary_replays"]
    require(bool(replays), "missing boundary replay evidence")
    for replay in replays:
        remaining = (np.array(times) < replay["start_ns"]) | (np.array(times) > replay["end_ns"])
        expected = float(differences[remaining].mean())
        require(replay["outcome"] in ("saved", "downdated") and replay["correction"]["kind"] == "constant"
                and np.isclose(replay["correction"]["coef"][0], expected, rtol=0, atol=1e-10),
                "boundary replay differs from independently excluding the held-out interval")
    changed = sum(r["outcome"] == "downdated" and abs(r["correction"]["coef"][0] - coef) > 1e-8 for r in replays)
    require(changed > 0, "no boundary fit changed when held-out training rows were excluded")
    receipt.update(target=sid, original_rows=len(rows), eligible_labels=len(labels), fit_rows=len(times),
                   excluded_reference_rows=len(excluded), climate_E_rows=len(features), fitted_offset_c=coef,
                   rf_native_fills=len(ordinary), rf_boundary_native_fills=len(boundary),
                   synthetic_withheld_native_mae_c=float(np.mean(abs_errors)),
                   half_hour_fills=sum(r["stage"] == "delivery_half_hour" for r in ledger),
                   boundary_replays_checked=len(replays), boundary_fits_with_changed_coefficients=int(changed),
                   plan_sha256=sha(output / "plan" / "plan.json"))
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", default="joint-smoke")
    args = parser.parse_args()
    print(json.dumps(check_example(args.inputs.resolve(), args.output.resolve(), args.run_id), indent=2))
