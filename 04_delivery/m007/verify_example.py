"""Reopen the delivered synthetic products against independent caller pins."""

import argparse
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter
from decimal import Decimal
from io import BytesIO
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import xarray as xr


REPO = Path(__file__).resolve().parents[2]
CLIMATE = REPO / "07_app" / "climate"
CLI = CLIMATE / "scripts" / "10_prepare_ecofill_predictors.py"
CONTRACTS = (REPO / "00_brief" / "mia-climate-v6-integration-handoff-v2"
             / "04_delivery" / "m034" / "contracts")
PRODUCTS = ("application", "replay", "append")
UTC_NS = pa.timestamp("ns", tz="UTC")
TOLERANCE_C = 1e-10
DAY_NS = 86_400_000_000_000


def load_json(path):
    return json.loads(path.read_bytes())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def utc_keys(stamps):
    return pa.array(stamps, type=pa.string()).cast(UTC_NS).cast(pa.int64()).to_pylist()


def equal_number(actual, expected):
    if expected is None:
        return actual is None
    return actual is not None and math.isclose(actual, expected, abs_tol=TOLERANCE_C, rel_tol=0)


def read_table(data, manifest, expected, kind):
    target = kind == "target"
    filename = "predictors.parquet" if target else "reference_era.parquet"
    series = f"{kind}_series_id"
    fields = ("era_raw_c", "E_c") if target else ("era_raw_c",)
    table = pq.ParquetFile(pa.BufferReader(data)).read()
    require(table["timestamp_utc"].type == UTC_NS, f"{filename} did not retain UTC nanosecond keys")
    rows = table.set_column(table.schema.get_field_index("timestamp_utc"), "timestamp_utc",
                            table["timestamp_utc"].cast(pa.int64())).to_pylist()
    indexed = {(row[series], row["timestamp_utc"]): row for row in rows}
    profiles = {profile[series]: profile for profile in manifest[f"{kind}_profiles"]}
    require(profiles.keys() == expected.keys(), f"{filename} has different profiles than requested")
    expected_keys = set()
    for key, records in expected.items():
        profile = profiles[key]
        stamps = utc_keys([record[0] for record in records])
        require(profile["required_timestamp_count"] == len(stamps), f"different requested count for {key}")
        for ns, (_, *values, availability) in zip(stamps, records, strict=True):
            expected_keys.add((key, ns))
            row = indexed[key, ns]
            require(row["mapping_id"] == profile["mapping_id"], f"different mapping at {(key, ns)}")
            if target:
                require(row["calibration_id"] == profile["calibration_id"], f"different calibration at {(key, ns)}")
            require(row["availability"] == availability, f"different availability at {(key, ns)}")
            for field, value in zip(fields, values, strict=True):
                require(equal_number(row[field], value), f"different {field} at {(key, ns)}")
    require(indexed.keys() == expected_keys and len(rows) == len(expected_keys), f"wrong row keys in {filename}")
    return rows


def check_coverage(report, targets, references):
    holes = {}
    for section, rows, series, value in (
        ("raw_coverage", targets, "target_series_id", "era_raw_c"),
        ("query_coverage", targets, "target_series_id", "E_c"),
        ("reference_coverage", references, "reference_series_id", "era_raw_c"),
    ):
        coverage = {(item[series], item["mapping_id"]): item for item in report[section]}
        expected = {}
        for row in rows:
            key = row[series], row["mapping_id"]
            actual, missing = expected.setdefault(key, ([], []))
            (missing if row[value] is None else actual).append(row["timestamp_utc"])
        require(coverage.keys() == expected.keys(), f"wrong profile coverage in {section}")
        holes[section] = []
        for key, (actual, missing) in sorted(expected.items()):
            item = coverage[key]
            requested = sorted(actual + missing)
            require(item["requested_utc_ns"] == requested and item["requested_count"] == len(requested),
                    f"wrong requested coverage for {key} in {section}")
            require(item["actual_utc_ns"] == sorted(actual) and item["actual_count"] == len(actual),
                    f"wrong actual coverage for {key} in {section}")
            require(item["holes_utc_ns"] == sorted(missing), f"wrong holes for {key} in {section}")
            if missing:
                holes[section].append({series: key[0], "mapping_id": key[1], "holes_utc_ns": sorted(missing)})
    counts = {kind: dict(Counter(row["availability"] for row in rows if row["availability"] != "available"))
              for kind, rows in (("target", targets), ("reference", references))}
    require(report["unavailable_counts"] == counts, "reported unavailable counts differ from Parquet rows")
    return holes, counts


def check_vectors(vectors, rows, calibrations):
    epoch, = utc_keys(["2024-01-01T00:00:00Z"])
    observed = []
    for case in vectors:
        ns = epoch + int(Decimal(str(case["elapsed_days"])) * DAY_NS)
        candidate = None
        for row in rows:
            calibration = calibrations[row["target_series_id"]]
            if (row["timestamp_utc"] == ns and row["availability"] == "available"
                    and calibration["effective_kind"] == case["kind"]
                    and equal_coefficients(calibration["coef"], case["coef"])
                    and equal_number(row["era_raw_c"], case["aligned_raw_c"])
                    and equal_number(row["E_c"], case["expected_E_c"])):
                candidate = row
                break
        require(candidate is not None, f"missing shared correction vector {case['kind']} at {ns}")
        observed.append({key: candidate[key] for key in ("target_series_id", "timestamp_utc", "era_raw_c", "E_c")})
    return observed


def check_alignment_input(path, digest, raw_hourly):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, "alignment source bytes differ from caller pin")
    with xr.open_dataset(BytesIO(data), engine="scipy") as dataset:
        temperature = dataset["t2m"].transpose("time", "latitude", "longitude")
        require(temperature.attrs["units"] == "K" and temperature.shape == (len(raw_hourly), 2, 2),
                "alignment source must provide a 2-by-2 Kelvin grid at each shared hourly key")
        clock = dataset["time"].values
        stamps = [sample["timestamp_utc"] for sample in raw_hourly]
        require(clock.dtype.kind == "M" and clock.astype("datetime64[ns]").astype("int64").tolist() == utc_keys(stamps),
                "alignment source UTC keys differ from the shared hourly input")
        observed = []
        for sample, plane in zip(raw_hourly, temperature.values, strict=True):
            require((plane == sample["t2m_K"]).all(), f"different alignment source Kelvin at {sample['timestamp_utc']}")
            observed.append({"timestamp_utc": sample["timestamp_utc"], "t2m_K": float(plane[0, 0])})
    return observed


def check_alignment_vectors(cases, manifest, mappings, targets, references, source_sha256):
    observed = [{field: case[field] for field in ("timestamp_utc", "cadence_minutes", "convention")}
                for case in cases]
    for kind, prefix, rows in (("target", "alignment", targets), ("reference", "alignment-ref", references)):
        series = f"{kind}_series_id"
        profiles = {profile[series]: profile for profile in manifest[f"{kind}_profiles"]}
        indexed = {(row[series], row["timestamp_utc"]): row for row in rows}
        fields = (series, "era_raw_c", "availability")
        if kind == "target":
            fields += ("E_c",)
        for index, (case, item) in enumerate(zip(cases, observed, strict=True), 1):
            key = f"{prefix}-{index}"
            ns, = utc_keys([case["timestamp_utc"]])
            profile = profiles[key]
            require(profile["required_utc_ns"] == [ns] and profile["cadence_minutes"] == case["cadence_minutes"]
                    and profile["timestamp_convention"] == case["convention"], f"wrong requested grid for {key}")
            require(mappings[profile["mapping_id"]]["raw_source_ids"] == [source_sha256],
                    f"{key} does not use the pinned alignment source")
            row = indexed[key, ns]
            require(equal_number(row["era_raw_c"], case["expected_raw_c"]), f"wrong aligned raw value for {key}")
            require(row["availability"] == case.get("reason", "available"), f"wrong alignment availability for {key}")
            if kind == "target":
                require(row["E_c"] == row["era_raw_c"], f"raw target {key} has different E and aligned raw")
            item[kind] = {field: row[field] for field in fields}
    return observed


def equal_coefficients(actual, expected):
    return len(actual) == len(expected) and all(equal_number(a, e) for a, e in zip(actual, expected, strict=True))


def check_calibrations(records, expected):
    actual = {record["target_series_id"]: record for record in records}
    require(actual.keys() == expected.keys(), "wrong calibration targets")
    for key, fields in expected.items():
        for name, value in fields.items():
            got = actual[key][name]
            if name == "coef":
                matches = equal_coefficients(got, value)
            else:
                matches = got == value
            require(matches, f"different calibration {name} for {key}")
    return actual


def check_fit_members(calibrations, payloads):
    """Check this fixture's JSON support lists against their calibration records."""
    for key, record in calibrations.items():
        support = record["fit_support"]
        if support is None:
            continue
        data = payloads[support["member"]]
        stamps = json.loads(data)
        require(hashlib.sha256(data).hexdigest() == support["rows_sha256"], f"wrong fit row digest for {key}")
        require(stamps == support["utc_ns"] and len(stamps) == support["n"], f"wrong fit support keys for {key}")
        if stamps:
            require([stamps[0], stamps[-1]] == utc_keys([support["start_utc"], support["end_utc"]]),
                    f"wrong fit period for {key}")


def verify_product(example, name, pins, conformance):
    expected = pins["products"][name]
    folder = example / name
    context_path = example / f"{name}.context.json"
    require(load_json(context_path) == expected["context"], f"wrong caller context for {name}")
    require(sha256(example / f"{name}.request.json") == expected["request_sha256"], f"wrong request bytes for {name}")
    require(sha256(example / f"{name}.inputs.json") == expected["inputs_sha256"], f"wrong inputs config for {name}")
    checked = subprocess.run(
        [sys.executable, "-B", str(CLI), "validate-v2", "--exchange", str(folder),
         "--manifest-sha256", expected["manifest_sha256"], "--context", str(context_path),
         "--engine-sha256", pins["engine"]["source_sha256"]],
        check=True, stdout=subprocess.PIPE, encoding="utf-8", timeout=60,
    )
    manifest_data = (folder / "manifest.json").read_bytes()
    require(hashlib.sha256(manifest_data).hexdigest() == expected["manifest_sha256"],
            f"manifest contents differ from caller pin for {name}")
    manifest = json.loads(manifest_data)
    require(json.loads(checked.stdout) == {"product_id": manifest["product_id"],
                                           "manifest_sha256": expected["manifest_sha256"]},
            f"unexpected validation response for {name}")
    require(manifest["producer"] == pins["producer"], f"wrong producer identity for {name}")
    require(manifest["correction_engine"] == pins["engine"], f"wrong engine identity for {name}")
    require(manifest["contract_sha256"] == pins["contract_sha256"], f"wrong contract identity for {name}")
    require(manifest["request_sha256"] == expected["request_sha256"], f"wrong product request identity for {name}")
    if name != "application":
        previous = pins["products"]["application"]["manifest_sha256"]
        require(manifest["previous_manifest_sha256"] == previous, f"wrong predecessor manifest for {name}")
    paths = {"manifest.json", *(entry["path"] for entry in manifest["files"])}
    require(paths == expected["members"].keys(), f"different output members for {name}")
    payloads = {path: (folder / path).read_bytes() for path in sorted(paths - {"manifest.json"})}
    payloads["manifest.json"] = manifest_data
    members = {path: hashlib.sha256(data).hexdigest() for path, data in payloads.items()}
    require(members == expected["members"], f"member contents differ from caller pins for {name}")
    source_ids = sorted(source["sha256"] for source in manifest["source_identities"] if source["role"] == "hourly_era")
    require(source_ids == sorted(expected["source_sha256"]), f"wrong ERA source identity for {name}")

    targets = read_table(payloads["predictors.parquet"], manifest, expected["targets"], "target")
    references = read_table(payloads["reference_era.parquet"], manifest, expected["references"], "reference")
    mappings = {record["mapping_id"]: record for record in json.loads(payloads["station_mapping.json"])["records"]}
    calibrations = check_calibrations(json.loads(payloads["calibration.json"])["records"], expected["calibrations"])
    check_fit_members(calibrations, payloads)
    observations = check_vectors(conformance["correction_cases"], targets, calibrations)
    alignment = check_alignment_vectors(conformance["alignment_cases"], manifest, mappings, targets, references,
                                        pins["inputs"]["alignment.nc"])
    require(any(row["availability"] == "correction_unavailable" and row["E_c"] is None
                and row["era_raw_c"] is not None and math.isfinite(row["era_raw_c"]) for row in targets),
            f"{name} does not show E-only unavailability with finite raw")
    report = json.loads(payloads["validation.json"])
    holes, unavailable = check_coverage(report, targets, references)
    source_coverage = sorted(report["source_coverage"], key=lambda item: (item["region_id"], item["source_id"]))
    expected_coverage = sorted(expected["source_coverage"], key=lambda item: (item["region_id"], item["source_id"]))
    require(source_coverage == expected_coverage, f"wrong source coverage for {name}")
    require({item["source_id"] for item in source_coverage} == set(source_ids), f"missing source coverage for {name}")
    require(report["limitations"], f"missing limitations for {name}")
    receipt = {"product_id": manifest["product_id"], "manifest_sha256": members["manifest.json"],
               "members": members, "context": manifest["context"], "target_rows": len(targets),
               "reference_rows": len(references), "holes": holes, "unavailable_counts": unavailable,
               "source_coverage": source_coverage, "limitations": report["limitations"],
               "shared_correction_vectors": observations, "shared_alignment_vectors": alignment}
    return receipt, calibrations


def check_saved_support(products, calibrations):
    application = calibrations["application"]
    prior_members = products["application"]["members"]
    fields = ("selected_kind", "effective_kind", "coef", "epoch_utc", "period_days", "reference_snapshot_sha256",
              "fit_support", "exclusions_sha256", "fallback_reason", "selection_evidence")
    for name in ("replay", "append"):
        preserved = {}
        for key, record in calibrations[name].items():
            if record["mode"] != "saved_application":
                continue
            prior = application[key]
            for field in fields:
                require(record[field] == prior[field], f"{name} changes saved {field} for {key}")
            support = record["fit_support"]
            if support is not None and support["member"] is not None:
                path = support["member"]
                digest = products[name]["members"][path]
                require(digest == prior_members[path], f"{name} changes saved support bytes for {key}")
                preserved[path] = digest
        require(preserved, f"{name} has no retained fitted support")
        products[name]["retained_fit_support"] = preserved


def verify_example(example):
    pins = load_json(example / "caller_pins.json")
    require(pins["products"].keys() == set(PRODUCTS), "caller pins must describe application, replay and append")
    require(pa.__version__ == "26.0.1", "the qualification receipt requires PyArrow 26.0.1")
    inputs = {path: sha256(example / "inputs" / path) for path in pins["inputs"]}
    require(inputs == pins["inputs"], "fixture input bytes differ from caller pins")
    contract_files = ("climate_predictors_v2.md", "contract_v2.json", "conformance_v2.json", "era5_math_api_v1.md")
    contract_hashes = {name: sha256(CONTRACTS / name) for name in contract_files}
    require(contract_hashes == pins["contract_sha256"], "checked-in contract bytes differ from caller pins")
    require(sha256(CLIMATE / "lib" / "ecofill_era5_math.py") == pins["engine"]["source_sha256"],
            "vendored helper bytes differ from caller pin")
    source_files = {path: sha256(CLIMATE / path) for path in pins["producer"]["source_files"]}
    require(source_files == pins["producer"]["source_files"], "producer source bytes differ from the qualified release")
    source_identity = json.dumps(source_files, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    require(hashlib.sha256(source_identity).hexdigest() == pins["producer"]["source_sha256"],
            "producer source digest differs from its file inventory")
    cases = load_json(CONTRACTS / "conformance_v2.json")
    require(cases["numeric_absolute_tolerance_c"] == TOLERANCE_C, "unexpected correction vector tolerance")
    alignment_source = check_alignment_input(example / "inputs" / "alignment.nc", inputs["alignment.nc"],
                                             cases["raw_hourly"])
    products, calibrations = {}, {}
    for name in PRODUCTS:
        products[name], calibrations[name] = verify_product(example, name, pins, cases)
    check_saved_support(products, calibrations)
    require(len({record["product_id"] for record in products.values()}) == len(PRODUCTS), "product identity was reused")
    prior = set(pins["products"]["application"]["source_sha256"])
    require(prior < set(pins["products"]["append"]["source_sha256"]), "append did not add a new raw source")
    return {"schema": "mia-climate.m007_example_validation/1", "pyarrow_version": pa.__version__,
            "engine": pins["engine"], "producer": pins["producer"], "contract_sha256": contract_hashes,
            "inputs": inputs, "alignment_source_hourly": alignment_source, "products": products,
            "prior_products_rechecked_after_append": ["application", "replay"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", required=True, type=Path)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    report = json.dumps(verify_example(args.example), indent=2, sort_keys=True) + "\n"
    if args.receipt is None:
        sys.stdout.write(report)
    else:
        receipt = args.receipt.resolve()
        require(all(not receipt.is_relative_to((args.example / name).resolve()) for name in PRODUCTS),
                "the validation receipt must be outside the closed product directories")
        receipt.write_bytes(report.encode("utf-8"))


if __name__ == "__main__":
    main()
