"""Reopen synthetic M034 exchange files with caller-owned pins."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lib.ecofill_v2.exchange import validate_product, write_product
from lib.ecofill_v2.profiles import CONTRACT_SHA256, utc_ns
from lib.ecofill_v2.tables import as_table, read_rows


CLI = Path(__file__).resolve().parents[1] / "scripts" / "10_prepare_ecofill_predictors.py"
EPOCH = "2024-01-01T00:00:00Z"
BASE = utc_ns(EPOCH)
MINUTE = 60 * 10**9
FIT_MEMBER = "support/permissible-rows.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


ENGINE = sha(b"S03 test-only engine evidence; no implementation")
SNAPSHOT = sha(b"synthetic observation snapshot")
EXCLUSIONS = sha(b"[]")
RECIPE = sha(b"synthetic constant recipe")
CONTEXT = dict(id="synthetic-context", kind="application", reference_snapshot_sha256=SNAPSHOT,
               recipe_sha256=RECIPE, exclusions_sha256=EXCLUSIONS)


def stamp(minutes, phase):
    hour, minute = divmod(minutes, 60)
    fraction = f".{phase:09d}" if phase else ""
    return f"2024-01-01T{hour:02d}:{minute:02d}:00{fraction}Z"


def mapping(name, ref, mapped=True):
    return dict(mapping_id=name, physical_series_id=name, reference_series_id=ref,
                status="mapped" if mapped else "unavailable", reason=None if mapped else "unresolved coordinates",
                grid_latitude=10.0 if mapped else None, grid_longitude=-70.0 if mapped else None,
                grid_index=[0, 1] if mapped else None, coordinate_source_id="survey", selection_policy="geographic",
                raw_source_ids=["raw"])


def prepared(*, phase=7, raw_only=False):
    context = dict(CONTEXT)
    support = (json.dumps(["reference@" + stamp(0, phase)]) + "\r\n").encode()
    ref = None if raw_only else "reference"
    if raw_only:
        context["reference_snapshot_sha256"] = None
    sources = [dict(id="survey", role="coordinates", sha256=sha(b"survey")),
               dict(id="raw", role="hourly_era", sha256=sha(b"hourly data")),
               dict(id="recipe", role="recipe", sha256=RECIPE),
               dict(id="exclusions", role="exclusions", sha256=EXCLUSIONS)]
    if ref:
        sources.append(dict(id=ref, role="reference_snapshot", sha256=SNAPSHOT))
    maps = [mapping("tower", ref)]
    calibrations, profiles, predictors = [], [], []

    def target(name, map_id, mode, values):
        selected = "raw" if mode == "raw" else "constant"
        calibration = "cal-" + name
        keys = [BASE + t * MINUTE + phase for t, *_ in values]
        profiles.append(dict(target_series_id=name, dataset="synthetic", physical_series_id=map_id, variable="temp",
                             reference_series_id=ref, cadence_minutes=30, timestamp_convention="instant",
                             mapping_id=map_id, calibration_id=calibration, required_utc_ns=keys,
                             model_support_start_utc=stamp(values[0][0], phase),
                             model_support_end_utc=stamp(values[-1][0], phase), required_timestamp_count=len(keys)))
        fit = mode == "saved_application"
        calibrations.append(dict(
            calibration_id=calibration, target_series_id=name, reference_series_id=ref, selected_kind=selected,
            effective_kind=selected if mode != "unavailable" else "unavailable", coef=[2.0] if fit else [],
            epoch_utc=EPOCH, period_days=365.2425, mode=mode, reference_snapshot_sha256=context["reference_snapshot_sha256"],
            exclusions_sha256=EXCLUSIONS, fit_support=dict(n=1, start_utc=stamp(0, phase), end_utc=stamp(0, phase),
                                                           rows_sha256=sha(support), member=FIT_MEMBER) if fit else None,
            fallback_reason="saved evidence missing" if mode == "unavailable" else None,
            selection_evidence="prepared synthetic vector",
        ))
        for key, (_, status, raw, corrected) in zip(keys, values, strict=True):
            predictors.append(dict(target_series_id=name, mapping_id=map_id, calibration_id=calibration,
                                   timestamp_utc=key, availability=status, era_raw_c=raw, E_c=corrected))

    target("air", "tower", "raw" if raw_only else "saved_application",
           [(0, "available", 20.0, 20.0 if raw_only else 22.0), (30, "raw_missing", None, None),
            (60, "outside_raw_coverage", None, None)])
    reference_profiles, reference_era = [], []
    if ref:
        maps.extend([mapping("tower-missing", ref, False), mapping("reference-cell", ref),
                     mapping("reference-missing", "other-reference", False)])
        target("soil", "tower", "unavailable", [(0, "correction_unavailable", 20.0, None)])
        target("unlocated", "tower-missing", "raw", [(0, "mapping_unavailable", None, None)])
        for name, map_id, values in [
                (ref, "reference-cell", [(0, "available", 10.0), (60, "outside_raw_coverage", None),
                                         (120, "raw_missing", None)]),
                ("other-reference", "reference-missing", [(0, "mapping_unavailable", None)])]:
            keys = [BASE + t * MINUTE + phase for t, *_ in values]
            reference_profiles.append(dict(reference_series_id=name, mapping_id=map_id, cadence_minutes=60,
                                           timestamp_convention="left_mean", support_start_utc=stamp(values[0][0], phase),
                                           support_end_utc=stamp(values[-1][0], phase), required_timestamp_count=len(keys),
                                           required_utc_ns=keys))
            for key, (_, status, raw) in zip(keys, values, strict=True):
                reference_era.append(dict(reference_series_id=name, mapping_id=map_id, timestamp_utc=key,
                                          availability=status, era_raw_c=raw))
    manifest = dict(schema="ecofill.climate_predictors/2", product_id="synthetic-wire",
                    producer=dict(name="S03 fixture", version="test-only", source_sha256=sha(b"prepared vectors")),
                    correction_engine=dict(id="ecofill.era5_math/1", source_sha256=ENGINE, evidence="test-only"),
                    context=context, contract_sha256=CONTRACT_SHA256, source_identities=sources,
                    target_profiles=profiles, reference_profiles=reference_profiles)
    validation = dict(schema="ecofill.climate_validation/1", product_id="synthetic-wire", context_id=context["id"],
                      checks=[dict(id="prepared", status="passed", detail="Prepared M034 values")],
                      limitations=["Test-only engine evidence. This fixture uses prepared values."])
    return dict(manifest=manifest, predictors=predictors, reference_era=reference_era,
                mappings=dict(schema="ecofill.climate_mappings/1", records=maps),
                calibrations=dict(schema="ecofill.climate_calibrations/1", records=calibrations),
                validation=validation, support={FIT_MEMBER: support} if ref else {})


def read(path):
    return json.loads(path.read_bytes())


def save(path, doc):
    payload = json.dumps(doc, ensure_ascii=False).encode()
    path.write_bytes(payload)
    return sha(payload)


def check(folder, pin, *, context=CONTEXT, engine=ENGINE):
    return validate_product(folder, manifest_sha256=pin, context=context, engine_sha256=engine)


def rebind(folder, member):
    manifest = read(folder / "manifest.json")
    entry, = [f for f in manifest["files"] if f["path"] == member]
    data = (folder / member).read_bytes()
    entry.update(bytes=len(data), sha256=sha(data))
    return save(folder / "manifest.json", manifest)


@pytest.fixture
def product(tmp_path):
    folder = tmp_path / "synthetic"
    pin = write_product(folder, **prepared())
    return folder, pin


def test_fresh_script_10_readback_and_raw_file_bindings(product, tmp_path):
    folder, pin = product
    context_path = tmp_path / "caller-context.json"
    save(context_path, CONTEXT)
    result = subprocess.run([sys.executable, "-B", str(CLI), "validate-v2", "--exchange", str(folder),
                             "--manifest-sha256", pin, "--engine-sha256", ENGINE, "--context", str(context_path)],
                            cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, (result.stderr, result.stdout)
    manifest = check(folder, pin)
    assert pin == sha((folder / "manifest.json").read_bytes())
    assert manifest["correction_engine"]["evidence"] == "test-only"
    assert manifest["contract_sha256"] == CONTRACT_SHA256
    assert {f["role"]: f["path"] for f in manifest["files"]} == {
        "predictors": "predictors.parquet", "reference_era": "reference_era.parquet", "mappings": "station_mapping.json",
        "calibrations": "calibration.json", "validation": "validation.json", "support/" + FIT_MEMBER: FIT_MEMBER,
    }
    for member in manifest["files"]:
        data = (folder / member["path"]).read_bytes()
        assert len(data) == member["bytes"]
        assert sha(data) == member["sha256"]
    assert (folder / FIT_MEMBER).read_bytes() == b'["reference@2024-01-01T00:00:00.000000007Z"]\r\n'
    assert read(folder / "calibration.json")["records"][0]["fit_support"]["member"] == FIT_MEMBER
    target = pq.read_table(folder / "predictors.parquet")
    reference = pq.read_table(folder / "reference_era.parquet")
    assert set(target.column_names) == {"target_series_id", "timestamp_utc", "era_raw_c", "E_c",
                                        "mapping_id", "calibration_id", "availability"}
    assert set(reference.column_names) == {"reference_series_id", "mapping_id", "timestamp_utc", "era_raw_c", "availability"}
    assert target["era_raw_c"].to_pylist() == [20.0, None, None, 20.0, None]
    assert target["E_c"].to_pylist() == [22.0, None, None, None, None]
    assert target["timestamp_utc"].cast(pa.int64()).to_pylist()[:3] == [BASE + 7, BASE + 30 * MINUTE + 7, BASE + 60 * MINUTE + 7]
    assert reference["era_raw_c"].to_pylist() == [10.0, None, None, None]
    report = read(folder / "validation.json")
    assert report["unavailable_counts"] == {
        "target": {"mapping_unavailable": 1, "raw_missing": 1, "outside_raw_coverage": 1, "correction_unavailable": 1},
        "reference": {"mapping_unavailable": 1, "raw_missing": 1, "outside_raw_coverage": 1},
    }
    query = next(c for c in report["query_coverage"] if c["target_series_id"] == "air")
    assert query["requested_count"] == 3
    assert query["actual_utc_ns"] == [BASE + 7]
    assert query["holes_utc_ns"] == [BASE + 30 * MINUTE + 7, BASE + 60 * MINUTE + 7]
    reference_record = next(c for c in report["reference_coverage"] if c["reference_series_id"] == "reference")
    assert reference_record["actual_utc_ns"] == [BASE + 7]
    assert reference_record["holes_utc_ns"] == [BASE + 60 * MINUTE + 7, BASE + 120 * MINUTE + 7]


def test_raw_only_writes_a_typed_empty_reference_table(tmp_path):
    inputs = prepared(raw_only=True)
    folder = tmp_path / "raw"
    pin = write_product(folder, **inputs)
    assert check(folder, pin, context=inputs["manifest"]["context"])["reference_profiles"] == []
    reference = pq.read_table(folder / "reference_era.parquet")
    assert reference.num_rows == 0
    assert {f.name: f.type for f in reference.schema} == {
        "reference_series_id": pa.string(), "mapping_id": pa.string(), "availability": pa.string(),
        "era_raw_c": pa.float64(), "timestamp_utc": pa.timestamp("ns", tz="UTC"),
    }
    assert read(folder / "validation.json")["reference_coverage"] == []


def change_column(table, name, values):
    return table.set_column(table.column_names.index(name), name, values)


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize("tz", ["UTC", "+00:00"])
def test_utc_units_reordered_columns_floats_and_harmless_metadata(tmp_path, unit, tz):
    inputs = prepared(phase=0)
    inputs["manifest"]["producer"]["annotation"] = "independent producer"
    inputs["validation"]["checks"][0]["note"] = "display only"
    for kind, field in [("target", "predictors"), ("reference", "reference_era")]:
        table = as_table(inputs[field], kind)
        table = change_column(table, "timestamp_utc", table["timestamp_utc"].cast(pa.timestamp(unit, tz=tz)))
        table = change_column(table, "era_raw_c", table["era_raw_c"].cast(pa.float32()))
        if kind == "target":
            table = change_column(table, "E_c", table["E_c"].cast(pa.float32()))
        table = table.append_column("display_note", pa.array(["audit"] * table.num_rows))
        table = table.select(list(reversed(table.column_names))).replace_schema_metadata({b"purpose": b"synthetic"})
        inputs[field] = table.take(list(reversed(range(table.num_rows))))
        assert {r["timestamp_utc"] for r in read_rows(table, kind)} == {
            v * {"s": 10**9, "ms": 10**6, "us": 10**3, "ns": 1}[unit]
            for v in table["timestamp_utc"].cast(pa.int64()).to_pylist()}
    folder = tmp_path / "product"
    pin = write_product(folder, **inputs)
    assert check(folder, pin)["producer"]["annotation"] == "independent producer"
    for member in ("predictors.parquet", "reference_era.parquet"):
        reopened = pq.read_table(folder / member)
        assert reopened.schema.metadata[b"purpose"] == b"synthetic"
        assert reopened["display_note"].to_pylist() == ["audit"] * reopened.num_rows
        assert reopened["era_raw_c"].type == pa.float32()


@pytest.mark.parametrize("kind,column", [("target", "predictors"), ("reference", "reference_era")])
def test_same_series_nanosecond_keys_survive_round_trip(tmp_path, kind, column):
    row = prepared()[column][0]
    rows = [dict(row, timestamp_utc=BASE + offset) for offset in (1, 2)]
    path = tmp_path / "two-exact-keys.parquet"
    pq.write_table(as_table(rows, kind), path)
    assert [r["timestamp_utc"] for r in read_rows(pq.read_table(path), kind)] == [BASE + 1, BASE + 2]


@pytest.mark.parametrize("column,key,value", [
    ("predictors", "timestamp_utc", 0.125), ("reference_era", "timestamp_utc", BASE * 10**9),
    ("predictors", "E_c", 2**53 + 1), ("reference_era", "era_raw_c", 2**53 + 1),
])
def test_writer_rejects_lossy_prepared_values_before_publication(tmp_path, column, key, value):
    inputs = prepared()
    inputs[column][0][key] = value
    folder = tmp_path / "invalid"
    with pytest.raises(ValueError):
        write_product(folder, **inputs)
    assert not folder.exists()


def test_existing_product_keeps_its_pinned_members(product):
    folder, original = product
    with pytest.raises(FileExistsError):
        write_product(folder, **prepared(raw_only=True))
    assert check(folder, original)["product_id"] == "synthetic-wire"


@pytest.mark.parametrize("pin", ["manifest", "engine", "id", "kind", "recipe_sha256", "reference_snapshot_sha256", "exclusions_sha256"])
def test_caller_pins_are_independent(product, pin):
    folder, manifest_pin = product
    context = CONTEXT.copy()
    if pin in context:
        context[pin] = "replay" if pin == "kind" else "0" * 64
    with pytest.raises(ValueError):
        check(folder, "0" * 64 if pin == "manifest" else manifest_pin, context=context,
              engine="0" * 64 if pin == "engine" else ENGINE)


@pytest.mark.parametrize("member", ["manifest.json", "predictors.parquet", "reference_era.parquet", "station_mapping.json",
                                    "calibration.json", "validation.json", FIT_MEMBER])
def test_incomplete_exchange_rejected(product, member):
    folder, pin = product
    (folder / member).unlink()
    with pytest.raises((ValueError, OSError)):
        check(folder, pin)


@pytest.mark.parametrize("member", ["predictors.parquet", "reference_era.parquet", "calibration.json", FIT_MEMBER])
def test_changed_member_rejected_even_when_size_matches(product, member):
    folder, pin = product
    path = folder / member
    changed = bytearray(path.read_bytes())
    changed[0] ^= 1
    path.write_bytes(changed)
    with pytest.raises(ValueError):
        check(folder, pin)


@pytest.mark.parametrize("case", ["duplicate_role", "duplicate_path", "case_alias", "escape", "absolute", "backslash",
                                  "self", "missing_role", "size_bool", "size_drift", "engine_id", "engine_hash", "contract_drift"])
def test_rejects_rebound_manifest_structure(product, case):
    folder, _ = product
    manifest = read(folder / "manifest.json")
    support, = [f for f in manifest["files"] if f["path"] == FIT_MEMBER]
    if case == "duplicate_role":
        support["role"] = "predictors"
    elif case in {"duplicate_path", "case_alias", "escape", "absolute", "backslash", "self"}:
        support["path"] = {"duplicate_path": "predictors.parquet", "case_alias": "PREDICTORS.PARQUET",
                           "escape": "../outside.json", "absolute": (folder / "outside.json").as_posix(),
                           "backslash": "support\\permissible-rows.json", "self": "manifest.json"}[case]
    elif case == "missing_role":
        manifest["files"] = [f for f in manifest["files"] if f["role"] != "reference_era"]
    elif case in ("size_bool", "size_drift"):
        support["bytes"] = True if case == "size_bool" else support["bytes"] + 1
    elif case == "engine_id":
        manifest["correction_engine"]["id"] = "other"
    elif case == "engine_hash":
        manifest["correction_engine"]["source_sha256"] = "0" * 64
    else:
        manifest["contract_sha256"]["contract_v2.json"] = "0" * 64
    with pytest.raises((ValueError, OSError)):
        check(folder, save(folder / "manifest.json", manifest))


def test_two_support_paths_cannot_alias_the_same_file(product):
    folder, _ = product
    manifest = read(folder / "manifest.json")
    entry, = [f for f in manifest["files"] if f["path"] == FIT_MEMBER]
    alias = "support/second-name.json"
    os.link(folder / FIT_MEMBER, folder / alias)
    manifest["files"].append(dict(entry, path=alias, role="support/" + alias))
    with pytest.raises(ValueError):
        check(folder, save(folder / "manifest.json", manifest))


@pytest.mark.parametrize("profiles", ["target_profiles", "reference_profiles"])
def test_repinned_cadence_must_agree_with_the_stored_native_keys(product, profiles):
    folder, _ = product
    manifest = read(folder / "manifest.json")
    manifest[profiles][0]["cadence_minutes"] *= 2
    with pytest.raises(ValueError, match="native cadence"):
        check(folder, save(folder / "manifest.json", manifest))


def test_multiple_grids_of_one_reference_need_an_explicit_binding(tmp_path):
    inputs = prepared()
    inputs["manifest"]["reference_profiles"][1]["reference_series_id"] = "reference"
    inputs["reference_era"][-1]["reference_series_id"] = "reference"
    inputs["mappings"]["records"][-1]["reference_series_id"] = "reference"
    for target in inputs["manifest"]["target_profiles"]:
        target["reference_mapping_id"] = "reference-cell"
    folder = tmp_path / "multiple-grids"
    pin = write_product(folder, **inputs)
    manifest = check(folder, pin)
    assert len(manifest["reference_profiles"]) == 2
    del manifest["target_profiles"][0]["reference_mapping_id"]
    with pytest.raises(ValueError, match="ambiguous reference series"):
        check(folder, save(folder / "manifest.json", manifest))


@pytest.mark.parametrize("tz", ["+01:00", "Europe/London"])
def test_readback_requires_a_fixed_zero_offset(product, tz):
    folder, _ = product
    path = folder / "reference_era.parquet"
    table = pq.read_table(path)
    timestamps = table["timestamp_utc"].cast(pa.timestamp("ns", tz=tz))
    pq.write_table(change_column(table, "timestamp_utc", timestamps), path)
    with pytest.raises(ValueError, match="UTC timestamp"):
        check(folder, rebind(folder, path.name))


@pytest.mark.parametrize("member,case", [
    ("manifest.json", "duplicate_source"), ("manifest.json", "duplicate_target"), ("manifest.json", "duplicate_reference"),
    ("manifest.json", "target_mapping"), ("manifest.json", "reference_mapping"), ("manifest.json", "calibration_id"),
    ("manifest.json", "target_reference"), ("manifest.json", "profile_count"), ("manifest.json", "profile_bound"),
    ("station_mapping.json", "duplicate_record"), ("station_mapping.json", "raw_source"), ("station_mapping.json", "coordinate_source"),
    ("calibration.json", "duplicate_record"), ("calibration.json", "support_path"), ("calibration.json", "support_is_core"),
    ("calibration.json", "fit_count"), ("calibration.json", "snapshot"), ("calibration.json", "exclusions"),
    ("validation.json", "unavailable_count"), ("validation.json", "query_count"), ("validation.json", "reference_keys"),
    ("validation.json", "raw_count"),
])
def test_rejects_repinned_dangling_or_inconsistent_metadata(product, member, case):
    folder, _ = product
    doc = read(folder / member)
    if case.startswith("duplicate_"):
        field = {"duplicate_source": "source_identities", "duplicate_target": "target_profiles",
                 "duplicate_reference": "reference_profiles", "duplicate_record": "records"}[case]
        doc[field].append(doc[field][0])
    elif member == "manifest.json":
        if case == "reference_mapping":
            doc["reference_profiles"][0]["mapping_id"] = "unknown"
        else:
            change = {"target_mapping": ("mapping_id", "unknown"), "calibration_id": ("calibration_id", "unknown"),
                      "target_reference": ("reference_series_id", "unknown"), "profile_count": ("required_timestamp_count", 99),
                      "profile_bound": ("model_support_end_utc", EPOCH)}[case]
            doc["target_profiles"][0][change[0]] = change[1]
    elif member == "station_mapping.json":
        if case == "raw_source":
            doc["records"][0]["raw_source_ids"] = ["unknown"]
        else:
            doc["records"][0]["coordinate_source_id"] = "unknown"
    elif member == "calibration.json":
        record = doc["records"][0]
        if case in ("snapshot", "exclusions"):
            record["reference_snapshot_sha256" if case == "snapshot" else "exclusions_sha256"] = "0" * 64
        elif case == "fit_count":
            record["fit_support"]["n"] = -1
        else:
            record["fit_support"]["member"] = "validation.json" if case == "support_is_core" else "unlisted.json"
    elif case == "unavailable_count":
        doc["unavailable_counts"]["target"]["raw_missing"] = 0
    elif case == "reference_keys":
        doc["reference_coverage"][0]["actual_utc_ns"] = [BASE]
    else:
        doc["query_coverage" if case == "query_count" else "raw_coverage"][0]["actual_count"] += 1
    pin = save(folder / member, doc)
    if member != "manifest.json":
        pin = rebind(folder, member)
    with pytest.raises(ValueError):
        check(folder, pin)


@pytest.mark.parametrize("member", ["predictors.parquet", "reference_era.parquet"])
@pytest.mark.parametrize("case", ["duplicate", "key_drift", "naive", "overflow", "missing_column", "nonfloat",
                                   "infinite", "nan", "raw_null", "raw_present", "bad_status", "negative_infinity"])
def test_rejects_repinned_parquet(product, member, case):
    folder, _ = product
    path = folder / member
    table = pq.read_table(path)
    if case == "duplicate":
        table = pa.concat_tables([table, table.slice(0, 1)])
    elif case in ("key_drift", "naive", "overflow"):
        keys = table["timestamp_utc"].cast(pa.int64()).to_pylist()
        if case == "overflow":
            keys = [2**63 - 1] * len(keys)
        if case == "key_drift":
            keys[1] += 1
        type_ = pa.timestamp("ms" if case == "overflow" else "ns", tz=None if case == "naive" else "UTC")
        table = change_column(table, "timestamp_utc", pa.array(keys, type=type_))
    elif case == "missing_column":
        table = table.drop_columns(["mapping_id"])
    elif case == "bad_status":
        values = table["availability"].to_pylist()
        values[0] = "estimated"
        table = change_column(table, "availability", pa.array(values))
    else:
        values = table["era_raw_c"].to_pylist()
        if case == "nonfloat":
            new = table["era_raw_c"].cast(pa.int32())
        else:
            if case == "raw_present":
                values[1] = 15.0
            else:
                values[0] = {"nan": float("nan"), "infinite": float("inf"),
                             "negative_infinity": float("-inf"), "raw_null": None}[case]
            new = pa.array(values, type=pa.float64())
        table = change_column(table, "era_raw_c", new)
    pq.write_table(table, path)
    with pytest.raises(ValueError):
        check(folder, rebind(folder, member))


@pytest.mark.parametrize("row,value", [(0, None), (1, 12.0), (3, float("nan")), (4, float("inf"))])
def test_rejects_wrong_corrected_value_for_availability(product, row, value):
    folder, _ = product
    path = folder / "predictors.parquet"
    table = pq.read_table(path)
    values = table["E_c"].to_pylist()
    values[row] = value
    pq.write_table(change_column(table, "E_c", pa.array(values, type=pa.float64())), path)
    with pytest.raises(ValueError):
        check(folder, rebind(folder, path.name))
