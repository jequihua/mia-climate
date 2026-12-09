"""Authenticate the named offline M029 application inputs and replay cases."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import hourly_assets
from .ecofill_v2.alignment import align_grids
from .ecofill_v2.correction import ENGINE_ID, ENGINE_SHA256, correct_grids
from .ecofill_v2.exchange import _member_path as _archive_path, write_product
from .ecofill_v2.pipeline import _json_sha256, _producer
from .ecofill_v2.profiles import CONTRACT_SHA256, RECIPE_FIELDS, utc_ns
from .ecofill_v2.saved import profile_binding
from .ecofill_v2.tables import as_table



_DELIVERY = "local_state/experiments/m029/delivery-v6"
_WORK = "local_state/experiments/m029/numerical-v6"
_ACCEPTED_SHA256 = "7b8fb38caed632c2b23b11a4ab51b0b657a2ad0ff1b617256e4fcd5c919c207e"
# Raw identities approved for the archive-relative handoff, its original index and inventory.
_LOCAL_INDEX = "ede3c35c4d84191bf0cc011524f26b596cc77beda4880d6f19d2f014d8de3a79"
_ORIGINAL_INDEX = "d3909d433a9fe4789c859a37ff045ff3a30c1438591f4a2bba6374c404fe7ac6"
_INVENTORY = "a2e542b7815fac00b7afa9df3ee26fe48e1dc53ff969ec830111787983913d13"
REPLAY_ATOL_C = 1e-10
_REPORT = "evidence_v6/report-r15-v3/"
_READBACK = "evidence_v6/readback-r15-v4/"


def _file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _equal(left, right, obligation):
    if left != right:
        raise ValueError(f"M029 {obligation} mismatch")


def _bound_file(root, record, parent_sha256):
    """Verify an index entry against the historical parent and the on-disk bytes."""
    _equal(record["sha256"], parent_sha256, "parent binding")
    path = _archive_path(root, record["path"])
    _equal(path.stat().st_size, record["bytes"], "member size")
    _equal(_file_sha256(path), parent_sha256, "member digest")
    return path


def _json_file(path):
    return json.loads(path.read_bytes())


def _unique(rows, key):
    items = {row[key]: row for row in rows}
    _equal(len(items), len(rows), f"unique {key}")
    return items


def _delivery_evidence(root, index, manifest):
    """Return scientific parent maps after following the report and final readback."""
    files = manifest["files"]
    chain = {}
    for name, record in index["accepted_chain"].items():
        _equal(record["path"], f"{_DELIVERY}/{name}", "delivery member identity")
        _equal(record["bytes"], files[name]["bytes"], "sealed member size")
        chain[name] = _json_file(_bound_file(root, record, files[name]["sha256"]))

    readback_record = {**manifest["readback.json"], "path": f"{_DELIVERY}/readback.json"}
    readback = _json_file(_bound_file(root, readback_record, manifest["readback.json"]["sha256"]))
    _equal(readback["passed"], True, "final readback")
    _equal(readback["verified_bundle_sha256"], manifest["bundle_sha256"], "verified bundle")
    report = chain[_REPORT + "report_reconciliation.json"]
    preflight = chain[_REPORT + "recovery_preflight.json"]
    execution = chain[_REPORT + "execution_bindings.json"]
    final = chain[_READBACK + "reconciliation.json"]
    final_preflight = chain[_READBACK + "preflight.json"]
    release = chain[_READBACK + "release.json"]
    outcome = readback["report_evidence"]
    _equal(outcome["passed"], True, "report readback")
    for key in ("preflight", "release"):
        pin = files[_READBACK + key + ".json"]["sha256"]
        _equal(outcome["publication_evidence"][key + "_sha256"], pin, "publication evidence")
        _equal(manifest["architect_release_sha256" if key == "release" else "preflight_sha256"],
               pin, "publication identity")
        report_pin = files[_REPORT + "recovery_" + key + ".json"]["sha256"]
        _equal(outcome["report_" + key + "_sha256"], report_pin, "report evidence")
        _equal(execution["architect_release_sha256" if key == "release" else "preflight_sha256"],
               report_pin, "execution authority")
    _equal(release["preflight_sha256"], manifest["preflight_sha256"], "release preflight")
    for owner in (release, final_preflight, preflight):
        _equal(owner["report_reconciliation"]["sha256"],
               files[_REPORT + "report_reconciliation.json"]["sha256"], "report reconciliation")
    for owner in (release, final_preflight):
        _equal(owner["readback_reconciliation"]["sha256"],
               files[_READBACK + "reconciliation.json"]["sha256"], "readback reconciliation")
    for name, binding in final["carried_members"].items():
        _equal(binding, files[name], "readback carried member")
    for name, digest in execution["recovery_bundle_members"].items():
        _equal(digest, files[_REPORT + name]["sha256"], "execution recovery member")
    for owner in (preflight, final, final_preflight, release):
        _equal(owner["carried_phases"]["application"], report["carried_phases"]["application"],
               "carried application execution")
    _equal(execution["selection_sha256"], manifest["selection_sha256"], "execution selection")
    _equal(final["native"]["phase_products"], report["phase_products"], "readback phase products")
    for name, digest in preflight["products"].items():
        _equal(final_preflight["products"][name], digest, "readback preflight product")
    _equal(preflight["inputs_sha256"], manifest["inputs_sha256"], "preflight input registry")
    return preflight["products"], report["phase_products"], chain[_REPORT + "calibration.json"]


def _work_file(root, record, relative, bindings):
    _equal(record["path"], f"{_WORK}/{relative}", "historical work member identity")
    return _bound_file(root, record, bindings[relative])


def _raw_inputs(root, index, manifest):
    registry = _json_file(_bound_file(root, index["input_manifest"], manifest["inputs_sha256"]))
    raw = _unique([item for item in registry["files"] if item["role"] == "private_era5_hourly_input"],
                  "path")
    indexed = _unique(index["era_archives"], "path")
    _equal(set(indexed), set(raw), "ERA file population")
    for name, record in indexed.items():
        _equal(record["bytes"], raw[name]["bytes"], "ERA registry size")
        _bound_file(root, record, raw[name]["sha256"])
    return raw


def _portable_members(root, index, manifest, raw):
    export = index["portable_export"]
    record = export["manifest"]
    # This transfer pin comes from the authenticated handoff. The derived manifest
    # must also point back to the same M029 evidence before its members can be used.
    portable = _json_file(_bound_file(root, record, record["sha256"]))
    _equal(portable["accepted_bundle_manifest_sha256"], _ACCEPTED_SHA256, "portable delivery")
    _equal(portable["m029_inputs_sha256"], manifest["inputs_sha256"], "portable input registry")
    for name, digest in portable["bundle_evidence"].items():
        _equal(digest, manifest["files"][name]["sha256"], "portable source evidence")
    era = [item for item in portable["historical_climate_input_bindings"]
           if item["role"] == "private_era5_hourly_input"]
    _equal(_unique(era, "path"), raw, "portable ERA registry")
    members = {}
    for name, item in export["members"].items():
        _equal(item["bytes"], portable["members"][name]["bytes"], "portable member size")
        members[name] = _bound_file(root, item, portable["members"][name]["sha256"])
        _equal(members[name].parent, _archive_path(root, record["path"]).parent,
               "portable member directory")
        _equal(members[name].name, name, "portable member identity")
    return members


def _case_members(root, case, application, products, geography, portable_fit, recipe):
    sid = case["target_id"]
    reference = case["reference_id"]
    cal = application["calibration"]
    _equal(case["geography"], geography, "case frozen geography")
    _equal(case["calibration"], cal, "case final calibration")
    _equal(case["fit_support"], portable_fit["fit_support"], "case fit support")
    for name, series in (("target_array", sid), ("reference_temperature_array", reference)):
        record = case[name]
        _equal(record["series_id"], series, "case prepared series")
        _work_file(root, record, f"prepared/series/{series}.parquet", products)
    support_path = _work_file(root, case["support"], f"r11/preflight/support/{sid}.json", products)
    support = _json_file(support_path)["application"]
    donor = support["donor_lineage"]["T"]
    _equal(donor["source"], reference, "application donor")
    _equal(donor["forbidden"], 0, "application excluded donor rows")
    _equal(donor["mask_sha256"], cal["fit_mask_sha256"], "application fit-mask binding")
    _equal(support["calibration_sha256"], case["fit_support"]["rows_sha256"],
           "application support rows")
    _equal(support["calibration_rows"], case["fit_support"]["n"], "application support count")
    target = case["target_array"]
    native_grid = {"count": target["rows"], "start_utc": target["start_utc"], "end_utc": target["end_utc"]}
    correction = {k: portable_fit[k] for k in ("coef", "effective_kind", "selected_kind")}
    for field, value in (
        ("target_series_id", sid), ("reference_series_id", reference),
        ("source_plan_sha256", case["plan"]["sha256"]), ("source_support_sha256", case["support"]["sha256"]),
        ("source_application_sha256", case["application_result"]["sha256"]),
        ("truth_source_sha256", target["sha256"]), ("native_grid", native_grid),
        ("physical_series_id", case["station"]), ("mapping_id", "v6-map-" + case["station"]),
        ("mapping_status", geography["status"]), ("timestamp_convention", case["timestamp_convention"]),
        ("cadence_minutes", case["cadence_minutes"]), ("dataset", case["family"]),
        ("variable", case["variable"]), ("eligible_training_rows", support["train_rows"]),
        ("fit_support", case["fit_support"]), ("calibration_id", portable_fit["calibration_id"]),
        ("saved_correction", correction),
    ):
        _equal(recipe[field], value, "portable application recipe " + field)
    _equal(set(case["prediction_arrays"]), {"values.npy", "rows.npy", "recipes.json"},
           "application output members")
    for name, record in case["prediction_arrays"].items():
        _equal(record["path"], f"{_WORK}/r11/application/{sid}/{name}", "application output identity")
        _bound_file(root, record, application["files"][name])


def authenticate_archive(root):
    """Authenticate the fixed, bounded historical population before reading case values."""
    root = Path(root).resolve()
    manifest_path = _archive_path(root, f"{_DELIVERY}/bundle_manifest.json")
    if _file_sha256(manifest_path) != _ACCEPTED_SHA256:
        raise ValueError("accepted M029 delivery manifest digest mismatch")
    manifest = _json_file(manifest_path)
    index_path = _archive_path(root, "replay_cases.json")
    _equal(_file_sha256(index_path), _LOCAL_INDEX, "archive-relative case index")
    index = _json_file(index_path)
    _authenticate_handoff(root, index)
    _equal(index["accepted_manifest"]["path"], f"{_DELIVERY}/bundle_manifest.json", "delivery path")
    _bound_file(root, index["accepted_manifest"], _ACCEPTED_SHA256)
    products, phases, policies = _delivery_evidence(root, index, manifest)
    raw = _raw_inputs(root, index, manifest)
    members = _portable_members(root, index, manifest, raw)

    prep = _json_file(_work_file(root, index["preparation"], "prepared/preparation.json", phases))
    _equal(index["preparation"]["sha256"], products["prepared/preparation.json"], "preparation")
    _equal(prep["inputs_sha256"], manifest["inputs_sha256"], "preparation input registry")
    for key, name in (("catalogue", "catalogue.parquet"), ("geography", "geography.json")):
        _equal(index[key]["sha256"], prep["artifacts"][name], "prepared artifact")
        _work_file(root, index[key], "prepared/" + name, products)
    catalogue = _unique(pq.read_table(root / index["catalogue"]["path"]).to_pylist(), "series_id")
    geography = _json_file(root / index["geography"]["path"])
    _equal(geography, _json_file(members["geography.json"]), "portable frozen geography")
    freeze = _json_file(_work_file(root, index["freeze"], "r11/freeze/freeze.json", phases))
    selection = _json_file(_work_file(root, index["selection"], "r11/selection/selection.json", phases))
    _equal(index["freeze"]["sha256"], manifest["freeze_sha256"], "sealed freeze")
    _equal(index["freeze"]["sha256"], products["r11/freeze/freeze.json"], "preflight freeze")
    _equal(selection["freeze_sha256"], manifest["freeze_sha256"], "selection freeze")
    _equal(index["selection"]["sha256"], manifest["selection_sha256"], "sealed selection")
    _equal(selection["calibration_policy"], policies, "sealed policy selection")
    inventory = _unique(index["policy_inventory"], "target_id")
    targets = set(freeze["targets"])
    _equal(len(targets), len(freeze["targets"]), "unique frozen targets")
    for collection in (inventory, policies, freeze["series_plans_sha256"]):
        _equal(set(collection), targets, "frozen application population")
    coefficients = _unique(_json_file(members["coefficients.json"])["records"], "target_series_id")
    exclusions = _json_file(members["exclusions.json"])["targets"]
    recipes = _json_file(members["recipes.json"])
    _equal(recipes["reference_snapshot_sha256"], index["portable_export"]["members"]["references.parquet"]["sha256"],
           "recipe reference snapshot")
    cases = _unique(index["cases"], "target_id")
    population = Counter()
    missing = 0
    for sid, item in inventory.items():
        policy = policies[sid]
        row = catalogue[sid]
        geo = geography[row["identity"]]
        ref = item["reference_id"]
        reference = catalogue[ref]
        _equal(row["reference"], "|".join(reference[k] for k in ("family", "identity", "variable")),
               "catalogue reference identity")
        for field, column in (("family", "family"), ("station", "identity"), ("variable", "variable"),
                              ("cadence_minutes", "cadence_minutes"), ("timestamp_convention", "era_convention"),
                              ("mapping_status", "era_status")):
            _equal(item[field], row[column], "catalogue " + field)
        _equal(geo["status"], item["mapping_status"], "frozen mapping status")
        available = geo["status"] == "mapped"
        _equal(item["available"], available, "mapping availability")
        plan = item["plan"]
        _equal(plan["sha256"], freeze["series_plans_sha256"][sid], "frozen plan")
        plan_doc = _json_file(_work_file(root, plan, f"r11/freeze/series/{sid}.json", products))
        _equal(plan_doc["series_id"], sid, "plan target")
        _equal(plan_doc["profile"]["reference"], ref, "plan reference")
        _equal(policy["target"], sid, "selection target")
        _equal(policy["reference"], ref, "selection reference")
        _equal(item["selected_kind"], policy["chosen"], "selected correction")
        _equal(item["selected_basis"], policy["basis"], "selection basis")
        result = item["application_result"]
        app = _json_file(_work_file(root, result, f"r11/application/{sid}/result.json", phases))
        _equal(app["series_id"], sid, "application target")
        cal = app.get("calibration")
        if not cal or cal.get("chosen") not in cal.get("fits", {}):
            missing += 1
            if sid in cases:
                raise ValueError("missing final calibration for indexed M029 case")
            continue
        _equal(cal["reference"], ref, "application reference")
        fit = cal["fits"][cal["chosen"]]
        effective = fit["kind"]
        fallback = effective != policy["chosen"]
        for name, value in (("applied_kind", effective), ("fallback", fallback),
                            ("calibration_n", fit["n"]), ("coefficient_count", len(fit["coef"]))):
            _equal(item[name], value, "inventory " + name)
        population[(policy["chosen"], effective, available)] += 1
        portable = coefficients[sid]
        for name, value in (
            ("source_application_sha256", result["sha256"]), ("application_attribution", cal["source"]),
            ("reference_series_id", ref), ("source_fit_exclusions_sha256", cal["fit_mask_sha256"]),
            ("selection_evidence", policy), ("selected_kind", policy["chosen"]),
            ("effective_kind", effective), ("coef", fit["coef"]),
            ("reference_snapshot_sha256", index["portable_export"]["members"]["references.parquet"]["sha256"]),
            ("exclusions_sha256", index["portable_export"]["members"]["exclusions.json"]["sha256"]),
        ):
            _equal(portable[name], value, "portable " + name)
        _equal(portable["fit_support"]["n"], fit["n"], "portable fit support count")
        _equal(exclusions[sid], {"reference_series_id": ref, "fit_mask_sha256": cal["fit_mask_sha256"]},
               "portable application exclusions")
        if sid in cases:
            case = cases[sid]
            for name in item:
                _equal(case[name], item[name], "case inventory " + name)
            _case_members(root, case, app, products, geo, portable, recipes["targets"][sid])
    summary = {
        "catalogue": len(catalogue), "frozen_targets": len(targets),
        "outside_frozen_targets": len(set(catalogue) - targets),
        "selected_applied_availability": [
            {"selected": selected, "applied": applied, "available": available, "count": n}
            for (selected, applied, available), n in sorted(population.items())
        ],
        "application_fallbacks": sum(n for (selected, applied, _), n in population.items()
                                     if selected != applied),
    }
    _equal(summary, index["counts"], "historical population totals")
    summary.update(missing_final_calibrations=missing, era_files=len(raw),
                   archived_output_members=sum(len(case["prediction_arrays"]) for case in cases.values()))
    return index, summary


def _handoff_refs(value):
    """Traverse the two index documents, never the filesystem."""
    if isinstance(value, dict):
        if "path" in value and "sha256" in value:
            yield value
        for child in value.values():
            yield from _handoff_refs(child)
    elif isinstance(value, list):
        for child in value:
            yield from _handoff_refs(child)


def _authenticate_handoff(root, index):
    inventory_file = _archive_path(root, "bundle_inventory.json")
    if _file_sha256(inventory_file) != _INVENTORY:
        raise ValueError("archive inventory differs from owner pin")
    inventory = json.loads(inventory_file.read_bytes())["files"]
    original = json.loads(_bound_file(root, index["original_handoff"], _ORIGINAL_INDEX).read_bytes())
    # Packaging changed the root and added the helper ZIP. The scientific records
    # (including all selected cases and references) must still agree in full.
    for key in original.keys() - {"schema", "repository_root", "read_policy", "software"}:
        if index[key] != original[key]:
            raise ValueError("local replay index differs from original scientific records")
    if any(index["software"][k] != v for k, v in original["software"].items()):
        raise ValueError("historical software records differ between indexes")
    seen = set()
    for handoff, count in ((original, 742), (index, 744)):
        members = set()
        for ref in _handoff_refs(handoff):
            rel = ref["path"]
            pin = inventory[rel]
            if (ref["sha256"], ref["bytes"]) != (pin["sha256"], pin["bytes"]):
                raise ValueError("transfer reference differs from the inventoried byte identity")
            if rel not in seen:
                _bound_file(root, ref, pin["sha256"])
                seen.add(rel)
            members.add(rel)
        if len(members) != count:
            raise ValueError("unexpected historical transfer population")

    software = index["software"]
    for launch, refs in software["launch_source_receipts"].items():
        start, finish = (json.loads((root / refs[key]["path"]).read_bytes()) for key in ("start", "finish"))
        if (start["launch_id"] != launch or finish["launch_id"] != launch
                or start["event"] != "start" or finish["event"] != "finish" or not start["sources"]
                or start["source_closure_sha256"] != refs["source_closure_sha256"]
                or not finish["source_closure_complete"] or not finish["runtime_sources"]["complete"]):
            raise ValueError("historical launch source identity differs from indexed receipts")
    # Inspect the named module in memory. The ZIP is evidence, never executable code.
    helper = software["shared_helper"]
    with zipfile.ZipFile(root / software["helper_archive"]["path"]) as package:
        if hashlib.sha256(package.read("ecofill_era5_math.py")).hexdigest() != helper["sha256"]:
            raise ValueError("packaged correction helper differs from the admitted source")


def _case_check(condition, field):
    if not condition:
        raise ValueError(f"M029 evidence differs at {field}")


def _support_rows_sha256(mask):
    """M029 preflight hashes dtype, shape, then native row indices in little endian."""
    mask = np.asarray(mask)
    if mask.ndim != 1 or mask.dtype != bool:
        raise ValueError("support requires a one-dimensional boolean mask")
    indices = np.flatnonzero(mask).astype("<i8")
    return hashlib.sha256(f"int64{indices.shape}".encode() + indices.tobytes()).hexdigest()


def _compare_temperatures(actual, expected):
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    if actual.ndim != 1 or actual.shape != expected.shape:
        raise ValueError("temperature comparison requires equal-length vectors")
    finite = np.isfinite(actual)
    wanted = np.isfinite(expected)
    # NaN represents an Arrow null after conversion. Infinity is never a null.
    mask_errors = int(np.count_nonzero((finite != wanted) | np.isinf(actual) | np.isinf(expected)))
    paired = finite & wanted
    errors = np.abs(actual[paired] - expected[paired])
    value_errors = int(np.count_nonzero(errors > REPLAY_ATOL_C))
    return dict(rows=len(actual), finite=int(paired.sum()), mask_mismatches=mask_errors,
                value_mismatches=value_errors, max_abs_error_c=float(errors.max()) if errors.size else None,
                passed=mask_errors == 0 and value_errors == 0)


def _reconstructed_e(keys_ns, raw, fit):
    """Independent scalar evaluation of the M029 recipe on the saved native grid."""
    keys = np.asarray(keys_ns)
    raw = np.asarray(raw, dtype=np.float64)
    if keys.ndim != 1 or keys.shape != raw.shape:
        raise ValueError("raw values and UTC keys must have equal one-dimensional shapes")
    kind = fit["kind"]
    coef = fit["coef"]
    if len(coef) != {"raw": 0, "constant": 1, "seasonal": 3}[kind]:
        raise ValueError("coefficient count differs from chosen kind")
    if kind == "raw":
        return raw.copy()
    if kind == "constant":
        return raw + coef[0]
    result = raw.copy()
    for i in np.flatnonzero(np.isfinite(raw)):
        days = (int(keys[i]) - 1_704_067_200_000_000_000) / 86_400_000_000_000
        angle = math.tau * ((days % 365.2425) / 365.2425)
        result[i] += coef[0] + coef[1] * math.sin(angle) + coef[2] * math.cos(angle)
    return result


def _native_keys(table, name):
    column = table[name]
    _case_check(column.type == pa.timestamp("ns", tz="UTC") and not column.null_count, name)
    return column.cast(pa.int64()).to_numpy()


def _prepared_series(root, binding, series_id):
    table = pq.ParquetFile(root / binding["path"]).read()
    keys = _native_keys(table, "timestamp")
    _case_check(binding["series_id"] == series_id and len(keys) == binding["rows"] and len(keys) > 0
                and np.all(keys[1:] > keys[:-1])
                and (keys[0], keys[-1]) == (utc_ns(binding["start_utc"]), utc_ns(binding["end_utc"])),
                "prepared series identity, UTC keys or extent")
    for field, count in (("present", "source_present_rows"), ("truth", "truth_rows")):
        column = table[field]
        _case_check(column.type == pa.bool_() and not column.null_count
                    and column.to_numpy().sum() == binding[count], field)
    for field, count in (("value", "finite_temperature_or_target_values"), ("era_raw", "finite_aligned_raw_era")):
        values = table[field].to_numpy()
        _case_check(table[field].type == pa.float64() and not np.isinf(values).any()
                    and np.isfinite(values).sum() == binding[count], field)
    return table, keys


def _case_support(root, case, members, original, reference, keys):
    def member_json(name):
        return json.loads((root / members[name]["path"]).read_bytes())

    target_id = case["target_id"]
    ref_id = original["reference"]
    app = json.loads((root / case["support"]["path"]).read_bytes())["application"]
    portable = pq.read_table(root / members["references.parquet"]["path"], filters=[("reference_series_id", "=", ref_id)])
    _case_check(np.array_equal(_native_keys(portable, "timestamp_utc"), keys), "portable reference UTC keys")
    for source, field in (("truth", "truth_mask"), ("present", "source_present"),
                          ("value", "value"), ("era_raw", "era_raw_c")):
        _case_check(np.array_equal(reference[source].to_numpy(), portable[field].to_numpy(), equal_nan=True),
                    f"portable reference {field}")
    excluded = np.zeros(len(reference), dtype=bool)
    packed_sha = hashlib.sha256(np.packbits(excluded).tobytes()).hexdigest()
    exclusion_record = member_json("exclusions.json")["targets"][target_id]
    _case_check(exclusion_record["reference_series_id"] == ref_id
                and exclusion_record["fit_mask_sha256"] == original["fit_mask_sha256"] == packed_sha
                and app["exclusion_sha256"] == hashlib.sha256(b"era").hexdigest(),
                "all-false application exclusions")
    permitted = reference["truth"].to_numpy() & np.isfinite(reference["era_raw"].to_numpy()) & ~excluded
    _case_check(np.array_equal(permitted, portable["fit_support"].to_numpy()), "portable support mask")
    rows_sha = _support_rows_sha256(permitted)
    fit = original["fits"][original["chosen"]]
    record, = (r for r in member_json("coefficients.json")["records"] if r["target_series_id"] == target_id)
    support = record["fit_support"]
    _case_check(record["reference_series_id"] == ref_id and record["source_fit_exclusions_sha256"] == packed_sha
                and record["source_application_sha256"] == case["application_result"]["sha256"]
                and record["reference_snapshot_sha256"] == members["references.parquet"]["sha256"]
                and record["exclusions_sha256"] == members["exclusions.json"]["sha256"]
                and record["selected_kind"] == case["selected_kind"]
                and record["effective_kind"] == fit["kind"] and record["coef"] == fit["coef"],
                "portable coefficient attribution")
    _case_check(support == case["fit_support"] and support["member"] == "references.parquet"
                and support["n"] == app["calibration_rows"] == fit["n"] == int(permitted.sum())
                and support["rows_sha256"] == app["calibration_sha256"] == rows_sha, "application support")
    support_keys = keys[permitted]
    if support_keys.size:
        _case_check((support_keys[0], support_keys[-1]) == (utc_ns(support["start_utc"]), utc_ns(support["end_utc"])),
                    "application fit span")
    else:
        _case_check(support["start_utc"] is None and support["end_utc"] is None, "empty fit span")
    return record, permitted, excluded


def _frozen_cell(root, index, case, mapping_id):
    """Decode only the admitted M029 cell, preserving its indices across chunks."""
    geo = case["geography"]
    region = geo.get("region")
    mapped = geo["status"] == "mapped"
    indices = [geo["latitude_index"], geo["longitude_index"]] if mapped else None
    clock, kelvin = [], []
    raw_ids = []
    for item in sorted(index["era_archives"], key=lambda a: a["start_utc"]):
        if not mapped or region not in Path(item["path"]).parts:
            continue
        path = root / item["path"]
        with hourly_assets._open_temperature(path) as (decoded, encoded, _):
            field = decoded["t2m"]
            # The archive's GRIB conversion uses CF standard_name="unknown".
            # Its own instantaneous 2 m identity permits a local metadata translation.
            _case_check(field.attrs.get("GRIB_shortName") == "2t" and field.attrs.get("GRIB_paramId") == 167
                        and field.attrs.get("GRIB_stepType") == "instant"
                        and field.attrs.get("standard_name") == "unknown", "M029 GRIB temperature identity")
            field.attrs["standard_name"] = "air_temperature"
            data, time, lat, lon = hourly_assets._temperature_axes(decoded)
            y, x = indices
            _case_check(lat.values[y] == geo["latitude"] and lon.values[x] == geo["longitude"], "frozen cell")
            stored = encoded["t2m"].transpose(*data.dims)
            values, missing = hourly_assets._temperature_block(data, stored, hourly_assets._storage_bounds(stored),
                                                              (slice(None), y, x))
            _case_check(not missing.any(), "complete frozen cell")
            ticks = time.values.astype("datetime64[ns]").astype("int64")
            _case_check(len(ticks) == item["hourly_samples"] and ticks[0] == utc_ns(item["start_utc"])
                        and ticks[-1] == utc_ns(item["end_utc"]), "raw chunk UTC span")
            clock.extend(ticks.tolist())
            kelvin.extend(values.astype(np.float64).tolist())
            raw_ids.append(item["sha256"])
    if mapped:
        _case_check(clock and np.all(np.diff(clock) == 3_600_000_000_000), "regional hourly continuity")
    mapping = dict(mapping_id=mapping_id, physical_series_id=case["station"], reference_series_id=case["reference_id"],
                   status="mapped" if mapped else "unavailable", reason=None if mapped else geo["status"],
                   grid_latitude=geo.get("latitude"), grid_longitude=geo.get("longitude"), grid_index=indices,
                   coordinate_source_id=index["geography"]["sha256"], selection_policy="M029_frozen_geography",
                   raw_source_ids=raw_ids, source_grid_indices={key: indices for key in raw_ids})
    hourly = np.array(clock, dtype="datetime64[ns]").astype("datetime64[s]")
    extraction = dict(utc=[str(t) + "Z" for t in hourly], mapping_records={mapping_id: mapping},
                      era_raw_c={mapping_id: (np.asarray(kelvin) - 273.15).tolist()})
    return extraction, mapping


def _case_product(root, index, case, record, target_keys, ref_keys, observations, masks, permitted, folder):
    """Feed the authenticated saved fit and both native grids through the climate producer."""
    members = index["portable_export"]["members"]
    # v2 has two temporal conventions. An unavailable weather mapping uses its
    # native instant grid, and its original convention/status remain in the profile.
    convention = case["timestamp_convention"]
    temporal = "instant" if convention == "unavailable" else convention
    mapping_id = "v6-map-" + case["station"]
    common = dict(mapping_id=mapping_id, cadence_minutes=case["cadence_minutes"], timestamp_convention=temporal,
                  historical_timestamp_convention=convention)
    ref_id = case["reference_id"]
    catalogue_ref, = pq.read_table(root / index["catalogue"]["path"], filters=[("series_id", "=", ref_id)]).to_pylist()
    profiles = json.loads((root / members["reference_profiles.json"]["path"]).read_bytes())
    ref, = (r.copy() for r in profiles if r["reference_series_id"] == ref_id)
    binding = case["reference_temperature_array"]
    _case_check(ref["mapping_id"] == mapping_id and catalogue_ref["identity"] == case["station"]
                and ref["source_sha256"] == binding["sha256"]
                and ref["cadence_minutes"] == catalogue_ref["cadence_minutes"]
                and ref["timestamp_convention"] == catalogue_ref["era_convention"]
                and ref["mapping_status"] == catalogue_ref["era_status"] == case["geography"]["status"]
                and ref["fit_support"] == record["fit_support"] and ref["required_timestamp_count"] == len(ref_keys)
                and (ref["support_start_utc"], ref["support_end_utc"]) == (binding["start_utc"], binding["end_utc"]),
                "portable reference profile")
    ref["required_utc_ns"] = ref_keys.tolist()
    ref["historical_timestamp_convention"] = ref["timestamp_convention"]
    if ref["timestamp_convention"] == "unavailable":
        ref["timestamp_convention"] = "instant"
    target = dict(common, target_series_id=case["target_id"], dataset=case["family"], variable=case["variable"],
                  physical_series_id=case["station"], calibration_id=record["calibration_id"], fit_action="reuse",
                  selected_kind=case["selected_kind"], reference_series_id=ref["reference_series_id"],
                  reference_mapping_id=mapping_id, required_utc_ns=target_keys.tolist(), required_timestamp_count=len(target_keys),
                  model_support_start_utc=case["target_array"]["start_utc"], model_support_end_utc=case["target_array"]["end_utc"])
    recipe_sha = _json_sha256({case["target_id"]: {k: target[k] for k in RECIPE_FIELDS}})
    context = dict(id=case["application_result"]["sha256"], kind="replay", recipe_sha256=recipe_sha,
                   reference_snapshot_sha256=record["reference_snapshot_sha256"], exclusions_sha256=record["exclusions_sha256"])
    request = dict(context=context, target_profiles=[target], reference_profiles=[ref])
    engine = dict(id=ENGINE_ID, source_sha256=ENGINE_SHA256)
    _case_check(ENGINE_SHA256 == index["software"]["shared_helper"]["sha256"], "replay engine")
    # M034 marks the unmapped station unavailable. Its original M029 recipe was
    # raw; apply that recipe to the missing climate input and retain both facts.
    admitted = dict(record, profile_binding=profile_binding(target, request), mode="saved_application")
    saved = json.dumps(dict(schema="ecofill.climate_calibrations/1", context_kind="application",
                            correction_engine=engine, records=[admitted]), sort_keys=True).encode()
    support_member = record["fit_support"]["member"]
    support_bytes = (root / members[support_member]["path"]).read_bytes()
    extracted, mapping = _frozen_cell(root, index, case, mapping_id)
    identities = [dict(id=role, role=role, sha256=value) for role, value in (
        ("recipe", recipe_sha), ("exclusions", context["exclusions_sha256"]),
        ("reference_snapshot", context["reference_snapshot_sha256"]), ("saved_application", hashlib.sha256(saved).hexdigest()),
        ("application_result", case["application_result"]["sha256"]), ("preflight_support", case["support"]["sha256"]),
        ("target_array", case["target_array"]["sha256"]), ("reference_array", case["reference_temperature_array"]["sha256"]),
        ("accepted_manifest", index["accepted_manifest"]["sha256"]))]
    identities.extend(dict(id=sha, role="hourly_era", sha256=sha) for sha in mapping["raw_source_ids"])
    identities.append(dict(id=mapping["coordinate_source_id"], role="coordinates", sha256=mapping["coordinate_source_id"]))
    identities.append(dict(id="fit-support", role="saved_support", path=support_member, sha256=members[support_member]["sha256"]))
    request["source_identities"] = identities
    aligned = align_grids(request, {"frozen": extracted}, {mapping_id: "frozen"})
    corrected = correct_grids(request, aligned, saved=saved, saved_support={support_member: support_bytes})
    tables = []
    for kind, rows, obs, excluded in (("target", corrected["predictors"], observations[0], masks[0]),
                                      ("reference", aligned["reference_rows"], observations[1], masks[1])):
        table = as_table(rows, kind).append_column("truth_mask", obs["truth"]).append_column("source_present", obs["present"])
        table = table.append_column("application_excluded", pa.array(excluded))
        if kind == "reference":
            table = table.append_column("fit_support", pa.array(permitted))
        tables.append(table)
    producer = _producer()
    producer["source_files"]["lib/ecofill_replay.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    producer["source_sha256"] = _json_sha256(producer["source_files"])
    manifest = dict(schema="ecofill.climate_predictors/2", contract_sha256=CONTRACT_SHA256, producer=producer,
                    correction_engine=engine, request_sha256=_json_sha256(request), **request)
    product_id = _json_sha256([manifest, corrected["correction_id"], mapping])
    validation = dict(schema="ecofill.climate_validation/1", context_id=context["id"], product_id=product_id,
                      checks=[], limitations=["Independent historical corrected-E and completed-T vectors unavailable."])
    write_product(folder, manifest=dict(manifest, product_id=product_id), predictors=tables[0], reference_era=tables[1],
                  mappings=dict(schema="ecofill.climate_mappings/1", records=[mapping]),
                  calibrations=corrected["calibrations"], validation=validation, support=corrected["support"])
    return mapping


def _replay_case(root, index, case, scratch_root):
    """Compare reopened v2 tables with one authenticated index case and return only aggregates."""
    target, target_keys = _prepared_series(root, case["target_array"], case["target_id"])
    ref, ref_keys = _prepared_series(root, case["reference_temperature_array"], case["reference_id"])
    original = json.loads((root / case["application_result"]["path"]).read_bytes())["calibration"]
    _case_check(original == case["calibration"] and original["chosen"] == case["applied_kind"], "original final fit")
    record, permitted, excluded = _case_support(root, case, index["portable_export"]["members"], original, ref, ref_keys)
    application = json.loads((root / case["support"]["path"]).read_bytes())["application"]
    target_excluded = np.zeros(len(target), dtype=bool)
    _case_check(hashlib.sha256(np.packbits(target_excluded).tobytes()).hexdigest() == application["target_mask_sha256"],
                "all-false target exclusions")
    folder = scratch_root / "exchange"
    mapping = _case_product(root, index, case, record, target_keys, ref_keys, (target, ref),
                            (target_excluded, excluded), permitted, folder)
    exported = pq.ParquetFile(folder / "predictors.parquet").read()
    exported_ref = pq.ParquetFile(folder / "reference_era.parquet").read()
    saved_mapping, = _json_file(folder / "station_mapping.json")["records"]
    checks = {"frozen_mapping": saved_mapping == mapping}
    for kind, table, historical, keys, id_field, series_id in (
        ("target", exported, target, target_keys, "target_series_id", case["target_id"]),
        ("reference", exported_ref, ref, ref_keys, "reference_series_id", case["reference_id"])):
        checks[kind + "_utc"] = np.array_equal(_native_keys(table, "timestamp_utc"), keys)
        checks[kind + "_identity"] = (set(table[id_field].to_pylist()) == {series_id}
                                      and set(table["mapping_id"].to_pylist()) == {mapping["mapping_id"]})
        checks[kind + "_availability"] = np.array_equal(table["availability"].to_numpy(),
            np.where(np.isfinite(historical["era_raw"].to_numpy()), "available", "mapping_unavailable"))
        for field, name in (("truth", "truth_mask"), ("present", "source_present")):
            checks[kind + "_" + field] = np.array_equal(table[name].to_numpy(), historical[field].to_numpy())
    checks["support_mask"] = np.array_equal(exported_ref["fit_support"].to_numpy(), permitted)
    checks["reference_exclusion_mask"] = np.array_equal(exported_ref["application_excluded"].to_numpy(), excluded)
    checks["target_exclusion_mask"] = np.array_equal(exported["application_excluded"].to_numpy(), target_excluded)
    calibration, = json.loads((folder / "calibration.json").read_bytes())["records"]
    checks["calibration"] = (set(exported["calibration_id"].to_pylist()) == {record["calibration_id"]}
                             and calibration["mode"] == "saved_application"
                             and all(calibration.get(k) == record[k] for k in
                                     ("selected_kind", "effective_kind", "fit_support", "coef", "reference_series_id",
                                      "exclusions_sha256", "reference_snapshot_sha256", "selection_evidence", "fallback_reason")))
    expected_e = _reconstructed_e(target_keys, target["era_raw"].to_numpy(), original["fits"][original["chosen"]])
    comparisons = dict(target_raw=_compare_temperatures(exported["era_raw_c"].to_numpy(), target["era_raw"].to_numpy()),
                       reference_raw=_compare_temperatures(exported_ref["era_raw_c"].to_numpy(), ref["era_raw"].to_numpy()),
                       reconstructed_e=_compare_temperatures(exported["E_c"].to_numpy(), expected_e))
    if "alignment_endpoint" in case:
        endpoint = case["alignment_endpoint"]
        keys = [utc_ns(t) for t in endpoint["target_times_utc"]]
        _case_check(np.array_equal(target_keys[-2:], keys), "named month boundary and native endpoint")
        comparisons["record_endpoint"] = _compare_temperatures(exported["era_raw_c"].to_numpy()[-2:], endpoint["saved_aligned_era_c"])
    return dict(label=case["label"], selected=record["selected_kind"], effective=original["chosen"],
                target_truth=int(target["truth"].to_numpy().sum()), reference_truth=int(ref["truth"].to_numpy().sum()),
                target_present=int(target["present"].to_numpy().sum()), reference_present=int(ref["present"].to_numpy().sum()),
                fit_support_rows=int(permitted.sum()), exclusion_rows=int(excluded.sum()), mapping=mapping["status"],
                exact_checks=checks, comparisons=comparisons,
                passed=all(checks.values()) and all(x["passed"] for x in comparisons.values()))


def historical_receipt(root, scratch):
    """Run a bounded read-only historical replay, returning only aggregate evidence."""
    root, scratch = Path(root).resolve(strict=True), Path(scratch).resolve(strict=True)
    if not scratch.is_dir() or scratch.is_relative_to(root):
        raise ValueError("a private scratch directory outside the archive is required")
    index, population = authenticate_archive(root)
    cases = []
    for case in index["cases"]:
        with tempfile.TemporaryDirectory(dir=scratch, prefix="m029-") as directory:
            cases.append(_replay_case(root, index, case, Path(directory)))
    return dict(schema="ecofill.m029_replay_receipt/1", rtol=0, atol_c=REPLAY_ATOL_C,
                population=population, cases=cases, passed=all(case["passed"] for case in cases))
