"""Bind the real RF recipe and reference file, including the reader's dense native fit positions."""

import json
import shutil
import struct
import subprocess
import sys
from copy import deepcopy
from datetime import date, datetime, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lib.ecofill_v2.correction import correct_grids
from lib.ecofill_v2.profiles import admit_request, ecofill_recipes, utc_ns
from lib.ecofill_v2.rf_inputs import reference_observations
from .test_v2_correction import EPOCH, HOUR, REF_ID, aligned_rows, encoded, iso, request_config, sha


def parquet(table):
    dest = pa.BufferOutputStream()
    pq.write_table(table, dest)
    return dest.getvalue().to_pybytes()


def reference_table(masked_value=1000.0):
    # Out-of-order input, a delivery-only half hour, and no row at native position 3.
    stamps = [EPOCH + i * HOUR // 2 for i in (8, 1, 2, 4, 0)]
    return pa.table({
        "target_series_id": [REF_ID] * 5,
        "reference_series_id": [REF_ID] * 5,
        "timestamp_utc": pa.array(stamps, type=pa.timestamp("ns", tz="UTC")),
        "value": [22.0, None, 21.0, masked_value, masked_value],
        "source_present": [True, False, True, True, False],
        "truth_mask": [True, False, True, True, False],
        "fit_support": [True, False, True, False, False],
    })


def rf_documents(ref_data):
    fit = tuple(EPOCH + i * HOUR for i in range(5))
    request = request_config(query=fit, fit=fit)
    target, = request["target_profiles"]
    target.update(target_series_id=REF_ID, mapping_id=target["reference_mapping_id"], cadence_minutes=60)
    recipe = {key: target[key] for key in ("dataset", "variable", "physical_series_id", "cadence_minutes",
                                           "timestamp_convention", "reference_series_id", "mapping_id", "calibration_id")}
    recipe.update(aliases=[], panels={"B": ["E"]}, donors={"E": "era"}, routes={},
                  saved_correction={"selected_kind": "constant"})
    full = {"schema": "ecofill.v6_recipes/1", "targets": {REF_ID: recipe}}
    excl = encoded([{"reference_series_id": REF_ID, "timestamp_utc": iso(EPOCH + 2 * HOUR)}])
    request["context"].update(recipe_sha256=sha(encoded(full)), reference_snapshot_sha256=sha(ref_data),
                              exclusions_sha256=sha(excl))
    request["source_identities"] = [
        {"id": role, "role": role, "sha256": sha(value)}
        for role, value in (("reference_snapshot", ref_data), ("target_observations", ref_data), ("exclusions", excl))
    ]
    return request, full, excl


def admitted(tmp_path, request, recipe):
    config = tmp_path / "request.json"
    config.write_bytes(encoded(request))
    ctx = request["context"]
    return admit_request(config, request_sha256=sha(config.read_bytes()), context_id=ctx["id"], kind=ctx["kind"],
                         recipe_sha256=ctx["recipe_sha256"], ecofill_recipe_bytes=encoded(recipe))


def apply_case(tmp_path, request, recipes, parquet_bytes, exclusions):
    req = admitted(tmp_path, request, recipes)
    keys = req["reference_profiles"][0]["required_utc_ns"]
    aligned = aligned_rows(req, dict.fromkeys(keys, 20.0))
    return correct_grids(req, aligned, observations=parquet_bytes, exclusions=exclusions, ecofill_recipes=recipes,
                         target_observations=parquet_bytes)


@pytest.mark.parametrize("masked_value", [-9000., 9999.])
def test_joint_support_uses_permitted_originals_and_dense_reference_positions(tmp_path, masked_value):
    data = parquet(reference_table(masked_value))
    req, recipe, excl = rf_documents(data)
    result = apply_case(tmp_path, req, recipe, data, excl)
    record, = result["calibrations"]["records"]
    assert record["coef"] == [1.5]
    assert record["selection_evidence"] == req["target_profiles"][0]["selection_evidence"]
    assert record["reference_snapshot_sha256"] == sha(data)
    assert record["exclusions_sha256"] == sha(excl)
    keys = [EPOCH + HOUR, EPOCH + 4 * HOUR]
    payload = encoded(keys)
    support = record["fit_support"]
    assert support["n"] == 2
    assert support["utc_ns"] == keys
    assert support["rows_sha256"] == sha(b"int64(2,)" + struct.pack("<qq", 1, 4))
    assert support["utc_rows_sha256"] == sha(payload)
    assert result["support"][support["member"]] == payload
    assert {row["E_c"] for row in result["predictors"]} == {21.5}


@pytest.mark.parametrize(("field", "changed"), [
    ("reference_series_id", "another-site"), ("physical_series_id", "other"),
    ("dataset", "replacement"), ("cadence_minutes", 30), ("timestamp_convention", "left_mean"),
    ("variable", "different"), ("mapping_id", "other-grid"), ("target_series_id", "unrelated"),
    ("saved_correction", {"selected_kind": "seasonal"}), ("selected_kind", "seasonal"),
])
def test_rehashed_rf_recipe_must_match_requested_target(tmp_path, field, changed):
    req, recipe, _ = rf_documents(parquet(reference_table()))
    recipe["targets"][REF_ID][field] = changed
    req["context"]["recipe_sha256"] = sha(encoded(recipe))
    with pytest.raises(ValueError, match="differs"):
        admitted(tmp_path, req, recipe)


def test_full_file_bytes_are_authenticated_even_if_json_equivalent():
    data = parquet(reference_table())
    req, recipe, _ = rf_documents(data)
    with pytest.raises(ValueError, match="bytes differ"):
        ecofill_recipes(encoded(recipe) + b"\n", req)
    with pytest.raises(ValueError, match="bytes differ"):
        reference_observations(data, sha(data + b"\n"))


@pytest.mark.parametrize(("field", "array", "error"), [
    ("timestamp_utc", pa.array([EPOCH] * 5, type=pa.timestamp("ns", tz="UTC")), "duplicate"),
    ("timestamp_utc", pa.array(range(5), type=pa.timestamp("s")), "UTC"),
    ("source_present", pa.array([False] * 5), "inconsistent"),
    ("truth_mask", pa.array([False] * 5), "inconsistent"),
    ("fit_support", pa.array([True, None, True, False, False]), "nonnull booleans"),
    ("value", pa.array([float("inf")] * 5), "finite Celsius"),
])
def test_external_reference_schema_and_masks(field, array, error):
    table = reference_table()
    data = parquet(table.set_column(table.schema.get_field_index(field), field, array))
    with pytest.raises(ValueError, match=error):
        reference_observations(data, sha(data))


def test_self_fit_exclusions_must_be_reconstructible_from_pinned_reference(tmp_path):
    table = reference_table()
    # Permit the explicitly excluded point. Climate would exclude it while the RF reader would include it.
    table = table.set_column(table.schema.get_field_index("fit_support"), "fit_support",
                             pa.array([True, False, True, True, False]))
    data = parquet(table)
    req, recipe, excl = rf_documents(data)
    with pytest.raises(ValueError, match="fit_support disagrees"):
        apply_case(tmp_path, req, recipe, data, excl)
    # With a distinct reference, ecofill does not downdate this fit for target holdouts.
    other = deepcopy(recipe)
    other["targets"]["unrelated"] = other["targets"].pop(REF_ID)
    req["target_profiles"][0]["target_series_id"] = "unrelated"
    req["context"]["recipe_sha256"] = sha(encoded(other))
    result = apply_case(tmp_path, req, other, data, excl)
    assert result["calibrations"]["records"][0]["fit_support"]["n"] == 2


def test_target_key_can_be_selected_explicitly():
    table = reference_table().set_column(0, "target_series_id", pa.array(["observed"] * 5))
    data = parquet(table)
    assert set(reference_observations(data, sha(data))) == {REF_ID}
    assert set(reference_observations(data, sha(data), key="target_series_id")) == {"observed"}


def test_off_phase_reference_and_wrong_self_mapping_are_rejected(tmp_path):
    table = reference_table()
    stamps = table["timestamp_utc"].cast(pa.int64()).to_pylist()
    stamps[1] += 1
    table = table.set_column(table.schema.get_field_index("timestamp_utc"), "timestamp_utc",
                             pa.array(stamps, type=pa.timestamp("ns", tz="UTC")))
    data = parquet(table)
    req, recipe, excl = rf_documents(data)
    with pytest.raises(ValueError, match="native or half-hour delivery grid"):
        apply_case(tmp_path, req, recipe, data, excl)
    data = parquet(reference_table())
    req, recipe, excl = rf_documents(data)
    req["target_profiles"][0]["mapping_id"] = "elsewhere"
    recipe["targets"][REF_ID]["mapping_id"] = "elsewhere"
    req["context"]["recipe_sha256"] = sha(encoded(recipe))
    with pytest.raises(ValueError, match="requires a shared mapping"):
        apply_case(tmp_path, req, recipe, data, excl)


def test_joint_saved_fit_authenticates_support_and_recipe_coefficients(tmp_path):
    data = parquet(reference_table())
    req, recipe, excl = rf_documents(data)
    first = apply_case(tmp_path, req, recipe, data, excl)
    saved = encoded(first["calibrations"])
    req["source_identities"].append({"id": "prior", "role": "saved_application", "sha256": sha(saved)})
    req["target_profiles"][0]["fit_action"] = "reuse"
    frozen = recipe["targets"][REF_ID]["saved_correction"]
    frozen.update(effective_kind="constant", coef=[1.5])
    req["context"].update(recipe_sha256=sha(encoded(recipe)), kind="replay")
    request = admitted(tmp_path, req, recipe)
    aligned = aligned_rows(request, dict.fromkeys(request["reference_profiles"][0]["required_utc_ns"], 20.))
    def replay(document):
        return correct_grids(request, aligned, observations=data, exclusions=excl, saved=saved,
                             ecofill_recipes=document, target_observations=data)
    result = replay(recipe)
    actual, = result["calibrations"]["records"]
    assert actual["mode"] == "saved_application"
    assert actual["coef"] == [1.5]
    assert result["support"] == first["support"]
    frozen["coef"] = [900.]
    req["context"]["recipe_sha256"] = sha(encoded(recipe))
    request = admitted(tmp_path, req, recipe)
    with pytest.raises(ValueError, match="differs from frozen ecofill recipe"):
        replay(recipe)


@pytest.fixture
def writer_bundle(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "04_delivery/joint_rf"))
    import prepare_example
    import prepare_station

    # Generate only the pinned inputs. Each test invokes script 10 directly.
    monkeypatch.setattr(prepare_station, "prepare_application", lambda *args, **kwargs: {})
    folder = tmp_path / "inputs"
    prepare_example.prepare_fixture(folder, date(2025, 1, 1), 192)
    return folder


def direct_writer(folder, output, *, target_file="observations.parquet", full_recipe=True, error=None):
    request_path = folder / "request.json"
    ctx = json.loads(request_path.read_bytes())["context"]
    cli = Path(__file__).resolve().parents[1] / "scripts/10_prepare_ecofill_predictors.py"
    argv = [sys.executable, "-B", cli, "run-v2", "--config", request_path, "--inputs", folder / "inputs.json",
            "--output", output, "--context-id", ctx["id"], "--kind", ctx["kind"],
            "--request-sha256", sha(request_path.read_bytes()), "--recipe-sha256", ctx["recipe_sha256"]]
    if full_recipe:
        argv.extend(("--ecofill-recipes", folder / "recipes.json"))
    if target_file is not None:
        argv.extend(("--ecofill-target-observations", folder / target_file))
    result = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    if error is None:
        assert result.returncode == 0, result.stderr
        assert sha((output / "manifest.json").read_bytes()) == json.loads(result.stdout)["manifest_sha256"]
    else:
        assert result.returncode == 2, result.stderr
        assert error in result.stderr
        assert not output.exists()


def rename_observed_target(folder, req, full, aliases):
    sid, = full["targets"]
    new_id = "thermometer-target"
    rec = full["targets"].pop(sid)
    full["targets"][new_id] = dict(rec, target_series_id=new_id, aliases=aliases)
    req["target_profiles"][0]["target_series_id"] = new_id
    target_path = folder / "observations.parquet"
    targets = pq.ParquetFile(target_path).read()
    targets = targets.set_column(targets.schema.get_field_index("target_series_id"), "target_series_id",
                                 pa.array([new_id] * len(targets)))
    target_path.write_bytes(parquet(targets))
    pin, = (p for p in req["source_identities"] if p["role"] == "target_observations")
    pin["sha256"] = sha(target_path.read_bytes())


@pytest.mark.parametrize("case", ["self", "alias", "shared_file", "missing_pin", "missing_file", "wrong_hash", "selection"])
def test_direct_writer_enforces_target_authority_and_full_recipe(writer_bundle, case):
    folder = writer_bundle
    req = json.loads((folder / "request.json").read_bytes())
    full = json.loads((folder / "recipes.json").read_bytes())
    sid, = full["targets"]
    pins = {row["role"]: row for row in req["source_identities"]}
    target_file = "observations.parquet"
    if case in ("self", "alias", "shared_file"):
        if case == "alias":
            # Bind the target file under a distinct target ID, with its reference declared as its alias.
            rename_observed_target(folder, req, full, [sid])
        refs_path = folder / "references.parquet"
        refs = pq.ParquetFile(refs_path).read()
        rows = refs.to_pylist()
        hidden = next(row for row in rows if row["value"] is None)
        hidden.update(value=42., truth_mask=True, source_present=True, fit_support=True)
        table = pa.Table.from_pylist(rows, schema=refs.schema)
        if case == "shared_file":
            # The caller binds identical bytes in both roles. The two ID columns
            # disagree about ownership of the concealed target's reference row.
            target_ids = ["other-sensor" if row is hidden else sid for row in rows]
            table = table.append_column("target_series_id", pa.array(target_ids))
            target_file = refs_path.name
        refs_path.write_bytes(parquet(table))
        digest = sha(refs_path.read_bytes())
        req["context"]["reference_snapshot_sha256"] = pins["reference_snapshot"]["sha256"] = digest
        if case == "shared_file":
            pins["target_observations"]["sha256"] = digest
        error = "Self-reference fit rows differ"
    elif case == "selection":
        full["targets"][sid]["selected_kind"] = "seasonal"
        error = "correction selection differs"
    elif case == "wrong_hash":
        pins["target_observations"]["sha256"] = "9" * 64
        error = "Target observation bytes differ"
    else:
        if case == "missing_pin":
            req["source_identities"].remove(pins["target_observations"])
        else:
            target_file = None
        error = "target_observations pin"
    (folder / "recipes.json").write_bytes(encoded(full))
    req["context"]["recipe_sha256"] = sha(encoded(full))
    (folder / "request.json").write_bytes(encoded(req))
    direct_writer(folder, folder / "out", target_file=target_file, error=error)


@pytest.mark.parametrize("changed", ["utc_and_member", "member_only", "period_without_inline"])
def test_direct_writer_rejects_rehashed_saved_ancestry(writer_bundle, changed):
    folder = writer_bundle
    prior = folder / "application"
    direct_writer(folder, prior)
    req = json.loads((folder / "request.json").read_bytes())
    full = json.loads((folder / "recipes.json").read_bytes())
    inputs = json.loads((folder / "inputs.json").read_bytes())
    cal = json.loads((prior / "calibration.json").read_bytes())
    record, = cal["records"]
    support = record["fit_support"]
    member = support["member"]
    keys = list(support["utc_ns"])
    # Replace an interior eligible key with the explicitly excluded hour at index 8.
    keys[8] = keys[7] + HOUR
    assert keys[8] not in support["utc_ns"]
    if changed == "utc_and_member":
        support["utc_ns"] = keys
    elif changed == "period_without_inline":
        support.pop("utc_ns")
        support["start_utc"] = iso(keys[1])
        keys = json.loads((prior / member).read_bytes())
    payload = encoded(keys)
    support["utc_rows_sha256"] = sha(payload)
    (folder / "support.json").write_bytes(payload)
    (folder / "saved.json").write_bytes(encoded(cal))
    inputs.update(saved_application="saved.json", saved_support={member: "support.json"})
    (folder / "inputs.json").write_bytes(encoded(inputs))
    req["source_identities"].extend([
        dict(id="saved-rf", role="saved_application", sha256=sha(encoded(cal))),
        dict(id="saved-rf-support", role="saved_support", path=member, sha256=sha(payload)),
    ])
    target, = req["target_profiles"]
    target["fit_action"] = "reuse"
    recipe = full["targets"][target["target_series_id"]]
    recipe.update(fit_action="reuse", saved_correction={key: record[key] for key in
                                                       ("selected_kind", "effective_kind", "coef")})
    (folder / "recipes.json").write_bytes(encoded(full))
    req["context"]["recipe_sha256"] = sha(encoded(full))
    (folder / "request.json").write_bytes(encoded(req))
    error = "saved UTC support member" if changed == "member_only" else "saved fit support differs"
    direct_writer(folder, folder / "reused", error=error)


def shift_half_hour(profile, span):
    def half_hour_later(stamp):
        return (datetime.fromisoformat(stamp) + timedelta(minutes=30)).isoformat().replace("+00:00", "Z")

    for purpose, keys in profile["timestamps"].items():
        profile["timestamps"][purpose] = [half_hour_later(key) for key in keys]
    for bound in ("start", "end"):
        field = f"{span}_{bound}_utc"
        profile[field] = half_hour_later(profile[field])


@pytest.mark.parametrize("role", ["target", "reference"])
def test_direct_writer_rejects_wrong_pinned_native_phase(writer_bundle, role):
    folder = writer_bundle
    req = json.loads((folder / "request.json").read_bytes())
    profile, = req[role + "_profiles"]
    span = "model_support" if role == "target" else "support"
    shift_half_hour(profile, span)
    (folder / "request.json").write_bytes(encoded(req))
    direct_writer(folder, folder / "wrong-phase", error=f"{span}_start_utc is off the ecofill recipe native_grid")


@pytest.mark.parametrize(("change", "relation", "origin"), [
    ("timestamp_convention", "self", "explicit"),
    ("cadence_minutes", "alias", "absent"),
    ("phase", "self", "absent"),
    ("phase", "alias", "empty"),
    ("matching", "self", "empty"),
    ("independent", "other", "explicit"),
])
def test_direct_writer_fitted_reference_clock(writer_bundle, change, relation, origin):
    folder = writer_bundle
    req = json.loads((folder / "request.json").read_bytes())
    full = json.loads((folder / "recipes.json").read_bytes())
    sid, = full["targets"]
    if relation != "self":
        rename_observed_target(folder, req, full, [sid] if relation == "alias" else [])
    rec, = full["targets"].values()
    if origin == "absent":
        del rec["native_grid"]
    elif origin == "empty":
        rec["native_grid"] = {}
    ref, = req["reference_profiles"]
    if change in ("timestamp_convention", "independent"):
        ref["timestamp_convention"] = "left_mean"
    if change in ("cadence_minutes", "independent"):
        ref["cadence_minutes"] = 30
    if change == "phase":
        shift_half_hour(ref, "support")
    recipe_data = encoded(full)
    (folder / "recipes.json").write_bytes(recipe_data)
    pin, = (p for p in req["source_identities"] if p["role"] == "recipe")
    req["context"]["recipe_sha256"] = pin["sha256"] = sha(recipe_data)
    (folder / "request.json").write_bytes(encoded(req))
    dest = folder / "result"
    if change in ("matching", "independent"):
        direct_writer(folder, dest)
        published, = json.loads((dest / "manifest.json").read_bytes())["reference_profiles"]
        assert published["cadence_minutes"] == ref["cadence_minutes"]
        assert published["timestamp_convention"] == ref["timestamp_convention"]
    else:
        error = "target native start phase" if change == "phase" else f"fitted self-reference {change} differs"
        direct_writer(folder, dest, error=error)


def test_direct_writer_accepts_a_later_period_with_the_same_recipe_phase(writer_bundle):
    folder = writer_bundle
    req = json.loads((folder / "request.json").read_bytes())
    full = json.loads((folder / "recipes.json").read_bytes())
    record, = full["targets"].values()
    record["native_grid"]["start_utc"] = "2024-01-01T11:00:00Z"
    (folder / "recipes.json").write_bytes(encoded(full))
    recipe_pin = sha(encoded(full))
    req["context"]["recipe_sha256"] = recipe_pin
    for source in req["source_identities"]:
        if source["role"] == "recipe":
            source["sha256"] = recipe_pin
    (folder / "request.json").write_bytes(encoded(req))
    dest = folder / "new-period"
    direct_writer(folder, dest)
    target, = req["target_profiles"]
    keys = sorted({utc_ns(t) for group in target["timestamps"].values() for t in group})
    actual = pq.ParquetFile(dest / "predictors.parquet").read()
    assert sorted(actual["timestamp_utc"].cast(pa.int64()).to_pylist()) == keys
    assert actual["E_c"].null_count == 0


@pytest.mark.parametrize("grid", [None, [], {"start_utc": 0}, {"start_utc": "2025-02-31T12:00:00Z"}])
def test_rf_recipe_malformed_native_grid_is_diagnosed(tmp_path, grid):
    req, recipe, _ = rf_documents(parquet(reference_table()))
    recipe["targets"][REF_ID]["native_grid"] = grid
    req["context"]["recipe_sha256"] = sha(encoded(recipe))
    with pytest.raises(ValueError, match="ecofill native_grid"):
        admitted(tmp_path, req, recipe)


def test_legacy_writer_preserves_an_opaque_target_observation_pin(tmp_path):
    example = Path(__file__).resolve().parents[3] / "04_delivery/m007"
    req = json.loads((example / "application.request.json").read_bytes())
    source = {"id": "tower-archive", "role": "target_observations", "sha256": sha(b"external tower snapshot")}
    req["source_identities"].append(source)
    (tmp_path / "request.json").write_bytes(encoded(req))
    shutil.copyfile(example / "application.inputs.json", tmp_path / "inputs.json")
    shutil.copytree(example / "inputs", tmp_path / "inputs")
    dest = tmp_path / "legacy"
    direct_writer(tmp_path, dest, full_recipe=False, target_file=None)
    manifest = json.loads((dest / "manifest.json").read_bytes())
    assert source in manifest["source_identities"]
    assert manifest["context"] == req["context"]
    direct_writer(tmp_path, tmp_path / "unexpected-rf-file", full_recipe=False,
                  target_file="inputs/observations.json", error="requires --ecofill-recipes")
