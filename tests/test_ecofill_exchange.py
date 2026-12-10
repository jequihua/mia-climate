"""Verify the portable exchange using outputs from the hourly temperature helpers."""

import hashlib
import json
from datetime import UTC, datetime, timedelta

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import xarray as xr

from lib.ecofill_exchange import station_grid_id, validate_exchange, write_exchange
from lib.ecofill_temperature import _identity, correction_context, extract_hourly_temperature
from .test_ecofill_temperature import STATIONS, write_chunk


START = datetime(2025, 1, 1, tzinfo=UTC)


def at(hour):
    return START + timedelta(hours=hour)


@pytest.fixture
def inputs(tmp_path):
    path = write_chunk(tmp_path / "synthetic.nc", range(28),
                       [[273.15 + hour + offset for offset in range(4)] for hour in range(28)])
    extraction = extract_hourly_temperature([path], {
        "coast": STATIONS["coast"], "inland": dict(STATIONS["coast"], latitude=10.1, longitude=-69.9),
    })

    def build(scope="application", panel="C3", query=(24, 25, 26, 29), *,
              region_id="west", target_id="target", source=extraction, asset=path):
        replay = scope == "replay"
        # The canonical physical reference can occur only as an alias-map value.
        context = dict(target_id=target_id, reference_id="sensor",
                       scope="application" if replay else scope,
                       physical_sources={target_id: "tower", "coast": "sensor"},
                       parents={("coast", at(26)): [("sensor", at(24))]} if scope == "evaluation" else {},
                       confirmation=[], inner_block=[],
                       outer_block=[("sensor", at(24))] if scope == "evaluation" else [])
        timing = dict(cadence_minutes=60, convention="instant", replay=replay)
        bindings = dict(source_id=source["asset_version"],
                        grid_id=station_grid_id(source["mapping"], "coast"), alignment_id=_identity(timing))
        hourly = source["era_raw_c"]["coast"]
        fit = correction_context(**context, **bindings, policy="constant", timestamps=[at(0)],
                                 era_raw_c=hourly[:1], original_reference_c=[2],
                                 authenticated=[True], fit_rows=[True], choice_rows=[False],
                                 original_value_id="reference-table")
        reference = dict(source_id="reference-table", utc=list(map(at, [0, 2, 24, 26])),
                         values_c=[10, 14, 30, 38], kind=["supplied"] * 4, origin=["station"] * 4,
                         source_present=[True] * 4, authenticated=[True] * 4, permitted=[True] * 4)
        bundle = dict(region_id=region_id, station_id="coast", query_utc=list(map(at, query)), fit=fit, temporal=timing,
                      feature_inputs=dict(**context, panel=panel, reference=reference))
        return dict(scope=scope, regions={region_id: source},
                    targets=[bundle],
                    raw_assets={asset.name: asset}, code_id="synthetic-code", config_id="config-1",
                    availability=dict(acquired_utc="2025-01-03T00:00:00Z", retrospective=True,
                                      limitation="Synthetic archive ends at hour 27."),
                    replay_evidence=dict(evidence_id="synthetic-authenticated-fit",
                                         sources={region_id: source["asset_version"]},
                                         calibrations={target_id: fit["calibration_id"]}) if replay else None)

    return build


def test_portable_exchange_preserves_predictors_and_raw_bytes(tmp_path, inputs):
    kwargs = inputs()
    folder = tmp_path / "first"
    write_exchange(folder, **kwargs)
    moved = folder.rename(tmp_path / "moved")
    manifest = validate_exchange(moved, expected_scope="application")
    assert manifest["scope"] == "application"
    assert manifest["availability"] == kwargs["availability"]
    assert manifest["config_id"] == kwargs["config_id"]
    assert manifest["code_id"] == kwargs["code_id"]
    west = kwargs["regions"]["west"]
    assert manifest["source_id"] == _identity({"west": west["asset_version"]})
    assert manifest["regions"]["west"]["source_id"] == west["asset_version"]
    assert manifest["regions"]["west"]["raw_hashes"] == west["raw_hashes"]
    assert manifest["coverage"]["target"] == {
        "requested": ["2025-01-02T00:00:00Z", "2025-01-02T05:00:00Z"], "requested_count": 4,
        "actual": ["2025-01-02T00:00:00Z", "2025-01-02T02:00:00Z"], "actual_count": 3,
    }
    assert manifest["temporal"]["order"] == ["convert", "align", "correct_at_query_time"]
    assert manifest["targets"]["target"]["temporal"] == dict(cadence_minutes=60, convention="instant", replay=False)
    assert json.loads((moved / "calibration.json").read_text())["targets"]["target"] == kwargs["targets"][0]["fit"]
    assert json.loads((moved / "station_mapping.json").read_text()) == {"west": west["mapping"]}
    assert set(manifest["members"]) == {"README.md", "calibration.json", "station_mapping.json",
                                        "validation.json", "lineage.parquet", "predictors.parquet",
                                        "raw/synthetic.nc"}
    for name, binding in manifest["members"].items():
        payload = (moved / name).read_bytes()
        assert binding["sha256"] == "sha256:" + hashlib.sha256(payload).hexdigest()
        assert binding["size_bytes"] == len(payload)
    assert (moved / "raw/synthetic.nc").read_bytes() == kwargs["raw_assets"]["synthetic.nc"].read_bytes()

    table = pq.read_table(moved / "predictors.parquet")
    rows = table.to_pydict()
    assert table.schema.field("timestamp_utc").type.tz == "UTC"
    assert rows["timestamp_utc"] == list(map(at, [24, 25, 26, 29]))
    assert rows["target_series_id"] == ["target"] * 4
    assert rows["calibration_id"] == [kwargs["targets"][0]["fit"]["calibration_id"]] * 4
    assert rows["mapping_id"] == [west["mapping"]["mapping_version"]] * 4
    for feature, expected in {
        "era_raw_c": [24, 25, 26, None], "E_c": [26, 27, 28, None], "T_c": [30, 34, 38, None],
        "T_lag1h_c": [25, 30, 34, None], "T_lag24h_c": [10, 12, 14, 7],
    }.items():
        assert rows[feature] == expected
        assert manifest["units"][feature] == "degC"
    assert rows["T_origin"] == ["supplied", "LIN", "supplied", "unavailable"]
    assert rows["era_raw_c_cause"] == [None, None, None, "outside_hourly_range"]
    assert rows["T_c_cause"] == [None, None, None, "no_bracketing_reference"]
    lineage = {(r["timestamp_utc"], r["variable"]): r for r in pq.read_table(moved / "lineage.parquet").to_pylist()}
    assert len(lineage) == 12
    lag_lin = lineage[at(25), "T_lag24h_c"]
    assert lag_lin["origin"] == "LIN"
    assert lag_lin["source_utc"] == at(1)
    assert [p["utc"] for p in lag_lin["parents"]] == [at(0), at(2)]
    assert all(p["source_id"] == "reference-table" and p["authenticated"] is True for p in lag_lin["parents"])
    lag_era = lineage[at(24), "T_lag1h_c"]
    assert lag_era["source_utc"] == at(23)
    assert lag_era["parents"][0]["calibration_id"] == kwargs["targets"][0]["fit"]["calibration_id"]
    assert lineage[at(29), "T_c"]["era_cause"] == "outside_hourly_range"
    assert validate_exchange(moved, expected_scope="application",
                             expected_version=manifest["version_id"]) == manifest
    with pytest.raises(ValueError):
        validate_exchange(moved, expected_scope="application", expected_version="wrong-version")


@pytest.mark.parametrize("scope,wrong_scope", [
    ("application", "evaluation"), ("evaluation", "replay"), ("replay", "application"),
])
def test_distinct_scopes_with_optional_temperature_columns(tmp_path, inputs, scope, wrong_scope):
    folder = tmp_path / "export"
    kwargs = inputs(scope, panel="C1")
    write_exchange(folder, **kwargs)
    exclusions = {"target": kwargs["targets"][0]["fit"]["exclusions_id"]}
    manifest = validate_exchange(folder, expected_scope=scope, expected_exclusions=exclusions)
    assert manifest["scope"] == scope
    assert "lineage.parquet" not in manifest["members"]
    assert not (folder / "lineage.parquet").exists()
    assert set(pq.read_schema(folder / "predictors.parquet").names).isdisjoint(
        {"T_c", "T_lag1h_c", "T_lag24h_c"})
    with pytest.raises(ValueError):
        validate_exchange(folder, expected_scope=wrong_scope)
    with pytest.raises(ValueError):
        validate_exchange(folder, expected_scope=scope, expected_exclusions={"target": "other-block"})


@pytest.mark.parametrize("member", ["raw/synthetic.nc", "predictors.parquet", "lineage.parquet",
                                    "calibration.json", "README.md"])
def test_reopen_rejects_changed_member(tmp_path, inputs, member):
    folder = tmp_path / "export"
    write_exchange(folder, **inputs())
    with (folder / member).open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError):
        validate_exchange(folder, expected_scope="application")


@pytest.mark.parametrize("name", ["../outside.nc", "C:/outside.nc", r"..\outside.nc", "name.nc:other"])
def test_raw_names_must_be_portable_members(tmp_path, inputs, name):
    kwargs = inputs()
    kwargs["raw_assets"] = {name: kwargs["raw_assets"]["synthetic.nc"]}
    folder = tmp_path / "export"
    with pytest.raises(ValueError):
        write_exchange(folder, **kwargs)
    assert not (folder / "manifest.json").exists()
    assert not (tmp_path / "outside.nc").exists()


@pytest.mark.parametrize("defect", ["duplicate", "scope", "calibration", "raw_bytes", "station",
                                    "replay_evidence", "replay_fit", "replay_source"])
def test_invalid_product_cannot_publish_completion_manifest(tmp_path, inputs, defect):
    kwargs = inputs("replay" if defect.startswith("replay") else "application",
                    query=(24, 24) if defect == "duplicate" else (24, 25))
    if defect == "scope":
        kwargs["scope"] = "evaluation"
    elif defect == "calibration":
        kwargs["targets"][0]["fit"]["coefficients"] = [5.0]
    elif defect == "raw_bytes":
        kwargs["raw_assets"]["synthetic.nc"].write_bytes(b"replaced after extraction")
    elif defect == "replay_evidence":
        kwargs["replay_evidence"] = None
    elif defect == "replay_fit":
        kwargs["replay_evidence"]["calibrations"]["target"] = "different-calibration"
    elif defect == "replay_source":
        kwargs["replay_evidence"]["sources"]["west"] = "different-archive"
    elif defect == "station":
        extracted = kwargs["regions"]["west"]
        assert extracted["era_raw_c"]["coast"][0] != extracted["era_raw_c"]["inland"][0]
        kwargs["targets"][0]["station_id"] = "inland"
    folder = tmp_path / "export"
    with pytest.raises(ValueError):
        write_exchange(folder, **kwargs)
    assert not (folder / "manifest.json").exists()


@pytest.mark.parametrize("panel", ["C2", "C3"])
def test_reference_block_must_match_calibration_block(tmp_path, inputs, panel):
    kwargs = inputs("evaluation", panel)
    kwargs["targets"][0]["feature_inputs"]["outer_block"] = [("sensor", at(26))]
    folder = tmp_path / "export"
    with pytest.raises(ValueError, match="exclusion"):
        write_exchange(folder, **kwargs)
    assert not (folder / "manifest.json").exists()


def test_one_pass_block_and_parent_iterators_hide_supplied_descendants(tmp_path, inputs):
    kwargs = inputs("evaluation", panel="C2", query=(24, 26))
    features = kwargs["targets"][0]["feature_inputs"]
    features["outer_block"] = iter(features["outer_block"])
    features["parents"] = {child: iter(parents) for child, parents in features["parents"].items()}
    folder = tmp_path / "export"
    write_exchange(folder, **kwargs)
    validate_exchange(folder, expected_scope="evaluation")
    rows = pq.read_table(folder / "predictors.parquet").to_pydict()
    assert rows["T_c"] == [None, None]
    assert rows["T_origin"] == ["unavailable", "unavailable"]
    assert rows["T_c_cause"] == ["excluded_reference", "excluded_reference"]


def test_two_geographic_grids_share_one_version(tmp_path, inputs):
    west = inputs(panel="C1", query=(1,))
    east_grid = write_chunk(tmp_path / "before-shift.nc", [0, 1, 2],
                            [[280.15 + 2 * h] * 4 for h in range(3)])
    east_file = tmp_path / "east.nc"
    with xr.open_dataset(east_grid) as ds:
        shifted = ds.assign_coords(east=ds.east + 4)
        shifted.east.attrs = ds.east.attrs
        shifted.to_netcdf(east_file, engine="h5netcdf")
    extraction = extract_hourly_temperature([east_file], {"coast": dict(STATIONS["coast"], longitude=-66)})
    east = inputs(panel="C1", query=(1,), region_id="east", target_id="target-east",
                  source=extraction, asset=east_file)
    for key in ("regions", "raw_assets"):
        west[key].update(east[key])
    west["targets"].extend(east["targets"])
    folder = tmp_path / "export"
    write_exchange(folder, **west)
    manifest = validate_exchange(folder, expected_scope="application")
    mappings = json.loads((folder / "station_mapping.json").read_text())
    assert mappings["west"]["stations"]["coast"]["cell"] == [10, -70]
    assert mappings["east"]["stations"]["coast"]["cell"] == [10, -66]
    for region_id, target in [("west", "target"), ("east", "target-east")]:
        ctx = manifest["targets"][target]
        assert ctx["region_id"] == region_id
        assert ctx["mapping_id"] == mappings[region_id]["mapping_version"]
        assert manifest["regions"][region_id]["raw_hashes"] == west["regions"][region_id]["raw_hashes"]
    rows = {r["target_series_id"]: r for r in pq.read_table(folder / "predictors.parquet").to_pylist()}
    assert rows["target"]["era_raw_c"] == 1
    assert rows["target"]["E_c"] == 3
    assert rows["target-east"]["era_raw_c"] == 9
    assert rows["target-east"]["E_c"] == 4


@pytest.mark.parametrize("scope,replace_evidence", [("application", False), ("replay", False), ("replay", True)])
def test_bind_original_fit_to_operational_append_only(tmp_path, inputs, scope, replace_evidence):
    kwargs = inputs(scope, panel="C1", query=(28,))
    initial = kwargs["regions"]["west"]
    original_fit = kwargs["targets"][0]["fit"]
    extra = write_chunk(tmp_path / "append.nc", [28, 29], [[305.15] * 4, [306.15] * 4])
    kwargs["raw_assets"][extra.name] = extra
    extension = extract_hourly_temperature(kwargs["raw_assets"].values(), frozen_mapping=initial["mapping"])
    kwargs["regions"]["west"] = extension
    assert initial["asset_version"] != extension["asset_version"]
    folder = tmp_path / "export"
    if scope == "replay":
        if replace_evidence:
            kwargs["replay_evidence"]["sources"]["west"] = extension["asset_version"]
        with pytest.raises(ValueError):
            write_exchange(folder, **kwargs)
        assert not (folder / "manifest.json").exists()
    else:
        write_exchange(folder, **kwargs)
        manifest = validate_exchange(folder, expected_scope="application")
        assert manifest["regions"]["west"]["source_id"] == extension["asset_version"]
        assert manifest["targets"]["target"]["calibration_id"] == original_fit["calibration_id"]
        assert original_fit["source_id"] == initial["asset_version"]
        assert pq.read_table(folder / "predictors.parquet")["E_c"].to_pylist() == [34]


@pytest.mark.parametrize("defect", ["traversal", "lag_instant", "lin_parent"])
def test_reader_rejects_invalid_structure_even_with_matching_hashes(tmp_path, inputs, defect):
    folder = tmp_path / "export"
    write_exchange(folder, **inputs())
    path = folder / "manifest.json"
    manifest = json.loads(path.read_text())
    if defect == "traversal":
        manifest["members"]["../synthetic.nc"] = manifest["members"].pop("raw/synthetic.nc")
    else:
        lineage_path = folder / "lineage.parquet"
        table = pq.read_table(lineage_path)
        rows = table.to_pylist()
        entry = next(r for r in rows if r["variable"] == "T_lag24h_c" and r["origin"] == "LIN")
        if defect == "lag_instant":
            entry["source_utc"] = entry["timestamp_utc"]
        else:
            entry["parents"].pop()
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), lineage_path)
        payload = lineage_path.read_bytes()
        manifest["members"]["lineage.parquet"] = dict(sha256="sha256:" + hashlib.sha256(payload).hexdigest(),
                                                       size_bytes=len(payload))
    del manifest["version_id"]
    manifest["version_id"] = _identity(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="unsafe|member|timestamp|parent"):
        validate_exchange(folder, expected_scope="application")


@pytest.mark.parametrize("panel,variable", [
    ("C2", "T_c"), ("C3", "T_c"), ("C3", "T_lag1h_c"), ("C3", "T_lag24h_c"),
])
def test_era_lineage_requires_panel_permission_and_exact_source_value(tmp_path, inputs, panel, variable):
    kwargs = inputs(panel=panel, query=(24.5,))
    if panel == "C3":
        kwargs["targets"][0]["feature_inputs"]["reference"] = None
    folder = tmp_path / "export"
    write_exchange(folder, **kwargs)
    manifest = validate_exchange(folder, expected_scope="application")
    predictors = pq.read_table(folder / "predictors.parquet")
    rows = predictors.to_pylist()
    row, = rows
    lineage = pq.read_table(folder / "lineage.parquet")
    entries = lineage.to_pylist()
    entry = next(r for r in entries if r["variable"] == variable)
    changed = {"predictors.parquet": (rows, predictors.schema)}
    if panel == "C2":
        assert row["E_c"] is None
        assert entry["origin"] == "LIN"
        # A numerically correct ERA fallback is still forbidden by C2.
        row["T_c"] = 26.5
        row["T_origin"] = entry["origin"] = "ERA"
        entry["parents"] = [dict(utc=at(24.5), calibration_id=row["calibration_id"])]
        changed["lineage.parquet"] = (entries, lineage.schema)
    else:
        source_hour = {"T_c": 24.5, "T_lag1h_c": 23.5, "T_lag24h_c": 0.5}[variable]
        assert entry["origin"] == "ERA"
        assert entry["source_utc"] == at(source_hour)
        assert row[variable] == source_hour + 2
        row[variable] += 5
    for member, (records, schema) in changed.items():
        path = folder / member
        pq.write_table(pa.Table.from_pylist(records, schema=schema), path)
        payload = path.read_bytes()
        manifest["members"][member] = dict(sha256="sha256:" + hashlib.sha256(payload).hexdigest(),
                                          size_bytes=len(payload))
    del manifest["version_id"]
    manifest["version_id"] = _identity(manifest)
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        validate_exchange(folder, expected_scope="application")
