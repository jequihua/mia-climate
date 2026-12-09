"""Prepare an hourly, single-station RF application from local weather and original observations."""

import argparse
import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path

from prepare_application import file_hash, prepare_application
from lib.acquisition import resolve_target_path
from lib.ecofill_v2.profiles import CONTRACT_SHA256, identifier, read_json, utc_ns
from lib.ecofill_v2.rf_inputs import reference_observations


HOUR_NS = 3_600_000_000_000


def stamp_text(ns):
    return datetime.fromtimestamp(ns // 1_000_000_000, tz=UTC).isoformat().replace("+00:00", "Z")


def native_grid(rows, origin):
    step = HOUR_NS
    phase = origin % step
    if any((ts - phase) % (step // 2) for ts in rows):
        raise ValueError("station observations must lie on the hourly native or half-hour delivery grid")
    keys = [ts for ts in rows if ts % step == phase]
    if not keys:
        raise ValueError("no native observations on the declared hourly grid")
    return range(min(keys), max(keys) + step, step)


def one_series(path, sid, *, target=False):
    data = path.read_bytes()
    checksum = hashlib.sha256(data).hexdigest()
    rows = reference_observations(data, checksum, key="target_series_id" if target else None)
    if set(rows) != {sid}:
        raise ValueError(f"{path.name} must contain only the selected self-reference series {sid!r}")
    return rows[sid], checksum


def station_recipe(data):
    doc = read_json(data)
    if doc.get("schema") != "ecofill.v6_recipes/1" or not isinstance(doc.get("targets"), dict) or len(doc["targets"]) != 1:
        raise ValueError("station preparation requires a full ecofill v6 recipe with exactly one target")
    sid, = doc["targets"]
    record = doc["targets"][sid]
    if (record.get("target_series_id", sid) != sid or record.get("reference_series_id") != sid
            or record.get("cadence_minutes") != 60 or record.get("timestamp_convention") != "instant"
            or record.get("fit_action", "refit") != "refit"):
        raise ValueError("station preparation requires an hourly instantaneous target with itself as the reference and a new fit")
    panels = record["panels"]
    if not panels or any(names != ["E"] for names in panels.values()) or not record["routes"]:
        raise ValueError("station preparation requires E-only RF panels and frozen routes")
    routes = [rid for route in record["routes"].values() for rid in route["order"]]
    if not routes or any(rid.split("|")[0] not in ("RF", "RF-B") for rid in routes):
        raise ValueError("station preparation supports RF and RF-B routes")
    mapping = identifier(record.get("mapping_id", sid), "mapping_id")
    if record.get("reference_mapping_id", mapping) != mapping:
        raise ValueError("station preparation requires one shared target/reference grid mapping")
    saved = record.get("saved_correction")
    selected = "raw" if saved is None else saved["selected_kind"]
    if selected not in ("raw", "constant", "seasonal") or record.get("selected_kind", selected) != selected:
        raise ValueError("invalid or conflicting correction selection in frozen recipe")
    profile = {k: record[k] for k in ("physical_series_id", "dataset", "variable", "cadence_minutes",
                                       "timestamp_convention", "reference_series_id")}
    profile.update(target_series_id=sid, mapping_id=mapping, reference_mapping_id=mapping,
                   calibration_id=identifier(record.get("calibration_id", sid), "calibration_id"),
                   fit_action="refit", selected_kind=selected)
    return profile, record


def prepare_station(root, *, latitude, longitude, assets, context_id=None, recipes_name="recipes.json",
                    observations_name="observations.parquet", references_name="references.parquet",
                    exclusions_name="exclusions.json"):
    root = Path(root).resolve(strict=True)
    if any((root / name).exists() for name in ("request.json", "inputs.json", "config.json", "climate")):
        raise FileExistsError("Use a fresh input bundle without request.json, inputs.json, config.json or climate.")
    if not assets or not (math.isfinite(latitude) and -90 <= latitude <= 90 and
                          math.isfinite(longitude) and -180 <= longitude <= 180):
        raise ValueError("station preparation requires hourly assets and finite geographic coordinates")
    recipes_path = resolve_target_path(root, recipes_name)
    recipe_data = recipes_path.read_bytes()
    profile, recipe = station_recipe(recipe_data)
    sid, mapping = profile["target_series_id"], profile["mapping_id"]
    target_rows, obs_pin = one_series(resolve_target_path(root, observations_name), sid, target=True)
    ref_rows, ref_pin = one_series(resolve_target_path(root, references_name), sid)
    native_start = recipe.get("native_grid", {}).get("start_utc")
    origin = utc_ns(native_start) if native_start is not None else 0
    if origin % (HOUR_NS // 2):
        raise ValueError("native_grid.start_utc must be on an exact hour or half-hour")
    target_grid = native_grid(target_rows, origin)
    ref_grid = native_grid(ref_rows, origin)
    for ts, row in ref_rows.items():
        if ts % HOUR_NS != origin % HOUR_NS or not row["fit_support"]:
            continue
        matching = target_rows.get(ts)
        if (matching is None or not matching["original"] or not matching["fit_support"]
                or matching["value_c"] != row["value_c"]):
            raise ValueError("self-reference fitting rows must match permitted original target observations")
    exclusions = resolve_target_path(root, exclusions_name).read_bytes()
    excluded = read_json(exclusions)
    if not isinstance(excluded, list):
        raise ValueError("exclusions must be an explicit JSON row list (use [] for none)")
    for row in excluded:
        ts = utc_ns(row["timestamp_utc"])
        if row["reference_series_id"] != sid or ts not in ref_grid:
            raise ValueError("station exclusion is outside the supplied native reference grid")
        if ref_rows.get(ts, {}).get("fit_support"):
            raise ValueError("excluded native observations must also be masked in reference fit_support")
    raw_assets = [{"path": name, "sha256": file_hash(resolve_target_path(root, name))} for name in assets]
    sources = [{"id": role, "role": role, "sha256": checksum} for role, checksum in (
        ("recipe", hashlib.sha256(recipe_data).hexdigest()), ("reference_snapshot", ref_pin),
        ("exclusions", hashlib.sha256(exclusions).hexdigest()), ("target_observations", obs_pin))]
    station = dict(physical_series_id=profile["physical_series_id"], reference_series_id=sid,
                   coordinate_source="station-coordinates", latitude=latitude, longitude=longitude)
    inputs = dict(observations=references_name, exclusions=exclusions_name,
                  regions={"station": {"stations": {mapping: station}, "assets": raw_assets}})
    if context_id is None:
        context_id = "station-rf-" + hashlib.sha256(json.dumps([sources, inputs], sort_keys=True).encode()).hexdigest()[:16]
    context = dict(id=identifier(context_id, "context id"), kind="application",
                   recipe_sha256=sources[0]["sha256"], reference_snapshot_sha256=ref_pin,
                   exclusions_sha256=sources[2]["sha256"])
    timestamps = dict(history=[], query=[], boundary=[], lag_1h=[], lag_24h=[])
    for ts in target_grid:
        key = "query" if target_rows.get(ts, {}).get("value_c") is None else "history"
        timestamps[key].append(stamp_text(ts))
    profile.update(required_timestamp_count=len(target_grid), timestamps=timestamps,
                   model_support_start_utc=stamp_text(target_grid[0]), model_support_end_utc=stamp_text(target_grid[-1]))
    ref_profile = dict(reference_series_id=sid, mapping_id=mapping, cadence_minutes=60, timestamp_convention="instant",
                       required_timestamp_count=len(ref_grid), support_start_utc=stamp_text(ref_grid[0]),
                       support_end_utc=stamp_text(ref_grid[-1]), timestamps={"fit": list(map(stamp_text, ref_grid)), "support": []})
    request = dict(schema="ecofill.climate_request/2", contract_sha256=CONTRACT_SHA256, context=context,
                   reference_profiles=[ref_profile], target_profiles=[profile], source_identities=sources)
    for name, document in (("request.json", request), ("inputs.json", inputs)):
        with (root / name).open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(document, stream, indent=2, allow_nan=False)
            stream.write("\n")
    return prepare_application(root, recipes_name=recipes_name, observations_name=observations_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Fresh bundle containing station input files.")
    parser.add_argument("--asset", dest="assets", action="append", required=True, help="Bundle-relative hourly NetCDF (repeatable).")
    parser.add_argument("--latitude", type=float, required=True)
    parser.add_argument("--longitude", type=float, required=True)
    parser.add_argument("--context-id", help="Application identity (defaults to an identity derived from the inputs).")
    parser.add_argument("--recipes", dest="recipes_name", default="recipes.json")
    parser.add_argument("--observations", dest="observations_name", default="observations.parquet")
    parser.add_argument("--references", dest="references_name", default="references.parquet")
    parser.add_argument("--exclusions", dest="exclusions_name", default="exclusions.json")
    options = vars(parser.parse_args())
    bundle = options.pop("inputs")
    config = prepare_station(bundle, **options)
    print(json.dumps({"config": str(bundle / "config.json"), "manifest_sha256": config["climate"]["sha256"]}))
