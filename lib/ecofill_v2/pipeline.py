"""Build a v2 product from explicit, local hourly assets and correction evidence."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from ..acquisition import compute_manifest_hash, resolve_target_path
from ..hourly_assets import _hour_ranges, _open_temperature, _temperature_axes
from .alignment import align_grids
from .correction import ENGINE_SHA256, correct_grids
from .exchange import _member_path, _read_bound, validate_product, write_product
from .extraction import extract_region
from .profiles import digest, ecofill_recipes, identifier, read_json


_SOURCE_FILES = (
    "scripts/10_prepare_ecofill_predictors.py",
    "lib/__init__.py",
    "lib/acquisition.py",
    "lib/ecofill_temperature.py",
    "lib/hourly_assets.py",
    "lib/ecofill_v2/alignment.py",
    "lib/ecofill_v2/correction.py",
    "lib/ecofill_v2/exchange.py",
    "lib/ecofill_v2/extraction.py",
    "lib/ecofill_v2/pipeline.py",
    "lib/ecofill_v2/profiles.py",
    "lib/ecofill_v2/records.py",
    "lib/ecofill_v2/refit.py",
    "lib/ecofill_v2/rf_inputs.py",
    "lib/ecofill_v2/saved.py",
    "lib/ecofill_v2/tables.py",
)


def _json_sha256(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def _object(value, field):
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a JSON object")
    return value


def _source_hash(path):
    return compute_manifest_hash(path).removeprefix("sha256:")


def _producer():
    climate_root = Path(__file__).resolve().parents[2]
    sources = {path: _source_hash(climate_root / path) for path in _SOURCE_FILES}
    return dict(name="mia-climate", version="2", source_sha256=_json_sha256(sources), source_files=sources)


def _previous_regions(root, output, previous):
    folder = resolve_target_path(root, previous["folder"])
    if output.resolve().is_relative_to(folder.resolve()):
        raise ValueError("a new product must be outside the previous product directory")
    pin = digest(previous["manifest_sha256"], "previous manifest SHA-256")
    manifest = validate_product(folder, manifest_sha256=pin, context=previous["context"], engine_sha256=ENGINE_SHA256)
    member, = (item for item in manifest["files"] if item["role"] == "mappings")
    data = _read_bound(_member_path(folder, member["path"]), member)
    return _object(read_json(data)["regions"], "previous mapping regions")


def _assets(root, assets):
    if not isinstance(assets, list):
        raise ValueError("assets must be a list of path and SHA-256 bindings")
    paths = {}
    for asset in assets:
        expected = digest(asset["sha256"], "raw asset SHA-256")
        path = resolve_target_path(root, asset["path"])
        if expected in paths:
            raise ValueError("duplicate raw asset in one region")
        if _source_hash(path) != expected:
            raise ValueError("raw asset bytes differ from caller pin")
        paths[expected] = path
    return paths


def _source_coverage(assets, region_id):
    for source_id, path in sorted(assets.items()):
        with _open_temperature(path) as (decoded, _, _):
            _, clock, _, _ = _temperature_axes(decoded)
            hours = clock.values.astype("datetime64[h]")
        if _source_hash(path) != source_id:
            raise ValueError("raw asset changed while reading source coverage")
        yield dict(region_id=region_id, source_id=source_id, hour_count=len(hours), ranges_utc=_hour_ranges(hours))


def _regional_inputs(root, regions, prior_regions):
    missing_regions = prior_regions.keys() - regions.keys()
    if missing_regions:
        raise ValueError("missing previous regions for append")
    extractions, mapping_regions, mappings, frozen_regions = {}, {}, {}, {}
    source_coverage = []
    coordinate_sources = defaultdict(dict)
    for region_id, region in sorted(regions.items()):
        identifier(region_id, "region id")
        stations = _object(region["stations"], "stations")
        for mapping_id, station in stations.items():
            identifier(mapping_id, "mapping id")
            identifier(station["physical_series_id"], "physical series id")
            if station["reference_series_id"] is not None:
                identifier(station["reference_series_id"], "reference series id")
            if mapping_id in mapping_regions:
                raise ValueError("mapping id occurs in more than one region")
            mapping_regions[mapping_id] = region_id
            coord = station.get("coordinate_source")
            if coord is not None:
                coordinate_sources[identifier(coord, "coordinate source")][mapping_id] = station

        assets = _assets(root, region["assets"])
        previous = prior_regions.get(region_id)
        if previous is not None:
            if _json_sha256(stations) != previous["stations_sha256"]:
                raise ValueError("station declarations differ from the previous product")
            if not set(previous["raw_source_ids"]) <= assets.keys():
                raise ValueError("missing previous raw asset for append")
        frozen = previous["frozen_mapping"] if previous is not None else None
        if assets:
            extracted = (extract_region(assets.values(), stations) if frozen is None
                         else extract_region(assets.values(), frozen_mapping=frozen))
            if {value.removeprefix("sha256:") for value in extracted["raw_hashes"]} != assets.keys():
                raise ValueError("extracted raw assets differ from caller pins")
            extractions[region_id] = extracted
            mappings.update(extracted["mapping_records"])
            frozen = extracted["mapping"]
            source_coverage.extend(_source_coverage(assets, region_id))
        else:
            mappings.update({key: dict(mapping_id=key, physical_series_id=station["physical_series_id"],
                                       reference_series_id=station["reference_series_id"], status="unavailable",
                                       reason="no_local_raw_assets", grid_latitude=None, grid_longitude=None,
                                       grid_index=None, coordinate_source_id=station.get("coordinate_source"),
                                       selection_policy="nearest_complete_haversine_6371.0088_km", raw_source_ids=[])
                             for key, station in stations.items()})
        frozen_regions[region_id] = dict(frozen_mapping=frozen, stations_sha256=_json_sha256(stations),
                                         raw_source_ids=sorted(assets))

    mapping_doc = dict(schema="ecofill.climate_mappings/1", records=list(mappings.values()), regions=frozen_regions)
    return extractions, mapping_regions, mapping_doc, coordinate_sources, source_coverage


def _sources(request, coordinate_sources, source_coverage):
    sources = {item["id"]: item for item in request["source_identities"]}
    entries = [(key, "coordinates", _json_sha256(stations)) for key, stations in coordinate_sources.items()]
    entries.extend((row["source_id"], "hourly_era", row["source_id"]) for row in source_coverage)
    for key, role, sha256 in entries:
        existing = sources.setdefault(key, dict(id=key, role=role, sha256=sha256))
        if (existing["role"], existing["sha256"]) != (role, sha256):
            raise ValueError("source identity disagrees with the extracted inputs")
    return [sources[key] for key in sorted(sources)]


def _read_optional(root, inputs, field, context_pin=None):
    path = inputs.get(field)
    if path is None:
        return None
    data = resolve_target_path(root, path).read_bytes()
    if context_pin is not None and hashlib.sha256(data).hexdigest() != context_pin:
        raise ValueError(f"{field} bytes differ from the admitted context")
    return data


def run_product(request, inputs_path, output, *, request_sha256, ecofill_recipe_bytes=None, target_observations=None):
    """Produce both native grids, then publish a checked exchange to a fresh directory."""
    if output.exists():
        raise FileExistsError(output)
    root = inputs_path.parent
    inputs = _object(read_json(inputs_path.read_bytes()), "local inputs")
    recipes = ecofill_recipes(ecofill_recipe_bytes, request) if ecofill_recipe_bytes is not None else None
    if recipes is None and target_observations is not None:
        raise ValueError("--ecofill-target-observations requires --ecofill-recipes")
    previous = inputs.get("previous")
    prior_regions = _previous_regions(root, output, previous) if previous is not None else {}
    regions = _object(inputs["regions"], "regions")
    extractions, mapping_regions, mappings, coordinate_sources, source_coverage = _regional_inputs(root, regions, prior_regions)
    mapping_ids = {profile["mapping_id"] for kind in ("target_profiles", "reference_profiles") for profile in request[kind]}
    mappings["records"] = [record for record in mappings["records"] if record["mapping_id"] in mapping_ids]
    aligned = align_grids(request, extractions, mapping_regions)

    context = request["context"]
    support_paths = _object(inputs.get("saved_support", {}), "saved support")
    saved_support = {name: resolve_target_path(root, path).read_bytes() for name, path in support_paths.items()}
    corrected = correct_grids(
        request, aligned, observations=_read_optional(root, inputs, "observations", context["reference_snapshot_sha256"]),
        exclusions=_read_optional(root, inputs, "exclusions", context["exclusions_sha256"]),
        saved=_read_optional(root, inputs, "saved_application"), saved_support=saved_support,
        ecofill_recipes=recipes, target_observations=target_observations,
    )
    reference_rows = aligned["reference_rows"]
    manifest = dict(schema="ecofill.climate_predictors/2", producer=_producer(), context=context,
                    correction_engine=corrected["correction_engine"], contract_sha256=request["contract_sha256"],
                    request_sha256=request_sha256, target_profiles=request["target_profiles"],
                    reference_profiles=request["reference_profiles"],
                    source_identities=_sources(request, coordinate_sources, source_coverage))
    if previous is not None:
        manifest["previous_manifest_sha256"] = previous["manifest_sha256"]
    product_id = _json_sha256([manifest, corrected["correction_id"], reference_rows, mappings])
    manifest["product_id"] = product_id
    has_holes = any(row["availability"] != "available" for table in (corrected["predictors"], reference_rows) for row in table)
    validation = dict(
        schema="ecofill.climate_validation/1", product_id=product_id, context_id=context["id"],
        source_coverage=source_coverage,
        checks=[dict(id="caller_request", status="passed", detail="Caller request and recipe pins match."),
                dict(id="coverage", status="warning" if has_holes else "passed",
                     detail="Unavailable rows are counted against the admitted native grids." if has_holes
                     else "All admitted native keys have available values.")],
        limitations=["Uses only the supplied local hourly assets and authenticated fit inputs.",
                     "Coverage and fit checks establish preparation behavior, not model accuracy."],
    )
    pin = write_product(output, manifest=manifest, predictors=corrected["predictors"], reference_era=reference_rows,
                        mappings=mappings, calibrations=corrected["calibrations"], validation=validation,
                        support=corrected["support"])
    return dict(product_id=product_id, manifest_sha256=pin)
