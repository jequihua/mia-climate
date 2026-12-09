"""Check M034 metadata and resolve the identities shared by the two tables."""

import math

from .profiles import digest, identifier, utc_ns


_KINDS = {"raw": 0, "constant": 1, "seasonal": 3}


def _fields(record, names):
    if not isinstance(record, dict):
        raise ValueError("expected a JSON object")
    missing = set(names.split()) - record.keys()
    if missing:
        raise ValueError(f"missing fields: {', '.join(sorted(missing))}")


def _index(records, *keys):
    if not isinstance(records, list):
        raise ValueError(f"expected records for {keys}")
    index = {}
    for record in records:
        _fields(record, " ".join(keys))
        values = tuple(identifier(record[k], k) for k in keys)
        key = values[0] if len(values) == 1 else values
        if key in index:
            raise ValueError(f"duplicate {keys}: {key}")
        index[key] = record
    return index


def _member_records(member, schema, key):
    _fields(member, "schema records")
    if member["schema"] != schema:
        raise ValueError(f"expected {schema}")
    return _index(member["records"], key)


def _nonnegative(value):
    return type(value) is int and value >= 0


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _grid_index(pair):
    return isinstance(pair, list) and len(pair) == 2 and all(_nonnegative(i) for i in pair)


def _mapping(record, sources, reference_ids):
    _fields(record, "physical_series_id reference_series_id status reason grid_latitude grid_longitude "
                    "grid_index coordinate_source_id selection_policy raw_source_ids")
    identifier(record["physical_series_id"], "physical_series_id")
    identifier(record["selection_policy"], "selection_policy")
    reference = record["reference_series_id"]
    if reference is not None and reference not in reference_ids:
        raise ValueError("mapping refers to unknown reference series")
    raw_ids = record["raw_source_ids"]
    if not isinstance(raw_ids, list) or any(identifier(key, "raw_source_id") not in sources for key in raw_ids):
        raise ValueError("unresolved raw_source_ids")
    if len(set(raw_ids)) != len(raw_ids):
        raise ValueError("duplicate raw_source_ids")
    coord = record["coordinate_source_id"]
    if coord is not None and identifier(coord, "coordinate_source_id") not in sources:
        raise ValueError("unresolved coordinate_source_id")
    lat, lon, indices = record["grid_latitude"], record["grid_longitude"], record["grid_index"]
    if record["status"] == "mapped":
        if (not _finite(lat) or not -90 <= lat <= 90 or not _finite(lon) or not -180 <= lon <= 360
                or not _grid_index(indices) or coord is None or not raw_ids):
            raise ValueError("mapped cell needs geographic coordinates, native indices and sources")
    elif record["status"] == "unavailable":
        identifier(record["reason"], "unavailable mapping reason")
        if (lat, lon, indices) != (None, None, None):
            raise ValueError("unavailable mapping declares a cell")
    else:
        raise ValueError("unknown mapping status")
    if "source_grid_indices" in record:
        by_source = record["source_grid_indices"]
        expected = set(raw_ids) if record["status"] == "mapped" else set()
        if not isinstance(by_source, dict) or set(by_source) != expected or not all(map(_grid_index, by_source.values())):
            raise ValueError("native source grid indices disagree with raw sources")
    if record.get("grid_index_source_id") is not None:
        key = record["grid_index_source_id"]
        if key not in raw_ids or ("source_grid_indices" in record and record["source_grid_indices"].get(key) != indices):
            raise ValueError("grid index disagrees with its source")


def _fit_support(support, fitted, support_paths):
    if support is None and not fitted:
        return
    _fields(support, "n start_utc end_utc rows_sha256 member")
    count = support["n"]
    if not _nonnegative(count) or (fitted and count == 0):
        raise ValueError("invalid fit support count")
    start, end = support["start_utc"], support["end_utc"]
    if count or (start, end) != (None, None):
        if start is None or end is None or utc_ns(start) > utc_ns(end):
            raise ValueError("invalid fit support period")
    if count or support["rows_sha256"] is not None:
        digest(support["rows_sha256"], "fit_support.rows_sha256")
    if support["member"] is not None and support["member"] not in support_paths:
        raise ValueError("fit support member must identify a listed support file")


def _calibration(cal, target, context, support_paths):
    _fields(cal, "target_series_id reference_series_id selected_kind effective_kind coef epoch_utc period_days "
                 "mode reference_snapshot_sha256 fit_support exclusions_sha256 fallback_reason selection_evidence")
    if (cal["target_series_id"] != target["target_series_id"] or cal["reference_series_id"] != target["reference_series_id"]
            or cal["exclusions_sha256"] != context["exclusions_sha256"]):
        raise ValueError("calibration differs from its profile or exclusions")
    selected, effective, mode = cal["selected_kind"], cal["effective_kind"], cal["mode"]
    if selected not in _KINDS or ("selected_kind" in target and target["selected_kind"] != selected):
        raise ValueError("invalid selected correction kind")
    if mode not in ("saved_application", "refit", "raw", "unavailable"):
        raise ValueError("unknown calibration mode")
    if mode == "refit" and (context["kind"] == "replay" or target.get("fit_action") == "reuse"):
        raise ValueError("refit conflicts with the context or target")
    if mode == "saved_application" and target.get("fit_action") == "refit":
        raise ValueError("saved calibration conflicts with a refit instruction")
    if mode == "unavailable":
        if effective not in (None, "unavailable", "raw"):
            raise ValueError("unavailable calibration claims a fit")
        ncoef = 0
    else:
        if effective not in _KINDS or _KINDS[effective] > _KINDS[selected] or (mode == "raw" and effective != "raw"):
            raise ValueError("invalid effective correction kind")
        ncoef = _KINDS[effective]
        if effective != selected:
            identifier(cal["fallback_reason"], "fallback_reason")
    if not isinstance(cal["coef"], list) or len(cal["coef"]) != ncoef or not all(map(_finite, cal["coef"])):
        raise ValueError("invalid calibration coefficients")
    if utc_ns(cal["epoch_utc"]) != 1_704_067_200_000_000_000 or cal["period_days"] != 365.2425:
        raise ValueError("calibration epoch or annual period differs from M034")
    snapshot = cal["reference_snapshot_sha256"]
    if snapshot is not None and snapshot != context["reference_snapshot_sha256"]:
        raise ValueError("calibration reference snapshot differs from its context")
    if ncoef and (snapshot is None or cal["reference_series_id"] is None):
        raise ValueError("fitted calibration needs a reference and its snapshot")
    evidence = cal["selection_evidence"]
    if evidence is not None or mode != "unavailable":
        if not ((isinstance(evidence, str) and evidence.strip()) or (isinstance(evidence, (dict, list)) and evidence)):
            raise ValueError("calibration needs selection evidence")
    _fit_support(cal["fit_support"], bool(ncoef), support_paths)


def _native_profile(profile):
    _fields(profile, "cadence_minutes timestamp_convention required_timestamp_count")
    if type(profile["cadence_minutes"]) is not int or profile["cadence_minutes"] <= 0:
        raise ValueError("invalid profile cadence")
    if profile["timestamp_convention"] not in ("left_mean", "instant"):
        raise ValueError("invalid profile timestamp convention")
    if not _nonnegative(profile["required_timestamp_count"]):
        raise ValueError("invalid required timestamp count")


def validate_records(manifest, mappings, calibrations, validation, support_paths, rows):
    """Validate metadata and resolve references against this product's declared identities."""
    _fields(manifest, "schema product_id producer context target_profiles source_identities files reference_profiles correction_engine")
    identifier(manifest["product_id"], "product_id")
    producer, context = manifest["producer"], manifest["context"]
    _fields(producer, "name version source_sha256")
    identifier(producer["name"], "producer.name")
    identifier(producer["version"], "producer.version")
    digest(producer["source_sha256"], "producer.source_sha256")
    _fields(context, "id kind recipe_sha256 reference_snapshot_sha256 exclusions_sha256")
    identifier(context["id"], "context.id")
    if context["kind"] not in ("application", "replay"):
        raise ValueError("invalid context kind")
    for field in ("recipe_sha256", "exclusions_sha256"):
        digest(context[field], field)
    if context["reference_snapshot_sha256"] is not None or manifest["reference_profiles"]:
        digest(context["reference_snapshot_sha256"], "reference_snapshot_sha256")
    sources = _index(manifest["source_identities"], "id")
    for item in sources.values():
        _fields(item, "role sha256")
        identifier(item["role"], "source role")
        digest(item["sha256"], "source sha256")
        if item["role"] in ("reference_snapshot", "recipe", "exclusions") and item["sha256"] != context[item["role"] + "_sha256"]:
            raise ValueError(f"{item['role']} source differs from context")
    targets = _index(manifest["target_profiles"], "target_series_id")
    references = _index(manifest["reference_profiles"], "reference_series_id", "mapping_id")
    reference_grids = {}
    for series, mapping_id in references:
        reference_grids.setdefault(series, set()).add(mapping_id)
    maps = _member_records(mappings, "ecofill.climate_mappings/1", "mapping_id")
    cals = _member_records(calibrations, "ecofill.climate_calibrations/1", "calibration_id")
    for record in maps.values():
        _mapping(record, sources, reference_grids)
    for (series_id, map_id), ref in references.items():
        _native_profile(ref)
        _fields(ref, "support_start_utc support_end_utc")
        if map_id not in maps or maps[map_id]["reference_series_id"] != series_id:
            raise ValueError("reference profile does not resolve to its mapping")
    used_cals = set()
    for target in targets.values():
        _native_profile(target)
        _fields(target, "mapping_id calibration_id physical_series_id dataset variable reference_series_id "
                        "model_support_start_utc model_support_end_utc")
        for field in ("dataset", "variable", "physical_series_id", "mapping_id", "calibration_id"):
            identifier(target[field], field)
        ref_id = target["reference_series_id"]
        if ref_id is not None and ref_id not in reference_grids:
            raise ValueError("target refers to unknown reference profile")
        if "reference_mapping_id" in target and (ref_id, target["reference_mapping_id"]) != (None, None):
            if (ref_id, target["reference_mapping_id"]) not in references:
                raise ValueError("target refers to unknown reference grid")
        elif ref_id is not None and len(reference_grids[ref_id]) != 1:
            raise ValueError("target needs an explicit reference_mapping_id for an ambiguous reference series")
        mapping = maps.get(target["mapping_id"])
        if mapping is None or mapping["physical_series_id"] != target["physical_series_id"]:
            raise ValueError("target physical series differs from its mapping")
        if mapping["reference_series_id"] is not None and mapping["reference_series_id"] != ref_id:
            raise ValueError("target reference series differs from its mapping")
        cal_id = target["calibration_id"]
        if cal_id not in cals or cal_id in used_cals:
            raise ValueError("unresolved or shared target calibration")
        used_cals.add(cal_id)
        _calibration(cals[cal_id], target, context, support_paths)
    if used_cals != cals.keys():
        raise ValueError("calibration has no target profile")

    for kind in ("target", "reference"):
        for row in rows[kind]:
            mapping = maps.get(row["mapping_id"])
            if mapping is None:
                raise ValueError("table row references an unknown mapping")
            mapped = mapping["status"] == "mapped"
            if ((row["era_raw_c"] is not None and not mapped)
                    or (row["availability"] == "mapping_unavailable" and mapped)):
                raise ValueError("row availability differs from its geographic mapping")
            if kind == "target":
                cal = cals.get(row["calibration_id"])
                if cal is None or (row["E_c"] is not None and cal["mode"] == "unavailable"):
                    raise ValueError("target row has missing or unavailable calibration evidence")

    _fields(validation, "schema product_id context_id checks raw_coverage query_coverage reference_coverage "
                        "unavailable_counts limitations")
    if (validation["schema"] != "ecofill.climate_validation/1" or validation["product_id"] != manifest["product_id"]
            or validation["context_id"] != context["id"]):
        raise ValueError("validation report product or context mismatch")
    for check in _index(validation["checks"], "id").values():
        _fields(check, "status detail")
        if check["status"] not in ("passed", "warning", "failed"):
            raise ValueError("invalid validation check status")
    if not isinstance(validation["limitations"], list):
        raise ValueError("validation limitations must be a list")
