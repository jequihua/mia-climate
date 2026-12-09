"""Write and reopen a named, immutable hourly temperature exchange version."""

from __future__ import annotations

import json
import math
import re
import shutil
from collections import Counter
from datetime import timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .acquisition import compute_manifest_hash, resolve_target_path
from .hourly_assets import _hour_ranges
from .ecofill_temperature import (
    _identity, _required_id, _utc, _utc_text, align_hourly_temperature, apply_correction,
    _physical_sources, extract_hourly_temperature, reference_permissions, temperature_features,
)


_SCHEMA = "ecofill-temperature/1"
_FIXED = {"README.md", "station_mapping.json", "calibration.json", "predictors.parquet", "validation.json"}
_OFFSETS = {"T_c": 0, "T_lag1h_c": 1, "T_lag24h_c": 24}
_BASE = ("era_raw_c", "E_c")
_CLOCK = pa.timestamp("us", tz="UTC")
_PARENT = pa.struct([
    ("utc", _CLOCK), ("source_id", pa.string()), ("origin", pa.string()),
    ("source_present", pa.bool_()), ("authenticated", pa.bool_()), ("calibration_id", pa.string()),
])
_LINEAGE = pa.schema([
    ("target_series_id", pa.string()), ("timestamp_utc", _CLOCK), ("variable", pa.string()),
    ("source_utc", _CLOCK), ("origin", pa.string()), ("cause", pa.string()),
    ("era_cause", pa.string()), ("parents", pa.list_(_PARENT)),
])
_FORMULA = dict(epoch_utc="2024-01-01T00:00:00Z", year_days=365.2425,
                coefficient_order={"raw": [], "constant": ["intercept"], "seasonal": ["intercept", "sin", "cos"]})
_TEMPORAL = dict(timezone="UTC", raw_units="K", conversion="K - 273.15",
                 order=["convert", "align", "correct_at_query_time"])


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _read_json(folder, name):
    return json.loads(resolve_target_path(folder, name).read_text(encoding="utf-8"))


def _member(folder, name):
    if name not in _FIXED | {"lineage.parquet"} and not re.fullmatch(r"raw/[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise ValueError(f"unsafe or unknown exchange member {name!r}")
    return resolve_target_path(folder, name)


def _binding(path):
    return {"size_bytes": path.stat().st_size, "sha256": compute_manifest_hash(path)}


def _predictor_schema(variables):
    fields = [("target_series_id", pa.string()), ("timestamp_utc", _CLOCK), ("mapping_id", pa.string()),
              ("calibration_id", pa.string()), ("T_origin", pa.string())]
    for name in variables:
        fields.extend([(name, pa.float64()), (name + "_cause", pa.string())])
    return pa.schema(fields)


def _lineage_row(target, stamp, variable, entry):
    parents = [dict(parent, utc=_utc(parent["utc"])) for parent in entry["parents"]]
    return dict(entry, target_series_id=target, timestamp_utc=stamp, variable=variable,
                source_utc=_utc(entry["source_utc"]), parents=parents)


def station_grid_id(mapping, station_id):
    """Identify a station in a particular frozen map, including its selected cell."""
    if station_id not in mapping["stations"]:
        raise ValueError("station is absent from the frozen mapping")
    return _identity([mapping["mapping_version"], station_id])


def _prepare(bundle, extraction, scope):
    station, fit, temporal = (bundle[k] for k in ("station_id", "fit", "temporal"))
    inputs = dict(bundle["feature_inputs"])
    target = fit["target_id"]
    fit_scope = "application" if scope == "replay" else scope
    if (inputs["scope"] != fit_scope or inputs["target_id"] != target or fit["scope"] != fit_scope
            or inputs["reference_id"] != fit["reference_id"]):
        raise ValueError("feature target, reference or scope mismatch")
    # Permissions and feature construction traverse the same graph and blocks.
    inputs["physical_sources"] = _physical_sources(inputs["physical_sources"])
    inputs["parents"] = {child: tuple(ancestors) for child, ancestors in inputs["parents"].items()}
    for group in ("confirmation", "outer_block", "inner_block"):
        inputs[group] = tuple(inputs[group])
    exclusions = {k: inputs[k] for k in ("physical_sources", "parents", "confirmation", "outer_block", "inner_block")}
    _, exclusions_id = reference_permissions(fit["reference_id"], [], **exclusions)
    if (exclusions_id != fit["exclusions_id"]
            or inputs["physical_sources"][fit["reference_id"]] != fit["physical_reference_id"]):
        raise ValueError("reference or exclusion scope mismatch")
    if temporal["replay"] != (scope == "replay"):
        raise ValueError("alignment replay scope mismatch")
    hourly = extraction["era_raw_c"][station]
    queries = list(bundle["query_utc"])
    aligned = align_hourly_temperature(extraction["utc"], hourly, queries, **temporal)
    era = dict(**temporal, hourly_utc=extraction["utc"], era_raw_c=hourly, fit=fit,
               calibration_id=fit["calibration_id"], source_id=fit["source_id"],
               grid_id=station_grid_id(extraction["mapping"], station), alignment_id=_identity(temporal))
    features = temperature_features(**inputs, query_utc=queries, era=era)
    return dict(region_id=bundle["region_id"], station_id=station, aligned=aligned, fit=fit,
                features=features, temporal=temporal)


def _target_rows(bundle, extraction, variables):
    station, aligned, fit, features = (bundle[k] for k in ("station_id", "aligned", "fit", "features"))
    target = fit["target_id"]
    stamps = [_utc(t) for t in aligned["utc"]]
    names = [name for name in _OFFSETS if name in features]
    panel = features["panel"]
    context = dict(region_id=bundle["region_id"], station_id=station, reference_id=fit["reference_id"],
                   panel=panel, temporal=bundle["temporal"],
                   calibration_id=fit["calibration_id"], mapping_id=extraction["mapping"]["mapping_version"],
                   omitted=features["omitted"], reference_columns=names)
    rows, ancestry = [], []
    for i, stamp in enumerate(stamps):
        raw = aligned["era_raw_c"][i]
        raw_cause = aligned["unavailable_cause"][i]
        station_record = extraction["mapping"]["stations"][station]
        if raw is None and station_record["status"] == "unresolved":
            raw_cause = station_record["cause"]
        row = dict(target_series_id=target, timestamp_utc=stamp, mapping_id=context["mapping_id"],
                   calibration_id=fit["calibration_id"], era_raw_c=raw, era_raw_c_cause=raw_cause,
                   T_origin=features["T_origin"][i] if "T_c" in names else "unavailable")
        for variable in variables[1:]:
            if variable in features:
                entry = features["lineage"][variable][i]
                row[variable], row[variable + "_cause"] = features[variable][i], entry["cause"]
                if variable in names:
                    ancestry.append(_lineage_row(target, stamp, variable, entry))
            else:
                row[variable] = None
                row[variable + "_cause"] = features["omitted"].get(variable, "panel_not_admitted")
        rows.append(row)
    return context, rows, ancestry


def _check_fit(fit, target, ctx, manifest, mapping):
    for key in ("original_value_id", "physical_reference_id", "fit_rows_id", "fit_permission_id",
                "choice_rows_id", "choice_permission_id", "policy", "exclusions_id"):
        _required_id(fit.get(key), key)
    if (fit["reference_id"] != ctx["reference_id"] or fit["grid_id"] != station_grid_id(mapping, ctx["station_id"])
            or fit["alignment_id"] != _identity(ctx["temporal"]) or target != fit["target_id"]
            or ctx["temporal"]["replay"] != (manifest["scope"] == "replay")):
        raise ValueError("calibration context mismatch")
    original_assets = _identity([mapping["raw_hashes"], mapping["mapping_version"]])
    if fit["source_id"] not in (original_assets, manifest["regions"][ctx["region_id"]]["source_id"]):
        raise ValueError("calibration source mismatch")
    scope = "application" if manifest["scope"] == "replay" else manifest["scope"]
    return scope


def _check_lineage(entry, stamp, variable, row, corrected):
    origin, parents = entry["origin"], entry["parents"]
    source = stamp - timedelta(hours=_OFFSETS[variable])
    if (entry["source_utc"] != source or entry["cause"] != row[variable + "_cause"]
            or (variable == "T_c" and row["T_origin"] != origin)
            or (origin == "unavailable") != (row[variable] is None)):
        raise ValueError("reference origin, lag timestamp or cause mismatch")
    if origin == "ERA":
        if source not in corrected or row[variable] != corrected[source]:
            raise ValueError("ERA fallback is not the admitted E at the source instant")
        if len(parents) != 1 or parents[0]["utc"] != source or parents[0]["calibration_id"] != row["calibration_id"]:
            raise ValueError("ERA ancestry mismatch")
    elif origin in ("supplied", "LIN"):
        if (len(parents) != (1 if origin == "supplied" else 2) or
                any(not p["source_id"] or not p["origin"] or p["source_present"] is not True
                    or type(p["authenticated"]) is not bool for p in parents)):
            raise ValueError("invalid supplied parent identity")
        if origin == "supplied" and parents[0]["utc"] != source:
            raise ValueError("supplied parent timestamp mismatch")
        if origin == "LIN":
            first, last = (p["utc"] for p in parents)
            if not first < source < last or last - first > timedelta(hours=3):
                raise ValueError("invalid LIN parent timestamps")
    elif origin != "unavailable" or parents:
        raise ValueError("invalid reference ancestry")


def _check_region(mapping, region, scope):
    version = mapping["mapping_version"]
    content = {k: v for k, v in mapping.items() if k != "mapping_version"}
    if version != region["mapping_id"] or version != _identity(content):
        raise ValueError("mapping identity mismatch")
    hashes = region["raw_hashes"]
    if (not hashes or hashes != sorted(set(hashes)) or not set(mapping["raw_hashes"]).issubset(hashes)
            or region["source_id"] != _identity([hashes, version])):
        raise ValueError("raw asset identity mismatch")
    if scope == "replay" and mapping["raw_hashes"] != hashes:
        raise ValueError("replay requires the exact original raw archive")
    for station in mapping["stations"].values():
        if station["status"] == "mapped":
            _required_id(station["coordinate_source"], "coordinate source")
            lat, lon = station["cell"]
            if not (-90 <= lat <= 90 and -180 <= lon <= 180 and math.isfinite(station["distance_km"])
                    and station["distance_km"] >= 0):
                raise ValueError("invalid mapped cell or distance")
        elif station["status"] == "unresolved":
            _required_id(station["cause"], "unresolved mapping cause")
            if station["cell"] is not None or station["distance_km"] is not None:
                raise ValueError("unresolved mapping contains a cell")
        else:
            raise ValueError("unknown station mapping status")


def _inspect(folder, manifest):
    """Check bound records against each other and derive the on-disk validation report."""
    mappings = _read_json(folder, "station_mapping.json")
    regions = manifest["regions"]
    if not regions or set(mappings) != set(regions):
        raise ValueError("regional mappings mismatch")
    for key, region in regions.items():
        _check_region(mappings[key], region, manifest["scope"])
    assets = {v["sha256"]: _member(folder, name) for name, v in manifest["members"].items() if name.startswith("raw/")}
    if set(assets) != {h for region in regions.values() for h in region["raw_hashes"]}:
        raise ValueError("named raw members and regional hashes differ")
    extracted = {}
    for key, region in regions.items():
        extracted[key] = extract_hourly_temperature(
            [assets[h] for h in region["raw_hashes"]], frozen_mapping=mappings[key])
        if region["raw_hour_ranges_utc"] != _raw_ranges(extracted[key]):
            raise ValueError("actual raw coverage mismatch")
    calibration = _read_json(folder, "calibration.json")
    if calibration["formula"] != _FORMULA or manifest["temporal"] != _TEMPORAL:
        raise ValueError("temperature formula or units mismatch")
    contexts, fits = manifest["targets"], calibration["targets"]
    if not contexts or set(contexts) != set(fits):
        raise ValueError("calibration targets mismatch")
    variables = [*_BASE, *(n for n in _OFFSETS if any(n in c["reference_columns"] for c in contexts.values()))]
    table = pq.ParquetFile(folder / "predictors.parquet").read()
    if table.schema != _predictor_schema(variables) or manifest["units"] != dict.fromkeys(variables, "degC"):
        raise ValueError("predictor columns, UTC timestamp type or units mismatch")
    keyed, groups, causes = {}, {t: [] for t in contexts}, Counter()
    needed = set()
    for row in table.to_pylist():
        target, stamp = row["target_series_id"], row["timestamp_utc"]
        if target not in contexts or stamp is None or (target, stamp) in keyed:
            raise ValueError("unknown target, empty timestamp or duplicate predictor key")
        ctx = contexts[target]
        mapping = mappings[ctx["region_id"]]
        version = mapping["mapping_version"]
        if (row["mapping_id"] != version or ctx["mapping_id"] != version
                or row["calibration_id"] != ctx["calibration_id"] or ctx["station_id"] not in mapping["stations"]):
            raise ValueError("predictor provenance mismatch")
        for name in variables:
            value, cause = row[name], row[name + "_cause"]
            if value is None:
                _required_id(cause, "missing predictor cause")
                causes[(name, cause)] += 1
            elif not math.isfinite(value) or cause is not None:
                raise ValueError("invalid predictor value or null cause")
        for name in ctx["reference_columns"]:
            needed.add((target, stamp, name))
        keyed[target, stamp] = row
        groups[target].append(row)
    coverage, admitted_e = {}, {}
    for target, rows in groups.items():
        fit, ctx = fits[target], contexts[target]
        scope = _check_fit(fit, target, ctx, manifest, mappings[ctx["region_id"]])
        stamps = [r["timestamp_utc"] for r in rows]
        if not stamps:
            raise ValueError("empty target grid")
        panel = ctx["panel"]
        if panel not in ("C0", "C1", "C2", "C3", "C4"):
            raise ValueError("unknown panel")
        allowed = {"C0": [], "C1": [], "C2": ["T_c"], "C3": list(_OFFSETS), "C4": list(_OFFSETS)}[panel]
        if ctx["omitted"] and ctx["omitted"] != dict.fromkeys(allowed, "self_or_alias_reference"):
            raise ValueError("invalid omitted reference columns")
        if ctx["reference_columns"] != [n for n in allowed if n not in ctx["omitted"]]:
            raise ValueError("panel reference columns mismatch")
        # A lag may use an ERA instant outside the predictor table. Recover its
        # value from the archived station cell under the same fit and alignment.
        offsets = {0, *(_OFFSETS[n] for n in ctx["reference_columns"])}
        instants = sorted({t - timedelta(hours=h) for t in stamps for h in offsets})
        region = extracted[ctx["region_id"]]
        aligned = align_hourly_temperature(region["utc"], region["era_raw_c"][ctx["station_id"]],
                                           instants, **ctx["temporal"])
        raw = dict(zip(instants, aligned["era_raw_c"], strict=True))
        applied = apply_correction(target, instants, aligned["era_raw_c"], fit,
                                   calibration_id=ctx["calibration_id"], expected_scope=scope)
        admitted_e[target] = dict(zip(instants, applied["E_c"], strict=True)) if panel in ("C1", "C3", "C4") else {}
        for row in rows:
            stamp = row["timestamp_utc"]
            if row["era_raw_c"] != raw[stamp] or row["E_c"] != admitted_e[target].get(stamp):
                raise ValueError("E does not match the aligned input, panel and calibration")
            if "T_c" not in ctx["reference_columns"] and row["T_origin"] != "unavailable":
                raise ValueError("unexpected T origin")
            if any(row[n] is not None for n in set(variables[2:]) - set(ctx["reference_columns"])):
                raise ValueError("unexpected reference predictor")
        available = [stamp for stamp in stamps if raw[stamp] is not None]
        coverage[target] = dict(requested=[_utc_text(min(stamps)), _utc_text(max(stamps))], requested_count=len(rows),
                                actual=[_utc_text(min(available)), _utc_text(max(available))] if available else [],
                                actual_count=len(available))
    if bool(needed) != ("lineage.parquet" in manifest["members"]):
        raise ValueError("conditional lineage member mismatch")
    if needed:
        lineage = pq.ParquetFile(folder / "lineage.parquet").read()
        if lineage.schema != _LINEAGE:
            raise ValueError("invalid lineage schema")
        for entry in lineage.to_pylist():
            target, stamp, variable = (entry[k] for k in ("target_series_id", "timestamp_utc", "variable"))
            if (target, stamp, variable) not in needed:
                raise ValueError("unexpected or duplicate lineage key")
            needed.remove((target, stamp, variable))
            _check_lineage(entry, stamp, variable, keyed[target, stamp], admitted_e[target])
        if needed:
            raise ValueError("missing predictor ancestry")
    return dict(rows=len(keyed), coverage=coverage,
                null_counts=[dict(variable=n, cause=c, count=v) for (n, c), v in sorted(causes.items())])


def _header(manifest, expected_scope):
    if (manifest["schema"] != _SCHEMA or expected_scope not in ("application", "evaluation", "replay")
            or manifest["scope"] != expected_scope):
        raise ValueError("exchange schema or scope mismatch")
    for key in ("config_id", "code_id", "source_id"):
        _required_id(manifest[key], key)
    availability = manifest["availability"]
    _utc(availability["acquired_utc"])
    if type(availability["retrospective"]) is not bool or not isinstance(availability["limitation"], str):
        raise ValueError("invalid availability declaration")
    sources = {key: r["source_id"] for key, r in manifest["regions"].items()}
    if manifest["source_id"] != _identity(sources):
        raise ValueError("regional source identity mismatch")
    if expected_scope == "replay":
        evidence = manifest.get("replay_evidence") or {}
        _required_id(evidence.get("evidence_id"), "replay evidence")
        calibrations = {t: c["calibration_id"] for t, c in manifest["targets"].items()}
        if (not availability["retrospective"] or sources != evidence.get("sources")
                or calibrations != evidence.get("calibrations")):
            raise ValueError("replay evidence does not bind the retrospective sources and calibrations")
    elif "replay_evidence" in manifest:
        raise ValueError("unexpected replay evidence for this scope")


def validate_exchange(folder, *, expected_scope, expected_version=None, expected_exclusions=None):
    """Reopen a published version. Callers may pin its digest and per-target exclusion IDs."""
    folder = Path(folder)
    manifest = _read_json(folder, "manifest.json")
    version = manifest["version_id"]
    if version != _identity({k: v for k, v in manifest.items() if k != "version_id"}) or (
            expected_version is not None and version != expected_version):
        raise ValueError("exchange version identity mismatch")
    _header(manifest, expected_scope)
    members = manifest["members"]
    if not _FIXED.issubset(members) or len({n.casefold() for n in members}) != len(members):
        raise ValueError("missing or ambiguous member names")
    for name, binding in members.items():
        if _binding(_member(folder, name)) != binding:
            raise ValueError(f"member hash or size mismatch: {name}")
    report = _inspect(folder, manifest)
    if report != _read_json(folder, "validation.json") or report["coverage"] != manifest["coverage"]:
        raise ValueError("validation or coverage mismatch")
    if expected_exclusions is not None:
        fits = _read_json(folder, "calibration.json")["targets"]
        if expected_exclusions != {t: f["exclusions_id"] for t, f in fits.items()}:
            raise ValueError("exchange exclusion scope mismatch")
    return manifest


def _raw_ranges(extraction):
    hours = np.array([_utc(t).replace(tzinfo=None) for t in extraction["utc"]], dtype="datetime64[h]")
    return _hour_ranges(hours)


def write_exchange(folder, *, scope, regions, targets, raw_assets, config_id, code_id,
                   availability, replay_evidence=None):
    """Publish a new directory from extraction, alignment, scoped fit and feature results.

    raw_assets maps portable basenames to original local files. Each target bundle
    selects an extraction from regions by region_id and contains station_id,
    query_utc, temporal, fit and the scoped feature_inputs
    for temperature_features. An interrupted or invalid build
    has no final manifest. A version directory is never reused.
    """
    folder = Path(folder)
    targets = [_prepare(bundle, regions[bundle["region_id"]], scope) for bundle in targets]
    variables = [*_BASE, *(n for n in _OFFSETS if any(n in b["features"] for b in targets))]
    manifest = dict(schema=_SCHEMA, scope=scope, config_id=config_id, code_id=code_id,
                    source_id=_identity({k: v["asset_version"] for k, v in regions.items()}),
                    availability=availability, temporal=_TEMPORAL,
                    units=dict.fromkeys(variables, "degC"), regions={}, targets={}, members={})
    for key, extraction in regions.items():
        _required_id(key, "region")
        manifest["regions"][key] = dict(source_id=extraction["asset_version"], raw_hashes=extraction["raw_hashes"],
                                        mapping_id=extraction["mapping"]["mapping_version"],
                                        raw_hour_ranges_utc=_raw_ranges(extraction))
    if replay_evidence is not None:
        manifest["replay_evidence"] = replay_evidence
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "raw").mkdir()
    names = set(_FIXED) - {"validation.json"}
    for basename, source in raw_assets.items():
        name = "raw/" + basename
        dest = _member(folder, name)
        if dest.exists():
            raise ValueError("duplicate raw asset member")
        shutil.copyfile(source, dest)
        names.add(name)
    fits, predictors, lineage = {}, [], []
    for bundle in targets:
        target = bundle["fit"]["target_id"]
        if target in fits:
            raise ValueError("duplicate target context")
        context, rows, ancestry = _target_rows(bundle, regions[bundle["region_id"]], variables)
        manifest["targets"][target] = context
        fits[target] = bundle["fit"]
        predictors.extend(rows)
        lineage.extend(ancestry)
    _header(manifest, scope)
    _write_json(folder / "station_mapping.json", {k: v["mapping"] for k, v in regions.items()})
    _write_json(folder / "calibration.json", dict(formula=_FORMULA, targets=fits))
    pq.write_table(pa.Table.from_pylist(predictors, schema=_predictor_schema(variables)), folder / "predictors.parquet")
    if lineage:
        names.add("lineage.parquet")
        pq.write_table(pa.Table.from_pylist(lineage, schema=_LINEAGE), folder / "lineage.parquet")
    (folder / "README.md").write_text(
        "# Hourly temperature exchange\n\n"
        "Open manifest.json with the expected scope and version. predictors.parquet has one row per "
        "target and UTC instant. Temperatures are degrees Celsius. Each null carries its cause. "
        "The mapping and calibration files identify the grid, original raw assets and correction. "
        "When present, lineage.parquet records reference and lag parents.\n", encoding="utf-8")
    manifest["members"] = {name: _binding(_member(folder, name)) for name in sorted(names)}
    if len({n.casefold() for n in names}) != len(names):
        raise ValueError("ambiguous member names")
    report = _inspect(folder, manifest)
    manifest["coverage"] = report["coverage"]
    _write_json(folder / "validation.json", report)
    manifest["members"]["validation.json"] = _binding(folder / "validation.json")
    manifest["version_id"] = _identity(manifest)
    pending = folder / "manifest.pending"
    _write_json(pending, manifest)
    pending.replace(folder / "manifest.json")
    return manifest
