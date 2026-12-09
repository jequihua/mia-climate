"""Extract, align and correct hourly ERA5-Land temperature for ecofill."""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_left, bisect_right
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from . import hourly_assets as hourly
from .acquisition import compute_manifest_hash


def _identity(record):
    encoded = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return "sha256:" + hashlib.sha256(encoded.encode()).hexdigest()


def _axes(ds, encoded):
    data, clock, lat, lon = hourly._temperature_axes(ds)
    for coord in (clock, lat, lon):
        stored = encoded[coord.name]
        if any(key in stored.attrs for key in ("valid_range", "valid_min", "valid_max")):
            if hourly._outside_bounds(stored.values, hourly._storage_bounds(stored)).any():
                raise ValueError("coordinate outside declared bounds")
    raw = clock.values
    if not raw.size or raw.dtype.kind != "M":
        raise ValueError("expected decoded UTC hours")
    hours = raw.astype("datetime64[h]")
    if np.any(raw != hours) or np.any(hours[1:] <= hours[:-1]):
        raise ValueError("invalid or duplicate UTC hour")

    y = lat.values
    if not np.all((y >= -90) & (y <= 90)):
        raise ValueError("invalid latitude")
    y = hourly._spatial_axis(lat, y.min(), y.max(), longitude=False)
    # Unwrap the ordered native axis before validating a grid crossing 0 or 180.
    x = np.rad2deg(np.unwrap(np.deg2rad(lon.values.astype(float))))
    x = hourly._spatial_axis(lon, x.min(), x.max(), longitude=True)
    x = (x + 1800) % 3600 - 1800
    if len(np.unique(x)) != len(x):
        raise ValueError("duplicate geographic longitude")
    return data, hours, y / 10, x / 10


def _scan(paths):
    """Intersect completeness across chunks and compare overlapped physical cells."""
    chunks = []
    fingerprints = {}
    grid = None
    for path in paths:
        digest = compute_manifest_hash(path)
        with hourly._open_temperature(path) as (ds, encoded, _):
            data, hours, y, x = _axes(ds, encoded)
            iy, ix = np.argsort(y), np.argsort(x)
            axes = (y[iy], x[ix])
            if grid is None:
                grid = axes
                complete = np.ones((len(y), len(x)), dtype=bool)
            elif any(not np.array_equal(a, b) for a, b in zip(grid, axes)):
                raise ValueError("chunks have different geographic grids")
            stored = encoded["t2m"].transpose(*data.dims)
            bounds = hourly._storage_bounds(stored)
            slab = max(1, 1_000_000 // complete.size)
            for start in range(0, len(hours), slab):
                selection = slice(start, start + slab)
                values, missing = hourly._temperature_block(data, stored, bounds, selection)
                complete &= ~missing.any(axis=0)[np.ix_(iy, ix)]
                for hour, plane, mask in zip(hours[selection], values, missing):
                    normalized = plane[np.ix_(iy, ix)].astype("<f8")
                    normalized[mask[np.ix_(iy, ix)]] = np.nan
                    fingerprint = hashlib.sha256(normalized.tobytes()).digest()
                    if fingerprints.setdefault(hour, fingerprint) != fingerprint:
                        raise ValueError("conflicting overlapping UTC hour")
            chunks.append((path, digest, hours, y, x))
    if grid is None:
        raise ValueError("at least one raw asset is required")
    return chunks, sorted(fingerprints), grid, complete


def _station_mapping(station, latitudes, longitudes):
    if not isinstance(station, Mapping):
        station = {}
    source = station.get("coordinate_source")
    if not isinstance(source, str) or not source.strip():
        source = None
    record = dict(coordinate_source=source, status="unresolved", cell=None, distance_km=None)
    cause = station.get("unresolved_cause")
    if isinstance(cause, str) and cause.strip():
        return dict(record, cause=cause)
    lat, lon = station.get("latitude"), station.get("longitude")
    if (source is None
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in (lat, lon))
            or not -90 <= lat <= 90 or not -180 <= lon <= 180):
        return dict(record, cause="missing_or_invalid_coordinate_metadata")
    if not len(latitudes):
        return dict(record, cause="no_complete_land_cell")
    # Great-circle distance on the IUGG mean-radius sphere. Row-major candidates
    # are sorted by (latitude, longitude), which also breaks exact distance ties.
    a = (np.sin(np.deg2rad(latitudes - lat) / 2) ** 2 + np.cos(np.deg2rad(lat))
         * np.cos(np.deg2rad(latitudes)) * np.sin(np.deg2rad(longitudes - lon) / 2) ** 2)
    index = np.argmin(a)
    return dict(record, status="mapped", cause=None,
                cell=[float(latitudes[index]), float(longitudes[index])],
                distance_km=float(2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(a[index], 0, 1)))))


def extract_hourly_temperature(paths, stations=None, *, frozen_mapping=None, include_provenance=False):
    """Freeze a mapping or apply an already admitted mapping to immutable regional chunks.

    Supply station IDs mapped to latitude, longitude and coordinate_source, or
    reuse the returned JSON mapping (including unresolved stations). Replay must
    include all original raw bytes. An extension gets its own asset version.
    Completeness is across every observed hour of the freeze window. The UTC
    axis omits absent hours, and missing values in frozen cells remain null.
    With include_provenance, freeze each station's series identities and return
    the selected latitude/longitude indices in each source's native axis order.
    """
    if (stations is None) == (frozen_mapping is None):
        raise ValueError("supply stations or an admitted frozen mapping")
    chunks, hours, (ys, xs), complete = _scan(map(Path, paths))
    hashes = sorted({chunk[1] for chunk in chunks})
    if frozen_mapping is None:
        rows, cols = np.nonzero(complete)
        candidates = ys[rows], xs[cols]
        records = {key: _station_mapping(station, *candidates) for key, station in stations.items()}
        if include_provenance:
            for key, station in stations.items():
                records[key].update(physical_series_id=station["physical_series_id"],
                                    reference_series_id=station["reference_series_id"])
        mapping = dict(policy="nearest_complete_haversine_6371.0088_km",
                       raw_hashes=hashes, stations=records)
        mapping["mapping_version"] = _identity(mapping)
    else:
        mapping = dict(frozen_mapping)
        version = mapping.pop("mapping_version")
        if _identity(mapping) != version:
            raise ValueError("frozen mapping version mismatch")
        if not set(mapping["raw_hashes"]).issubset(hashes):
            raise ValueError("missing original raw asset for replay")
        mapping["mapping_version"] = version
        records = mapping["stations"]

    # Read just the distinct selected cells in the second pass. Keep the mapping
    # fixed even if later hours make another cell more complete.
    cells = {tuple(r["cell"]) for r in records.values() if r["status"] == "mapped"}
    series = {cell: np.full(len(hours), np.nan) for cell in cells}
    source_indices = {}
    for path, digest, clock, y, x in chunks:
        with hourly._open_temperature(path) as (ds, encoded, _):
            data, *_ = hourly._temperature_axes(ds)
            stored = encoded["t2m"].transpose(*data.dims)
            bounds = hourly._storage_bounds(stored)
            times = np.searchsorted(hours, clock)
            for cell in cells:
                row, col = np.flatnonzero(y == cell[0]), np.flatnonzero(x == cell[1])
                if not row.size or not col.size:
                    raise ValueError("frozen cell is outside the regional grid")
                if include_provenance:
                    source_indices.setdefault(cell, {})[digest] = [int(row[0]), int(col[0])]
                values, missing = hourly._temperature_block(
                    data, stored, bounds, (slice(None), int(row[0]), int(col[0])))
                series[cell][times] = np.where(missing, np.nan, values.astype(float) - 273.15)
        if compute_manifest_hash(path) != digest:
            raise ValueError("raw asset changed during extraction")

    temperatures = {}
    for key, record in records.items():
        if record["status"] == "mapped":
            temperatures[key] = [float(v) if np.isfinite(v) else None for v in series[tuple(record["cell"])]]
        else:
            temperatures[key] = [None] * len(hours)
    result = dict(asset_version=_identity([hashes, mapping["mapping_version"]]), raw_hashes=hashes, mapping=mapping,
                  utc=[hourly._iso(hour) for hour in hours], era_raw_c=temperatures)
    if include_provenance:
        result["source_indices"] = {key: source_indices.get(tuple(record["cell"] or ()), {})
                                    for key, record in records.items()}
    return result


_HOUR = timedelta(hours=1)


def _utc(stamp):
    if isinstance(stamp, str):
        stamp = datetime.fromisoformat(stamp)
    if not isinstance(stamp, datetime) or stamp.utcoffset() is None:
        raise ValueError("supply a timezone-aware timestamp")
    return stamp.astimezone(UTC)


def _floor_hour(stamp):
    return stamp.replace(minute=0, second=0, microsecond=0)


def align_hourly_temperature(hourly_utc, era_raw_c, query_utc, *, cadence_minutes,
                             convention, replay=False, correction=None):
    """Align one station's extracted Celsius series to aware ISO timestamps or datetimes.

    The cadence is a positive integer in minutes. In v6 replay, instant and
    left_mean requests both require contiguous raw support through t + cadence.
    An optional correction(utc_datetime) returns the additive Celsius residual
    at a supported query. Output arrays retain query order and repeated requests.
    """
    if convention not in ("instant", "left_mean", "end_mean"):
        raise ValueError("unknown alignment convention")
    if not isinstance(replay, bool):
        raise ValueError("replay must be boolean")
    if replay and convention == "end_mean":
        raise ValueError("v6 replay supports instant and left_mean")
    if isinstance(cadence_minutes, bool) or not isinstance(cadence_minutes, int) or cadence_minutes <= 0:
        raise ValueError("cadence_minutes must be a positive integer")
    cadence = timedelta(minutes=cadence_minutes)
    samples = {}
    for stamp, value in zip(hourly_utc, era_raw_c, strict=True):
        hour = _utc(stamp)
        if hour != _floor_hour(hour) or hour in samples:
            raise ValueError("expected unique whole UTC hours")
        if value is not None and np.isinf(value):
            raise ValueError("infinite hourly temperature")
        samples[hour] = None if value is None or np.isnan(value) else float(value)
    hours = sorted(samples)

    def support(begin, end, through):
        if not hours or begin < hours[0] or end > hours[-1]:
            return "outside_hourly_range"
        first = _floor_hour(begin)
        last = _floor_hour(through)
        if last < through:
            last += _HOUR
        if samples.get(first) is None or samples.get(last) is None:
            return "missing_endpoint"
        inside = hours[bisect_right(hours, first):bisect_left(hours, last)]
        if (len(inside) < (last - first) // _HOUR - 1
                or any(samples[hour] is None for hour in inside)):
            return "missing_internal_hour"
        return None

    def interpolate(stamp):
        left = _floor_hour(stamp)
        if stamp == left:
            return samples[left]
        fraction = (stamp - left) / _HOUR
        return samples[left] + fraction * (samples[left + _HOUR] - samples[left])

    result = dict(convention=convention, cadence_minutes=cadence_minutes, replay=replay,
                  utc=[], era_raw_c=[], E_c=[], unavailable_cause=[])
    for query in query_utc:
        stamp = _utc(query)
        begin = stamp - cadence if convention == "end_mean" else stamp
        end = stamp + cadence if convention == "left_mean" else stamp
        cause = support(begin, end, stamp + cadence if replay else end)
        raw = corrected = None
        if cause is None:
            raw = interpolate(begin)
            if begin != end:
                # Integrate each linear segment separately, including partial hours.
                knots = [begin, *hours[bisect_right(hours, begin):bisect_left(hours, end)], end]
                values = [interpolate(knot) for knot in knots]
                raw = sum((values[i] + values[i + 1]) * 0.5 * ((right - left) / cadence)
                          for i, (left, right) in enumerate(zip(knots, knots[1:])))
            corrected = raw if correction is None else raw + correction(stamp)
        result["utc"].append(stamp.isoformat().replace("+00:00", "Z"))
        result["era_raw_c"].append(raw)
        result["E_c"].append(corrected)
        result["unavailable_cause"].append(cause)
    return result


_CORRECTION_ORIGIN = datetime(2024, 1, 1, tzinfo=UTC)
_YEAR_DAYS = 365.2425
_COEFFICIENT_COUNT = {"raw": 0, "constant": 1, "seasonal": 3}


def _design(stamps, kind):
    intercept = np.ones(len(stamps), dtype=np.float64)
    if kind == "constant":
        return intercept[:, None]
    days = np.array([(stamp - _CORRECTION_ORIGIN).total_seconds() / 86400 for stamp in stamps],
                    dtype=np.float64)
    phase = 2 * np.pi * ((days % _YEAR_DAYS) / _YEAR_DAYS)
    return np.column_stack((intercept, np.sin(phase), np.cos(phase)))


def _fit_coefficients(stamps, residual, kind):
    """Return coefficients in intercept/sine/cosine order, or the feasibility failure."""
    size = _COEFFICIENT_COUNT[kind]
    if size == 0:
        return [], None
    if len(stamps) < size:
        return None, "insufficient_pairs"
    design = _design(stamps, kind)
    normal = design.T @ design
    tol = 1e-9 * max(1.0, np.max(np.abs(normal)))
    if np.linalg.matrix_rank(normal, tol=tol) != size:
        return None, "rank_deficient"
    if np.linalg.cond(normal) > 1e10:
        return None, "ill_conditioned"
    coefficients = np.linalg.solve(normal, design.T @ residual)
    if not np.isfinite(coefficients).all():
        raise ValueError("nonfinite correction coefficients")
    return coefficients.tolist(), None


def _utc_text(stamp):
    return stamp.isoformat().replace("+00:00", "Z")


def _required_id(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must identify the supplied data")


def _temperatures(values):
    return np.ma.asarray(values, dtype=np.float64).filled(np.nan)


def _row_mask(values, size):
    mask = np.ma.asarray(values).filled(False)
    if mask.shape != (size,) or (size and mask.dtype.kind != "b"):
        raise ValueError("expected one boolean mask entry per timestamp")
    return mask.astype(bool, copy=False)


def fit_correction(target_id, requested_kind, timestamps, era_raw_c, original_reference_c, *,
                   original_value_id, authenticated, permitted, reduced_block=False):
    """Fit an explicitly frozen kind on one target's admitted, paired original values.

    The caller identifies the original reference vector and supplies its truth and
    permission masks in timestamp order. In a reduced block, permitted must already
    incorporate the additional exclusion. Month numbers describe actual UTC coverage.
    """
    _required_id(target_id, "target_id")
    _required_id(original_value_id, "original_value_id")
    if requested_kind not in _COEFFICIENT_COUNT or not isinstance(reduced_block, bool):
        raise ValueError("expected an explicit correction kind and boolean reduced_block")
    stamps = [_utc(t) for t in timestamps]
    if len(set(stamps)) != len(stamps):
        raise ValueError("duplicate fit timestamp")
    raw = _temperatures(era_raw_c)
    original = _temperatures(original_reference_c)
    truth = _row_mask(authenticated, len(stamps))
    allowed = _row_mask(permitted, len(stamps))
    if any(a.shape != (len(stamps),) for a in (raw, original)):
        raise ValueError("expected one value and mask entry per timestamp")
    pairs = np.flatnonzero(truth & allowed & np.isfinite(raw) & np.isfinite(original))
    dates = [stamps[i] for i in pairs]
    residual = original[pairs] - raw[pairs]
    effective = requested_kind
    coefficients, reason = _fit_coefficients(dates, residual, effective)
    if reason:
        effective = "constant" if requested_kind == "seasonal" and dates and not reduced_block else "raw"
        coefficients, _ = _fit_coefficients(dates, residual, effective)
    rows = [(_utc_text(stamps[i]), float(raw[i]), float(original[i])) for i in pairs]
    record = dict(scope="evaluation" if reduced_block else "application",
                  target_id=target_id, original_value_id=original_value_id,
                  requested_kind=requested_kind, effective_kind=effective,
                  coefficients=coefficients, reason=reason, reduced_block=reduced_block,
                  pair_count=len(dates), fit_start_utc=_utc_text(min(dates)) if dates else None,
                  fit_end_utc=_utc_text(max(dates)) if dates else None,
                  fit_months_utc=sorted({t.month for t in dates}), fit_rows_id=_identity(rows))
    return dict(record, calibration_id=_identity(record))


def _corrected_values(stamps, raw, kind, coefficients):
    return raw if kind == "raw" else raw + _design(stamps, kind) @ coefficients


def apply_correction(target_id, query_utc, era_raw_c, fit, *, calibration_id, expected_scope="application"):
    """Apply a caller-admitted saved fit to aligned Celsius at the native query times.

    calibration_id is the expected identity from the caller's artifact binding.
    Out-of-fit-period flags are null for a raw policy with no paired support.
    """
    _required_id(target_id, "target_id")
    record = dict(fit)
    if record.pop("calibration_id", None) != calibration_id or _identity(record) != calibration_id:
        raise ValueError("correction artifact identity mismatch")
    # Older saved fits distinguish reduced evaluation blocks with a boolean.
    legacy_scope = "evaluation" if record.get("reduced_block") else "application"
    if expected_scope not in ("application", "evaluation") or record.get("scope", legacy_scope) != expected_scope:
        raise ValueError("correction scope mismatch")
    if expected_scope == "evaluation" and "exclusions_id" not in record:
        raise ValueError("evaluation requires a bound exclusion context")
    if record["target_id"] != target_id:
        raise ValueError("correction target mismatch")
    kind = record["effective_kind"]
    coefficients = np.asarray(record["coefficients"], dtype=np.float64)
    if (kind not in _COEFFICIENT_COUNT or coefficients.shape != (_COEFFICIENT_COUNT[kind],)
            or not np.isfinite(coefficients).all()):
        raise ValueError("invalid saved correction coefficients")
    stamps = [_utc(t) for t in query_utc]
    raw = _temperatures(era_raw_c)
    if raw.shape != (len(stamps),) or np.any(np.isinf(raw)):
        raise ValueError("expected one aligned Celsius value per query")
    first, last = record["fit_start_utc"], record["fit_end_utc"]
    if record["pair_count"] == 0:
        if kind != "raw" or first is not None or last is not None:
            raise ValueError("inconsistent empty fit support")
        outside = [None] * len(stamps)
    else:
        first, last = _utc(first), _utc(last)
        if first > last or record["pair_count"] < max(1, _COEFFICIENT_COUNT[kind]):
            raise ValueError("invalid fit support")
        outside = [not first <= stamp <= last for stamp in stamps]
    corrected = _corrected_values(stamps, raw, kind, coefficients)
    return dict(target_id=target_id, calibration_id=calibration_id, scope=expected_scope,
                utc=list(map(_utc_text, stamps)),
                E_c=[None if np.isnan(v) else float(v) for v in corrected], out_of_fit_period=outside)


def _physical_sources(aliases):
    sources = dict(aliases)
    for physical in aliases.values():
        _required_id(physical, "physical source")
        if sources.setdefault(physical, physical) != physical:
            raise ValueError("aliases must identify physical sources directly")
    return sources


def reference_permissions(reference_id, timestamps, *, physical_sources, parents,
                          confirmation, outer_block, inner_block):
    """Return a boolean permission vector and digest of the physical exclusions.

    physical_sources maps each series/alias directly to its physical source. Keys
    in the three exclusion sets and the row-level parents graph are (source, UTC).
    A parents entry maps a child key to its immediate parent keys, whose times may
    differ. The caller supplies known lineage across all affected series.
    """
    _required_id(reference_id, "reference_id")
    sources = _physical_sources(physical_sources)

    def key(row):
        source, stamp = row
        if source not in sources:
            raise ValueError("missing physical source identity")
        return sources[source], _utc_text(_utc(stamp))

    groups = [sorted({key(row) for row in rows}) for rows in (confirmation, outer_block, inner_block)]
    children = {}
    for child, ancestors in parents.items():
        child_key = key(child)
        for parent in ancestors:
            children.setdefault(key(parent), set()).add(child_key)
    hidden = set().union(*groups)
    pending = list(hidden)
    while pending:
        for child in children.get(pending.pop(), ()):
            if child not in hidden:
                hidden.add(child)
                pending.append(child)
    if reference_id not in sources:
        raise ValueError("missing physical source identity")
    source = sources[reference_id]
    mask = [(source, _utc_text(_utc(t))) not in hidden for t in timestamps]
    return np.array(mask, dtype=bool), _identity([groups, sorted(hidden)])


def correction_context(target_id, reference_id, timestamps, era_raw_c, original_reference_c, *,
                       original_value_id, source_id, grid_id, alignment_id, scope, policy,
                       authenticated, fit_rows, choice_rows, physical_sources, parents,
                       confirmation, outer_block, inner_block):
    """Fit a frozen kind or select by pooled development-row MAE for one context.

    Fit and choice masks are caller permissions on the same reference timestamp
    axis. Physical exclusions further restrict both. Supply policy='development_mae'
    only in evaluation. An inner block triggers a direct reduced fit for each kind.
    The returned calibration_id binds the selected fit and its permitted evidence.
    """
    for name, value in (("source_id", source_id), ("grid_id", grid_id), ("alignment_id", alignment_id)):
        _required_id(value, name)
    selecting = policy == "development_mae"
    if scope not in ("application", "evaluation") or (selecting and scope != "evaluation"):
        raise ValueError("development selection requires evaluation scope")
    if not selecting and policy not in _COEFFICIENT_COUNT:
        raise ValueError("unknown correction policy")
    stamps = [_utc(t) for t in timestamps]
    outer_block, inner_block = tuple(outer_block), tuple(inner_block)
    if scope != "evaluation" and (outer_block or inner_block):
        raise ValueError("artificial blocks require evaluation scope")
    permitted, exclusions_id = reference_permissions(
        reference_id, stamps, physical_sources=physical_sources, parents=parents,
        confirmation=confirmation, outer_block=outer_block, inner_block=inner_block)
    fit_allowed = permitted & _row_mask(fit_rows, len(stamps))
    choice_allowed = permitted & _row_mask(choice_rows, len(stamps))
    truth = _row_mask(authenticated, len(stamps))
    raw, original = _temperatures(era_raw_c), _temperatures(original_reference_c)
    if raw.shape != (len(stamps),) or original.shape != raw.shape:
        raise ValueError("expected paired temperature vectors")
    choice = np.flatnonzero(choice_allowed & truth & np.isfinite(raw) & np.isfinite(original))
    dates = [stamps[i] for i in choice]
    evidence = [(_utc_text(stamps[i]), float(raw[i]), float(original[i])) for i in choice]
    kinds = (policy,)
    if selecting:
        kinds = ("raw", "constant", "seasonal") if dates else ("raw",)
    fits, scores = {}, {}
    for kind in kinds:
        fit = fit_correction(target_id, kind, stamps, raw, original, original_value_id=original_value_id,
                             authenticated=truth, permitted=fit_allowed, reduced_block=bool(inner_block))
        fits[kind] = fit
        if selecting and dates:
            predicted = _corrected_values(dates, raw[choice], fit["effective_kind"], fit["coefficients"])
            scores[kind] = float(np.mean(np.abs(original[choice] - predicted)))
    selected = min(scores, key=scores.get) if scores else kinds[0]
    record = dict(fits[selected])
    del record["calibration_id"]
    record.update(scope=scope, reference_id=reference_id,
                  physical_reference_id=physical_sources.get(reference_id, reference_id),
                  source_id=source_id, grid_id=grid_id, alignment_id=alignment_id,
                  policy=policy, exclusions_id=exclusions_id, choice_rows_id=_identity(evidence),
                  fit_permission_id=_identity([_utc_text(t) for t, use in zip(stamps, fit_allowed) if use]),
                  choice_permission_id=_identity([_utc_text(t) for t, use in zip(stamps, choice_allowed) if use]),
                  choice_count=len(dates), choice_mae=scores,
                  choice_reason="unvalidated_no_development_truth" if selecting and not dates else None)
    return dict(record, calibration_id=_identity(record))


def _reference_anchors(reference, stamps, allowed, reference_id, physical_sources, parents):
    """Keep only permissible supplied cells. Truth is independent of source presence."""
    anchors, missing = {}, {}
    if reference is None:
        return anchors, missing
    _required_id(reference["source_id"], "reference source_id")
    values = _temperatures(reference["values_c"])
    present = _row_mask(reference["source_present"], len(stamps))
    truth = _row_mask(reference["authenticated"], len(stamps))
    admitted = _row_mask(reference["permitted"], len(stamps))
    if values.shape != (len(stamps),) or len(set(stamps)) != len(stamps):
        raise ValueError("expected one reference value per unique timestamp")
    # A copy or derivative of a later prediction or a denied supplied cell
    # cannot become a fresh anchor merely because it has another timestamp.
    kinds = tuple(reference["kind"])
    forbidden = [(reference_id, stamp) for stamp, kind, use in zip(stamps, kinds, admitted, strict=True)
                 if kind == "prediction" or not use]
    if parents and forbidden:
        clean, _ = reference_permissions(reference_id, stamps, physical_sources=physical_sources,
                                         parents=parents, confirmation=forbidden, outer_block=(), inner_block=())
        allowed = allowed & clean
    for i, (stamp, kind, origin) in enumerate(zip(stamps, kinds, reference["origin"], strict=True)):
        if kind == "prediction":
            missing[stamp] = "prediction_not_admitted"
        elif not (allowed[i] and admitted[i]):
            missing[stamp] = "excluded_reference"
        elif not present[i]:
            missing[stamp] = "reference_source_absent"
        elif not np.isfinite(values[i]):
            missing[stamp] = "missing_reference_value"
        else:
            if kind != "supplied":
                raise ValueError("unknown reference value kind")
            _required_id(origin, "supplied reference origin")
            parent = dict(source_id=reference["source_id"], utc=_utc_text(stamp), origin=origin,
                          source_present=True, authenticated=bool(truth[i]))
            anchors[stamp] = float(values[i]), parent
    return anchors, missing


def _feature_era(era, target_id, instants, scope, physical_reference, exclusions_id, has_exclusions):
    """Align and apply the admitted E fit, including at the native lag instants."""
    if era is None:
        return {stamp: (None, dict(source_utc=_utc_text(stamp), origin="unavailable",
                                   cause="missing_era", parents=[])) for stamp in instants}
    fit = era["fit"]
    for field in ("source_id", "grid_id", "alignment_id"):
        if field in fit and era.get(field) != fit[field]:
            raise ValueError(f"ERA correction {field} mismatch")
    if "physical_reference_id" in fit and fit["physical_reference_id"] != physical_reference:
        raise ValueError("ERA correction reference mismatch")
    if ("exclusions_id" in fit or has_exclusions or scope == "evaluation") and fit.get("exclusions_id") != exclusions_id:
        raise ValueError("ERA correction exclusion context mismatch")
    aligned = align_hourly_temperature(era["hourly_utc"], era["era_raw_c"], instants,
                                       cadence_minutes=era["cadence_minutes"], convention=era["convention"],
                                       replay=era.get("replay", False))
    applied = apply_correction(target_id, instants, aligned["era_raw_c"], fit,
                               calibration_id=era["calibration_id"], expected_scope=scope)
    result = {}
    for stamp, value, cause in zip(instants, applied["E_c"], aligned["unavailable_cause"], strict=True):
        when = _utc_text(stamp)
        lineage = dict(source_utc=when, origin="ERA" if value is not None else "unavailable",
                       cause=cause, parents=[dict(utc=when, calibration_id=applied["calibration_id"])])
        result[stamp] = value, lineage
    return result


def temperature_features(target_id, reference_id, query_utc, *, panel, scope, physical_sources, parents,
                         confirmation, outer_block, inner_block, reference=None, era=None):
    """Build the panel's permitted temperature columns on an irregular UTC query grid.

    reference supplies source_id, utc, values_c, source_present, authenticated,
    permitted, kind (supplied or prediction) and the caller's actual origin.
    LIN requires two permitted finite supplied anchors at most three elapsed hours
    apart, inclusively. An interpolated value or an ERA fallback is never an anchor.
    era supplies one station's extracted hourly_utc/era_raw_c, cadence_minutes,
    convention, optional replay, the admitted fit and calibration_id, and the
    source_id, grid_id and alignment_id bound by a scoped fit.
    """
    if panel not in ("C0", "C1", "C2", "C3", "C4") or scope not in ("application", "evaluation"):
        raise ValueError("unknown temperature panel or scope")
    confirmation, outer_block, inner_block = tuple(confirmation), tuple(outer_block), tuple(inner_block)
    if scope != "evaluation" and (outer_block or inner_block):
        raise ValueError("artificial blocks require evaluation scope")
    _required_id(target_id, "target_id")
    queries = [_utc(t) for t in query_utc]
    result = dict(target_id=target_id, reference_id=reference_id, scope=scope, panel=panel,
                  utc=list(map(_utc_text, queries)), lineage={}, omitted={})
    if panel == "C0":
        return result
    sources = _physical_sources(physical_sources)
    if target_id not in sources or reference_id not in sources:
        raise ValueError("missing physical source identity")
    use_e = panel in ("C1", "C3", "C4")
    offsets = {"T_c": 0} if panel in ("C2", "C3", "C4") else {}
    if panel in ("C3", "C4"):
        offsets.update(T_lag1h_c=1, T_lag24h_c=24)
    if sources[target_id] == sources[reference_id]:
        result["omitted"] = dict.fromkeys(offsets, "self_or_alias_reference")
        offsets = {}
    stamps = [_utc(t) for t in reference["utc"]] if offsets and reference is not None else []
    parents = {child: tuple(ancestors) for child, ancestors in parents.items()}
    allowed, exclusions_id = reference_permissions(reference_id, stamps, physical_sources=sources,
                                                  parents=parents, confirmation=confirmation,
                                                  outer_block=outer_block, inner_block=inner_block)
    hours_needed = {0, *offsets.values()}
    needed = sorted({q - h * _HOUR for q in queries for h in hours_needed})
    e = {}
    if use_e:
        e = _feature_era(era, target_id, needed, scope, sources[reference_id], exclusions_id,
                         bool(confirmation or outer_block or inner_block))
        result["E_c"] = [e[q][0] for q in queries]
        result["lineage"]["E_c"] = [e[q][1] for q in queries]
    if not offsets:
        return result
    anchors, missing = _reference_anchors(reference, stamps, allowed, reference_id, sources, parents)
    dates = sorted(anchors)

    def complete(stamp):
        when = _utc_text(stamp)
        if stamp in anchors:
            value, parent = anchors[stamp]
            return value, dict(source_utc=when, origin="supplied", parents=[parent], cause=None)
        pos = bisect_left(dates, stamp)
        cause = "no_bracketing_reference"
        if 0 < pos < len(dates):
            left, right = dates[pos - 1], dates[pos]
            if right - left <= 3 * _HOUR:
                a, parent_a = anchors[left]
                b, parent_b = anchors[right]
                value = a + (b - a) * ((stamp - left) / (right - left))
                return value, dict(source_utc=when, origin="LIN", parents=[parent_a, parent_b], cause=None)
            cause = "reference_gap_over_3h"
        if use_e and e[stamp][0] is not None:
            return e[stamp]
        lineage = dict(source_utc=when, origin="unavailable", parents=[], cause=missing.get(stamp, cause))
        if use_e:
            lineage["era_cause"] = e[stamp][1]["cause"]
        return None, lineage

    completed = {stamp: complete(stamp) for stamp in needed}
    for feature, hours in offsets.items():
        rows = [completed[q - hours * _HOUR] for q in queries]
        result[feature] = [value for value, _ in rows]
        result["lineage"][feature] = [lineage for _, lineage in rows]
    result["T_origin"] = [lineage["origin"] for lineage in result["lineage"]["T_c"]]
    return result
