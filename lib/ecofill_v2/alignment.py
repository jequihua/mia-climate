"""Align geographically extracted Celsius values on each admitted native grid."""

from .profiles import utc_ns


HOUR_NS = 3_600_000_000_000


def _interpolate(samples, stamp):
    hour, offset = divmod(stamp, HOUR_NS)
    if offset == 0:
        return samples[hour]
    return samples[hour] + (samples[hour + 1] - samples[hour]) * (offset / HOUR_NS)


def _value(samples, bounds, stamp, duration, convention):
    end = stamp + duration
    if bounds is None or stamp < bounds[0] or end > bounds[1]:
        return None, "outside_raw_coverage"
    first = stamp // HOUR_NS
    needed_through = stamp if convention == "instant" else end
    last = -(-needed_through // HOUR_NS)
    if any(samples.get(hour) is None for hour in range(first, last + 1)):
        return None, "raw_missing"

    left = stamp
    left_value = _interpolate(samples, left)
    if convention == "instant":
        return left_value, "available"
    # Each hourly segment is linear, including the partial first and last segments.
    mean = 0.0
    for hour in range(first + 1, last + 1):
        right = min(hour * HOUR_NS, end)
        right_value = _interpolate(samples, right)
        mean += (left_value + right_value) * 0.5 * ((right - left) / duration)
        left, left_value = right, right_value
    return mean, "available"


def _align_profile(profile, kind, extraction, hours):
    series_field = kind + "_series_id"
    mapping_id = profile["mapping_id"]
    identity = {series_field: profile[series_field], "mapping_id": mapping_id}
    mapping = extraction["mapping_records"].get(mapping_id) if extraction is not None else None
    if mapping is not None:
        binding = "physical_series_id" if kind == "target" else "reference_series_id"
        if mapping[binding] != profile[binding]:
            raise ValueError(f"{binding} differs from mapping {mapping_id}")
    mapped = mapping is not None and mapping["status"] == "mapped"
    samples = dict(zip(hours, extraction["era_raw_c"][mapping_id], strict=True)) if mapped else {}
    bounds = (hours[0] * HOUR_NS, hours[-1] * HOUR_NS) if hours else None
    duration = profile["cadence_minutes"] * 60 * 10**9
    row_identity = identity.copy()
    if kind == "target":
        row_identity["calibration_id"] = profile["calibration_id"]
    requested = profile["required_utc_ns"]
    rows, actual, holes = [], [], []
    for stamp in requested:
        if mapped:
            raw, availability = _value(samples, bounds, stamp, duration, profile["timestamp_convention"])
        elif extraction is None:
            raw, availability = None, "outside_raw_coverage"
        else:
            raw, availability = None, "mapping_unavailable"
        rows.append(dict(row_identity, timestamp_utc=stamp, era_raw_c=raw, availability=availability))
        if raw is None:
            holes.append(stamp)
        else:
            actual.append(stamp)
    coverage = dict(identity, requested_utc_ns=list(requested), actual_utc_ns=actual, holes_utc_ns=holes,
                    requested_count=len(requested), actual_count=len(actual),
                    requested_start_utc_ns=requested[0], requested_end_utc_ns=requested[-1],
                    actual_start_utc_ns=actual[0] if actual else None, actual_end_utc_ns=actual[-1] if actual else None)
    return rows, coverage


def align_grids(request, extractions, mapping_regions):
    """Emit every admitted key, reporting holes against its own profile.

    Pass extractions for regions with qualified raw assets. Regions without any
    assets retain their requested keys with outside_raw_coverage. UTC arithmetic
    stays in integer nanoseconds until evaluating the piecewise-linear curve.
    """
    hours_by_region = {
        region: [utc_ns(stamp) // HOUR_NS for stamp in extraction["utc"]]
        for region, extraction in extractions.items()
    }
    result = {}
    for kind in ("target", "reference"):
        rows, coverage = [], []
        for profile in request[kind + "_profiles"]:
            region = mapping_regions[profile["mapping_id"]]
            profile_rows, record = _align_profile(profile, kind, extractions.get(region), hours_by_region.get(region, ()))
            rows.extend(profile_rows)
            coverage.append(record)
        result[kind + "_rows"] = rows
        result[kind + "_coverage"] = coverage
    return result
