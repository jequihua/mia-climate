"""V2 Parquet core columns, exact UTC keys and per-profile coverage."""

import math
from collections import Counter, defaultdict
from datetime import timedelta
from numbers import Integral, Real

import pyarrow as pa

from .profiles import check_native_cadence, identifier, utc_ns


_STAMP_TYPE = pa.timestamp("ns", tz="UTC")
_RAW = pa.field("era_raw_c", pa.float64())
_STAMP = pa.field("timestamp_utc", _STAMP_TYPE, nullable=False)
_MAPPING = pa.field("mapping_id", pa.string(), nullable=False)
_AVAILABILITY = pa.field("availability", pa.string(), nullable=False)
_SCHEMAS = {
    "target": pa.schema([
        pa.field("target_series_id", pa.string(), nullable=False), _STAMP, _RAW,
        pa.field("E_c", pa.float64()), _MAPPING,
        pa.field("calibration_id", pa.string(), nullable=False), _AVAILABILITY,
    ]),
    "reference": pa.schema([
        pa.field("reference_series_id", pa.string(), nullable=False), _STAMP, _RAW, _MAPPING, _AVAILABILITY,
    ]),
}
_RAW_CODES = {"available", "mapping_unavailable", "outside_raw_coverage", "raw_missing"}


def as_table(data, kind):
    """Build a typed table from prepared rows, or retain an existing Arrow encoding."""
    schema = _SCHEMAS[kind]
    if isinstance(data, pa.Table):
        return data
    rows = list(data)
    for row in rows:
        stamp = row["timestamp_utc"]
        if (isinstance(stamp, bool) or not isinstance(stamp, Integral)
                or not -(2**63) <= int(stamp) < 2**63):
            raise ValueError("prepared timestamp_utc must be exact int64 nanoseconds")
        for field in schema:
            value = row[field.name]
            if pa.types.is_string(field.type):
                identifier(value, field.name)
            elif pa.types.is_floating(field.type) and value is not None:
                # Convert numpy integers to Python integers before comparing:
                # numpy's mixed comparison can round the integer operand.
                exact = int(value) if isinstance(value, Integral) else value
                if (isinstance(value, bool) or not isinstance(value, Real)
                        or not math.isfinite(value) or float(value) != exact):
                    raise ValueError(f"{field.name} must be losslessly representable as float64")
    table = pa.Table.from_pylist(rows, schema=schema)
    extra_names = dict.fromkeys(name for row in rows for name in row if name not in schema.names)
    for name in extra_names:
        table = table.append_column(name, pa.array([row.get(name) for row in rows]))
    return table


def _utc_type(arrow_type):
    if not pa.types.is_timestamp(arrow_type) or arrow_type.tz is None:
        return False
    if arrow_type.tz in ("UTC", "Z", "+00:00", "-00:00"):
        return True
    # A variable-offset zone can happen to match UTC at a particular instant.
    # Query the zone's fixed offset without supplying a date.
    zone = pa.scalar(0, type=pa.timestamp("s", tz=arrow_type.tz)).as_py().tzinfo
    return zone.utcoffset(None) == timedelta(0)


def _column(table, field):
    if table.column_names.count(field.name) != 1:
        raise ValueError(f"expected exactly one {field.name} column")
    values = table.column(field.name)
    if not field.nullable and values.null_count:
        raise ValueError(f"null {field.name}")
    if pa.types.is_timestamp(field.type):
        if not _utc_type(values.type):
            raise ValueError("timestamp_utc requires an Arrow UTC timestamp")
        # Arrow checks overflow in the unit conversion. Stay in integer space
        # through Python materialization, including the two int64 endpoints.
        values = values.cast(_STAMP_TYPE, safe=True).cast(pa.int64())
    elif pa.types.is_floating(field.type):
        if not pa.types.is_floating(values.type):
            raise ValueError(f"{field.name} requires floating data")
        values = values.cast(pa.float64(), safe=True)
    elif not (pa.types.is_string(values.type) or pa.types.is_large_string(values.type)
              or pa.types.is_string_view(values.type)):
        raise ValueError(f"{field.name} requires string data")
    return values.to_pylist()


def read_rows(table, kind):
    """Validate core fields by name and return their normalized, row-preserving values."""
    schema = _SCHEMAS[kind]
    columns = [_column(table, field) for field in schema]
    target = kind == "target"
    codes = _RAW_CODES | {"correction_unavailable"} if target else _RAW_CODES
    seen = set()
    rows = []
    for values in zip(*columns, strict=True):
        row = dict(zip(schema.names, values, strict=True))
        for field in schema:
            if pa.types.is_string(field.type):
                identifier(row[field.name], field.name)
        key = ((row["target_series_id"], row["timestamp_utc"]) if target else
               (row["reference_series_id"], row["mapping_id"], row["timestamp_utc"]))
        if key in seen:
            raise ValueError(f"duplicate {kind} key {key}")
        seen.add(key)
        code = row["availability"]
        if code not in codes:
            raise ValueError(f"unknown {kind} availability {code}")
        raw, corrected = row["era_raw_c"], row.get("E_c")
        if any(value is not None and not math.isfinite(value) for value in (raw, corrected)):
            raise ValueError(f"nonfinite temperature at {key}")
        if code != "correction_unavailable" and (raw is not None) != (code == "available"):
            raise ValueError(f"raw presence conflicts with {code} at {key}")
        if target and (corrected is not None) != (code == "available"):
            raise ValueError(f"E presence conflicts with {code} at {key}")
        rows.append(row)
    return rows


def _coverage_record(identity, stamps, rows, value_field):
    actual = [r["timestamp_utc"] for r in rows if r[value_field] is not None]
    holes = [r["timestamp_utc"] for r in rows if r[value_field] is None]
    return dict(identity, requested_utc_ns=stamps, actual_utc_ns=actual, holes_utc_ns=holes,
                requested_count=len(stamps), actual_count=len(actual),
                requested_start_utc_ns=stamps[0], requested_end_utc_ns=stamps[-1],
                actual_start_utc_ns=actual[0] if actual else None, actual_end_utc_ns=actual[-1] if actual else None)


def coverage(manifest, target_rows, reference_rows):
    """Check normalized rows against the manifest and recompute the validation counts."""
    result = dict(raw_coverage=[], query_coverage=[], reference_coverage=[], unavailable_counts={})
    for kind, rows in (("target", target_rows), ("reference", reference_rows)):
        series_field = kind + "_series_id"
        groups = defaultdict(list)
        for row in rows:
            groups[(row[series_field], row["mapping_id"])].append(row)
        counts = Counter(r["availability"] for r in rows if r["availability"] != "available")
        result["unavailable_counts"][kind] = dict(counts)
        span = "model_support" if kind == "target" else "support"
        seen_ids = set()
        for profile in manifest[kind + "_profiles"]:
            key = (profile[series_field], profile["mapping_id"])
            profile_id = key[0] if kind == "target" else key
            if profile_id in seen_ids:
                raise ValueError(f"duplicate {kind} profile {profile_id}")
            seen_ids.add(profile_id)
            members = sorted(groups.pop(key, ()), key=lambda r: r["timestamp_utc"])
            stamps = [r["timestamp_utc"] for r in members]
            count = profile["required_timestamp_count"]
            if type(count) is not int or count != len(stamps) or not stamps:
                raise ValueError(f"{kind} keys differ from requested count at {key}")
            check_native_cadence(stamps, profile["cadence_minutes"])
            first, last = (utc_ns(profile[span + suffix]) for suffix in ("_start_utc", "_end_utc"))
            if (first, last) != (stamps[0], stamps[-1]):
                raise ValueError(f"{kind} keys differ from inclusive span at {key}")
            if "required_utc_ns" in profile:
                keys = profile["required_utc_ns"]
                if (not isinstance(keys, list) or any(type(t) is not int for t in keys)
                        or sorted(keys) != stamps):
                    raise ValueError(f"{kind} keys differ from requested grid at {key}")
            identity = {series_field: key[0], "mapping_id": key[1]}
            raw = _coverage_record(identity, stamps, members, "era_raw_c")
            if kind == "target":
                if any(r["calibration_id"] != profile["calibration_id"] for r in members):
                    raise ValueError(f"target calibration differs from profile at {key}")
                result["raw_coverage"].append(raw)
                result["query_coverage"].append(_coverage_record(identity, stamps, members, "E_c"))
            else:
                result["reference_coverage"].append(raw)
        if groups:
            raise ValueError(f"{kind} rows reference an unknown profile or mapping")
    return result
