"""Read ecofill observation files and identify fit rows in its dense native grid."""

import hashlib
import math
from collections import defaultdict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .profiles import identifier, read_json, utc_ns


def fitted_self_reference(target, recipe):
    return (target["selected_kind"] != "raw"
            and target["reference_series_id"] in {target["target_series_id"], *recipe["aliases"]})


def needs_boundary_fit(target, recipe):
    return fitted_self_reference(target, recipe) and any("E" in features for features in recipe["panels"].values())


def check_target_observations(request, document, data, references):
    """A second copy of a target cannot supply hidden labels to its own climate fit."""
    pairs = [(target["target_series_id"], target["reference_series_id"]) for target in request["target_profiles"]
             if fitted_self_reference(target, document["targets"][target["target_series_id"]])]
    pins = [source["sha256"] for source in request["source_identities"] if source["role"] == "target_observations"]
    if not pairs and not pins and data is None:
        return
    if len(pins) != 1 or data is None:
        raise ValueError("ecofill target observations require one target_observations pin and its Parquet file")
    targets = reference_observations(data, pins[0], key="target_series_id")
    for sid, ref in pairs:
        if sid not in targets:
            raise ValueError(f"target observations lack the requested fitted target {sid}")
        for stamp, row in references[ref].items():
            if row["fit_support"]:
                target = targets[sid].get(stamp)
                if target is None or not target["fit_support"] or target["value_c"] != row["value_c"]:
                    raise ValueError(f"Self-reference fit rows differ from permitted original target values for {sid}.")


def check_saved_rf_calibration(record, target, request, document, inputs, payload):
    key = target["target_series_id"]
    context = request["context"]
    recipe = document["targets"][key]
    saved = recipe.get("saved_correction")
    snapshot = context["reference_snapshot_sha256"]
    if record["reference_snapshot_sha256"] != snapshot or (
            record["mode"] == "saved_application" and document.get("reference_snapshot_sha256", snapshot) != snapshot):
        raise ValueError(f"saved climate calibration differs from ecofill reference snapshot for {key}")
    if record["mode"] == "unavailable":
        return
    if context["kind"] == "replay" or saved is not None:
        if not isinstance(saved, dict) or any(
                saved.get(field) != record[field] for field in ("selected_kind", "effective_kind", "coef")):
            raise ValueError(f"saved climate correction differs from frozen ecofill recipe for {key}")
    if record["effective_kind"] in ("constant", "seasonal") and fitted_self_reference(target, recipe):
        ref_key = (target["reference_series_id"], target["reference_mapping_id"])
        expected = inputs[ref_key][-2]
        support = record["fit_support"]
        keys = expected["utc_ns"]
        claims = [support["utc_ns"]] if "utc_ns" in support else []
        if payload is not None:
            claims.append(read_json(payload))
        if (not claims or any(not isinstance(claim, list) or not all(type(t) is int for t in claim) or claim != keys
                              for claim in claims)
                or any(support[field] != expected[field] for field in ("n", "rows_sha256"))
                or ("utc_rows_sha256" in support and support["utc_rows_sha256"] != expected["utc_rows_sha256"])
                or any(utc_ns(support[field]) != utc_ns(expected[field]) for field in ("start_utc", "end_utc"))):
            raise ValueError(f"saved fit support differs from ecofill reference grid for {key}")


def reference_observations(data, expected, *, key=None):
    if not isinstance(data, bytes) or hashlib.sha256(data).hexdigest() != expected:
        if key == "target_series_id":
            raise ValueError("Target observation bytes differ from the request pin")
        raise ValueError("ecofill reference Parquet bytes differ from the admitted context")
    parquet = pq.ParquetFile(pa.BufferReader(data), arrow_extensions_enabled=False,
                             page_checksum_verification=True)
    names = parquet.schema_arrow.names
    if key is None:
        key = "reference_series_id" if "reference_series_id" in names else "target_series_id"
    elif key not in ("reference_series_id", "target_series_id"):
        raise ValueError("invalid ecofill observation key")
    masks = ("source_present", "truth_mask", "fit_support")
    required = [key, "timestamp_utc", "value", *masks]
    if len(set(names)) != len(names) or not set(required) <= set(names) or "filled_value" in names:
        raise ValueError("invalid ecofill reference observation columns")
    table = parquet.read(columns=required)
    ids, clock, values = (table[name] for name in required[:3])
    if not (pa.types.is_string(ids.type) or pa.types.is_large_string(ids.type)):
        raise ValueError("ecofill reference IDs must be strings")
    if not pa.types.is_timestamp(clock.type) or clock.type.tz != "UTC" or clock.null_count:
        raise ValueError("ecofill references require UTC timestamps")
    if not (pa.types.is_integer(values.type) or pa.types.is_floating(values.type)):
        raise ValueError("ecofill reference values must be numeric Celsius or null")
    if any(not pa.types.is_boolean(table[name].type) or table[name].null_count for name in masks):
        raise ValueError("ecofill observation masks must be nonnull booleans")
    times = clock.cast(pa.timestamp("ns", tz="UTC"), safe=True).cast(pa.int64())
    columns = [ids, times, values.cast(pa.float64(), safe=True), *(table[name] for name in masks)]
    snapshot = defaultdict(dict)
    for series, stamp, value, present, truth, permitted in zip(*(col.to_pylist() for col in columns), strict=True):
        rows = snapshot[identifier(series, "reference series id")]
        if stamp in rows:
            raise ValueError("duplicate ecofill reference UTC key")
        if value is not None and not math.isfinite(value):
            raise ValueError("ecofill reference values must be finite Celsius or null")
        if (truth and (not present or value is None)) or (permitted and not truth):
            raise ValueError("inconsistent ecofill observation masks")
        rows[stamp] = dict(value_c=value, original=truth, source_present=present, fit_support=permitted)
    return snapshot


def bind_native_support(support, observations, raw, profile, boundary_ref):
    """Ecofill hashes int64 positions in the dense native grid, including gaps in that grid."""
    origin = utc_ns(profile["support_start_utc"])
    if profile["cadence_minutes"] not in (30, 60) or any(
            (ts - origin) % (30 * 60_000_000_000) for ts in observations):
        raise ValueError("ecofill reference observations must lie on the native or half-hour delivery grid")
    step = profile["cadence_minutes"] * 60_000_000_000
    first = min((ts for ts in observations if (ts - origin) % step == 0), default=None)
    if first is None and observations:
        raise ValueError("ecofill reference observations have no native timestamps")
    keys = support["utc_ns"]
    if boundary_ref:
        # The installed reader reconstructs the reference fit from its own masks
        # and all finite raw reference values, then removes held-out boundary rows.
        eligible = {ts for ts, value in raw.items() if value is not None and
                    ts in observations and observations[ts]["fit_support"]}
        if eligible != set(keys):
            raise ValueError("ecofill reference fit_support disagrees with fit grid or exclusions for boundary E")
    positions = np.array([(ts - first) // step for ts in keys], dtype="<i8")
    checksum = hashlib.sha256(b"int64" + str(positions.shape).encode("ascii") + positions.tobytes()).hexdigest()
    support["utc_rows_sha256"] = support["rows_sha256"]
    support["rows_sha256"] = checksum
