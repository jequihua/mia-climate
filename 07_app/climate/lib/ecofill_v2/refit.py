"""Fit the caller-selected correction on authenticated native reference pairs."""

import hashlib
import json
import math
from collections import defaultdict

import numpy as np

from .profiles import identifier, read_json, utc_ns


def _pinned_rows(data, expected, label):
    if not isinstance(data, bytes) or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{label} bytes differ from the admitted context")
    rows = read_json(data)
    if not isinstance(rows, list):
        raise ValueError(f"{label} must contain a list of reference rows")
    indexed = {}
    for row in rows:
        key = (identifier(row["reference_series_id"], "reference_series_id"), utc_ns(row["timestamp_utc"]))
        if key in indexed:
            raise ValueError(f"duplicate {label} reference key {key}")
        indexed[key] = row
    return indexed


def fit_inputs(request, observations, exclusions, reference_rows, *, ecofill_recipes=None, target_observations=None):
    """Authenticate input bytes before joining their UTC keys to each native fit grid."""
    context = request["context"]
    snapshot_pin = context["reference_snapshot_sha256"]
    boundary_refs = set()
    if ecofill_recipes is not None:
        from .rf_inputs import bind_native_support, check_target_observations, needs_boundary_fit, reference_observations

        snapshots = reference_observations(observations, snapshot_pin)
        check_target_observations(request, ecofill_recipes, target_observations, snapshots)
        for target in request["target_profiles"]:
            sid = target["target_series_id"]
            rec = ecofill_recipes["targets"][sid]
            ref = target["reference_series_id"]
            if needs_boundary_fit(target, rec):
                if target["mapping_id"] != target["reference_mapping_id"]:
                    raise ValueError("ecofill fitted self-reference E requires a shared mapping")
                boundary_refs.add((ref, target["reference_mapping_id"]))
    else:
        snapshots = defaultdict(dict)
        if observations is not None or snapshot_pin is not None:
            for (series, ts), row in _pinned_rows(observations, snapshot_pin, "observation snapshot").items():
                value = row["value_c"]
                if type(row["original"]) is not bool:
                    raise ValueError("observation original mask must be boolean")
                if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
                    raise ValueError("observation must be finite Celsius or null")
                snapshots[series][ts] = row
    excluded = _pinned_rows(exclusions, context["exclusions_sha256"], "exclusions")

    raw = defaultdict(dict)
    for row in reference_rows:
        values = raw[row["reference_series_id"], row["mapping_id"]]
        ts = row["timestamp_utc"]
        if ts in values:
            raise ValueError("duplicate aligned reference key")
        value = row["era_raw_c"]
        if (row["availability"] == "available") != (value is not None):
            raise ValueError("aligned reference value disagrees with availability")
        values[ts] = value

    grids = {}
    for profile in request["reference_profiles"]:
        series, mapping = profile["reference_series_id"], profile["mapping_id"]
        stamps = sorted((utc_ns(text), text) for text in profile["timestamps"]["fit"])
        times = np.array([ts for ts, _ in stamps], dtype=np.int64)
        values = raw[series, mapping]
        era = np.array([values[ts] for ts, _ in stamps], dtype=np.float64)
        observed = [snapshots[series].get(ts) for ts, _ in stamps]
        truth = np.array([row["value_c"] if row is not None else None for row in observed], dtype=np.float64)
        original = np.array([row is not None and row["original"] for row in observed], dtype=bool)
        mask = np.array([(series, ts) in excluded for ts, _ in stamps], dtype=bool)
        if ecofill_recipes is not None:
            mask |= np.array([row is None or not row["fit_support"] for row in observed], dtype=bool)
        eligible = original & ~mask & np.isfinite(era) & np.isfinite(truth)
        keys = times[eligible].tolist()
        selected = np.flatnonzero(eligible)
        payload = json.dumps(keys, separators=(",", ":")).encode()
        rows_hash = hashlib.sha256(payload).hexdigest()
        support = dict(n=len(keys), start_utc=stamps[selected[0]][1] if keys else None,
                       end_utc=stamps[selected[-1]][1] if keys else None, utc_ns=keys,
                       rows_sha256=rows_hash, member=f"support/{rows_hash}.json")
        if ecofill_recipes is not None:
            bind_native_support(support, snapshots[series], values, profile, (series, mapping) in boundary_refs)
        grids[series, mapping] = (times, era, truth, original, mask, support, payload)
    return grids


def refit_target(engine, target, request, inputs):
    """Try the frozen kind and its declared fallbacks on the same eligible rows."""
    if request["context"]["kind"] != "application" or target["fit_action"] != "refit":
        raise ValueError("refitting requires an explicit application refit instruction")
    selected = target["selected_kind"]
    if selected == "raw":
        return dict(mode="raw", effective_kind="raw", coef=[], fit_support=None, fallback_reason=None), None
    kinds = {"seasonal": ("seasonal", "constant", "raw"), "constant": ("constant", "raw")}[selected]
    reference = (target["reference_series_id"], target["reference_mapping_id"])
    times, era, truth, original, excluded, support, payload = inputs[reference]
    failed = []
    for kind in kinds:
        fit = engine.fit_correction(times, era, truth, kind, truth_mask=original, exclusion_mask=excluded)
        if fit is not None:
            if fit["n"] != support["n"]:
                raise ValueError("helper fit count differs from recorded support")
            calibration = dict(mode="refit", effective_kind=kind, coef=fit["coef"], fit_support=support,
                               fallback_reason="unidentifiable: " + ", ".join(failed) if failed else None)
            return calibration, payload
        failed.append(kind)
    raise ValueError("helper did not return its raw fallback")
