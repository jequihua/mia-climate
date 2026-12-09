"""Fit or replay a caller-selected correction on already aligned v2 grids."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from types import ModuleType

import numpy as np

from .profiles import utc_ns
from .refit import fit_inputs, refit_target
from .saved import bound_support, profile_binding, reuse_target, saved_records


ENGINE_PATH = Path(__file__).resolve().parents[1] / "ecofill_era5_math.py"
ENGINE_SHA256 = "651699a75f63aafe4a5781cb076fe5c1398c27569191da08d296c6639ac84059"
ENGINE_ID = "ecofill.era5_math/1"


def load_engine():
    """Compile the exact bytes that passed admission, independent of Python's import cache."""
    source = ENGINE_PATH.read_bytes()
    actual = hashlib.sha256(source).hexdigest()
    if actual != ENGINE_SHA256:
        raise ValueError("correction engine source differs from the admitted SHA-256")
    module = ModuleType("ecofill_era5_math")
    module.__file__ = str(ENGINE_PATH)
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    if module.ENGINE_ID != ENGINE_ID:
        raise ValueError("unexpected correction engine ID")
    return module, {"id": module.ENGINE_ID, "source_sha256": actual}


def product_identity(engine_identity, request, calibrations, predictors):
    """Bind the engine and correction inputs and outputs into the producer's version."""
    data = json.dumps([engine_identity, request, calibrations, predictors], sort_keys=True,
                      separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def _apply(engine, target, record, rows):
    keys = [r["timestamp_utc"] for r in rows]
    if sorted(keys) != target["required_utc_ns"] or any(
        r["mapping_id"] != target["mapping_id"] or r["calibration_id"] != target["calibration_id"] for r in rows
    ):
        raise ValueError("aligned target rows differ from their admitted profile")
    values = np.asarray([r["era_raw_c"] for r in rows], dtype=np.float64)
    present = np.asarray([r["availability"] == "available" for r in rows], dtype=bool)
    if not np.array_equal(np.isfinite(values), present) or any(
        r["era_raw_c"] is not None and not usable for r, usable in zip(rows, present, strict=True)
    ):
        raise ValueError("invalid aligned target availability")

    corrected = np.full(len(rows), np.nan)
    if record["mode"] != "unavailable":
        correction = {"kind": record["effective_kind"], "coef": record["coef"]}
        corrected[present] = engine.apply_correction(np.asarray(keys, dtype=np.int64)[present], values[present], correction)
        if not np.isfinite(corrected[present]).all():
            raise ValueError("nonfinite correction at an available target key")
    result = []
    outside = []
    bounds = None
    support = record["fit_support"]
    if record["effective_kind"] in ("constant", "seasonal") and support is not None:
        bounds = (utc_ns(support["start_utc"]), utc_ns(support["end_utc"]))
    for row, value in zip(rows, corrected, strict=True):
        output = dict(row, E_c=None)
        if np.isfinite(value):
            output["E_c"] = float(value)
            if bounds and not bounds[0] <= row["timestamp_utc"] <= bounds[1]:
                outside.append(row["timestamp_utc"])
        elif row["availability"] == "available":
            output["availability"] = "correction_unavailable"
        result.append(output)
    record["out_of_fit_period_utc_ns"] = sorted(outside)
    return result


def correct_grids(request, aligned, *, observations=None, exclusions=None, saved=None, saved_support=None,
                  ecofill_recipes=None, target_observations=None):
    """Use admitted grids and raw fit evidence. saved_support maps member paths to pinned bytes."""
    engine, identity = load_engine()
    context = request["context"]
    targets = request["target_profiles"]
    if context["kind"] not in ("application", "replay"):
        raise ValueError("unsupported correction context")
    inputs = None
    refitting = any(t["fit_action"] == "refit" for t in targets)
    if refitting and context["kind"] != "application":
        raise ValueError("refit requires an application context")
    if refitting or ecofill_recipes is not None:
        inputs = fit_inputs(request, observations, exclusions, aligned["reference_rows"],
                            ecofill_recipes=ecofill_recipes, target_observations=target_observations)
    previous = saved_records(request, saved, identity)
    prior_members = bound_support(request, saved_support)
    groups = defaultdict(list)
    for row in aligned["target_rows"]:
        groups[row["target_series_id"]].append(row)
    calibrations = dict(schema="ecofill.climate_calibrations/1", context_kind=context["kind"],
                        correction_engine=identity, records=[])
    predictors = []
    members = {}
    for target in targets:
        key = target["target_series_id"]
        record = dict(target_series_id=key, calibration_id=target["calibration_id"],
                      reference_series_id=target["reference_series_id"], selected_kind=target["selected_kind"],
                      reference_snapshot_sha256=context["reference_snapshot_sha256"],
                      exclusions_sha256=context["exclusions_sha256"], epoch_utc="2024-01-01T00:00:00Z",
                      period_days=engine.YEAR_DAYS, profile_binding=profile_binding(target, request),
                      selection_evidence=target.get("selection_evidence", {"target_series_id": key,
                                                                           "recipe_sha256": context["recipe_sha256"]}))
        if target["fit_action"] == "refit":
            fit, payload = refit_target(engine, target, request, inputs)
        elif target["fit_action"] == "reuse":
            fit, payload = reuse_target(target, request, previous, prior_members)
        else:
            raise ValueError("unknown correction fit action")
        record.update(fit)
        if ecofill_recipes is not None and target["fit_action"] == "reuse":
            from .rf_inputs import check_saved_rf_calibration

            check_saved_rf_calibration(record, target, request, ecofill_recipes, inputs, payload)
        if payload is not None:
            name = fit["fit_support"]["member"]
            if members.setdefault(name, payload) != payload:
                raise ValueError("fit support member name refers to conflicting bytes")
        predictors.extend(_apply(engine, target, record, groups.pop(key, [])))
        calibrations["records"].append(record)
    if groups:
        raise ValueError("unrequested target rows")
    return dict(predictors=predictors, calibrations=calibrations, correction_engine=identity, support=members,
                correction_id=product_identity(identity, request, calibrations, predictors))
