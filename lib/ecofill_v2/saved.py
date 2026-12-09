"""Authenticate final application calibrations for replay or new-data reuse."""

import hashlib
import json
from copy import deepcopy

from .profiles import read_json, utc_ns
from .records import _calibration, _index


def profile_binding(target, request):
    """Identify both native profiles independently of newly requested dates."""
    fields = ("dataset", "physical_series_id", "variable", "mapping_id",
              "cadence_minutes", "timestamp_convention")
    binding = {key: target[key] for key in fields}
    binding["reference"] = None
    if target["reference_series_id"] is not None:
        ref, = (r for r in request["reference_profiles"]
                if r["reference_series_id"] == target["reference_series_id"]
                and r["mapping_id"] == target["reference_mapping_id"])
        binding["reference"] = {key: ref[key] for key in
                                ("reference_series_id", "mapping_id", "cadence_minutes", "timestamp_convention")}
    return binding


def saved_records(request, saved, engine_identity):
    """Authenticate and index the caller's exact saved calibration document."""
    if saved is None:
        return {}
    pins = [s["sha256"] for s in request["source_identities"] if s["role"] == "saved_application"]
    if pins != [hashlib.sha256(saved).hexdigest()]:
        raise ValueError("saved application bytes differ from caller pin")
    document = read_json(saved)
    if document["schema"] != "ecofill.climate_calibrations/1" or document["context_kind"] != "application":
        raise ValueError("saved calibrations require a final application document")
    engine = document["correction_engine"]
    if any(engine[key] != engine_identity[key] for key in ("id", "source_sha256")):
        raise ValueError("saved application correction engine differs from the loaded engine")
    return _index(document["records"], "target_series_id")


def _unavailable(reason):
    return dict(mode="unavailable", effective_kind=None, coef=[], fit_support=None,
                fallback_reason=reason)


def bound_support(request, supplied):
    """Verify opaque saved support bytes against the caller's path-specific source pins."""
    supplied = {} if supplied is None else supplied
    pins = {}
    for source in request["source_identities"]:
        if source["role"] == "saved_support":
            path = source.get("path", source["id"])
            if path in pins:
                raise ValueError("ambiguous saved support path")
            pins[path] = source["sha256"]
    for path, data in supplied.items():
        if not isinstance(data, bytes) or pins.get(path) != hashlib.sha256(data).hexdigest():
            raise ValueError("saved support bytes differ from caller pin")
    return supplied


def _check_inline_keys(support):
    """Check optional key metadata independently of the producer's support-file encoding."""
    keys = support["utc_ns"]
    if (not isinstance(keys, list) or any(type(t) is not int or not -(2**63) <= t < 2**63 for t in keys)
            or keys != sorted(set(keys)) or len(keys) != support["n"]):
        raise ValueError("invalid saved fit support keys")
    if keys and (keys[0], keys[-1]) != (utc_ns(support["start_utc"]), utc_ns(support["end_utc"])):
        raise ValueError("saved fit support keys differ from period")


def reuse_target(target, request, records, member_bytes):
    """Resolve one target's saved calibration and any support bytes before applying it."""
    record = records.get(target["target_series_id"])
    if record is None:
        return _unavailable("missing_saved_application"), None
    required = {"calibration_id", "reference_series_id", "profile_binding", "selected_kind", "effective_kind",
                "mode", "coef", "reference_snapshot_sha256", "exclusions_sha256", "epoch_utc", "period_days",
                "selection_evidence", "fit_support", "fallback_reason"}
    if not required <= record.keys() or record["mode"] == "unavailable":
        return _unavailable("incomplete_saved_application"), None
    context = request["context"]
    snapshot = record["reference_snapshot_sha256"]
    original_kind = record["effective_kind"]
    requires_snapshot_match = snapshot is not None or original_kind in ("constant", "seasonal")
    if (record["profile_binding"] != profile_binding(target, request)
            or any(record[key] != target[key] for key in ("calibration_id", "reference_series_id", "selected_kind"))
            or record["exclusions_sha256"] != context["exclusions_sha256"]
            or (requires_snapshot_match and snapshot != context["reference_snapshot_sha256"])):
        raise ValueError("saved application differs from requested profile, recipe or context")

    cal = deepcopy(record)
    if original_kind is None and cal["mode"] == "saved_application":
        cal.update(effective_kind="raw", fallback_reason=cal["fallback_reason"] or "historical_none_application")
    support = cal["fit_support"]
    if support is not None and (
        not isinstance(support, dict) or not {"n", "start_utc", "end_utc", "rows_sha256", "member"} <= support.keys()
    ):
        return _unavailable("incomplete_saved_fit_support"), None

    # Validate in the source application context. The caller's new fit_action
    # is reuse even when the previous final coefficients were obtained by refit.
    prior_target = {k: v for k, v in target.items() if k != "fit_action"}
    try:
        _calibration(cal, prior_target, dict(context, kind="application"),
                     {support["member"]} if support and support["member"] is not None else set())
    except (ValueError, KeyError, TypeError, OverflowError):
        return _unavailable("invalid_or_incomplete_saved_application"), None
    if support is not None and "utc_ns" in support:
        _check_inline_keys(support)
    payload = None
    if support is not None and support["member"] is not None:
        name = support["member"]
        payload = member_bytes.get(name)
        if payload is None:
            separately_pinned = any(s["role"] == "saved_support" and s.get("path", s["id"]) == name
                                    for s in request["source_identities"])
            if not separately_pinned and "utc_ns" in support:
                inline = json.dumps(support["utc_ns"], separators=(",", ":")).encode()
                if hashlib.sha256(inline).hexdigest() == support.get("utc_rows_sha256", support["rows_sha256"]):
                    payload = inline
            if payload is None:
                unavailable = _unavailable("missing_saved_fit_support_member")
                unavailable["selection_evidence"] = cal["selection_evidence"]
                return unavailable, None
        if "utc_rows_sha256" in support:
            if (hashlib.sha256(payload).hexdigest() != support["utc_rows_sha256"] or
                    ("utc_ns" in support and read_json(payload) != support["utc_ns"])):
                raise ValueError("saved UTC support member differs from its calibrated rows")
    fit = dict(mode="saved_application", effective_kind=cal["effective_kind"], coef=cal["coef"],
               fit_support=support, fallback_reason=cal["fallback_reason"], selection_evidence=cal["selection_evidence"],
               reference_snapshot_sha256=snapshot,
               saved_mode=record["mode"], saved_effective_kind=original_kind)
    return fit, payload
