"""Admit an independently pinned ecofill v2 request and its exact native UTC keys."""

import hashlib
import json
import re
from calendar import timegm
from datetime import datetime


CONTRACT_SHA256 = {
    "climate_predictors_v2.md": "5e3c7b9f6ef35533c63dd62f1a5e87f8be062f25e6a4e76815810d7af8edcda7",
    "contract_v2.json": "f2c045789f1317c3c6173eb065919c30957b05477280d5886a19787242e4e92d",
    "conformance_v2.json": "87e777d2772563be8e9554062b62f4fe42660244a9664600e2e39c431d90e5ed",
    "era5_math_api_v1.md": "30f28e09b5cd4f977aa6020157011979cdcf17c3142fa3646e788114e02e39b8",
}
RECIPE_FIELDS = ("calibration_id", "selected_kind", "fit_action", "reference_series_id",
                 "reference_mapping_id")


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"non-finite JSON number {value}")


def read_json(data):
    return json.loads(data, object_pairs_hook=_unique_fields, parse_constant=_invalid_constant)


def identifier(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"invalid {field}")
    return value


def digest(value, field):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError(f"invalid {field}")
    return value


def utc_ns(stamp):
    """Parse UTC without truncating fractional seconds or wrapping int64."""
    match = re.fullmatch(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d{1,9}))?(?:Z|\+00:00)", stamp)
    if not match:
        raise ValueError(f"expected a UTC timestamp, got {stamp!r}")
    seconds = timegm(datetime.fromisoformat(match[1]).timetuple())
    ns = seconds * 10**9 + int((match[2] or "").ljust(9, "0"))
    if not -(2**63) <= ns < 2**63:
        raise ValueError(f"UTC timestamp outside int64 nanoseconds: {stamp}")
    return ns


def check_native_cadence(ordered, cadence):
    """Keys on a sparse native grid may skip intervals but must share a phase."""
    if type(cadence) is not int or cadence <= 0:
        raise ValueError("cadence_minutes must be a positive integer")
    step_ns = cadence * 60 * 10**9
    if any((key - ordered[0]) % step_ns for key in ordered):
        raise ValueError("requested UTC keys do not share the declared native cadence")


def _required_grid(profile, purposes, span):
    if profile["timestamp_convention"] not in ("instant", "left_mean"):
        raise ValueError("unknown timestamp_convention")
    timestamps = profile["timestamps"]
    if not isinstance(timestamps, dict) or set(timestamps) != set(purposes):
        raise ValueError("timestamp groups do not match profile")
    union = set()
    for purpose in purposes:
        values = timestamps[purpose]
        if not isinstance(values, list):
            raise ValueError(f"{purpose} timestamps must be a list")
        keys = {utc_ns(stamp) for stamp in values}
        if len(keys) != len(values):
            raise ValueError(f"duplicate UTC key in {purpose}")
        union.update(keys)
    ordered = sorted(union)
    count = profile["required_timestamp_count"]
    if type(count) is not int or not ordered or count != len(ordered):
        raise ValueError("required_timestamp_count differs from the native grid")
    check_native_cadence(ordered, profile["cadence_minutes"])
    if (ordered[0], ordered[-1]) != (utc_ns(profile[span + "_start_utc"]),
                                     utc_ns(profile[span + "_end_utc"])):
        raise ValueError("inclusive support span differs from the native grid")
    return ordered


def _sources(sources):
    if not isinstance(sources, list):
        raise ValueError("source_identities must be a list")
    ids = set()
    by_role = {}
    for source in sources:
        key = identifier(source["id"], "source id")
        if key in ids:
            raise ValueError(f"duplicate source id {key}")
        ids.add(key)
        role = identifier(source["role"], "source role")
        by_role.setdefault(role, []).append(digest(source["sha256"], "source sha256"))
    return by_role


def _profiles(request, kind):
    references = set()
    if not isinstance(request["reference_profiles"], list):
        raise ValueError("reference_profiles must be a list")
    for ref in request["reference_profiles"]:
        key = (identifier(ref["reference_series_id"], "reference_series_id"),
               identifier(ref["mapping_id"], "mapping_id"))
        if key in references:
            raise ValueError(f"duplicate reference profile {key}")
        references.add(key)
        ref["required_utc_ns"] = _required_grid(ref, ("fit", "support"), "support")

    recipes = {}
    calibration_ids = set()
    if not isinstance(request["target_profiles"], list) or not request["target_profiles"]:
        raise ValueError("target_profiles must be a nonempty list")
    for target in request["target_profiles"]:
        for field in ("target_series_id", "dataset", "physical_series_id", "variable",
                      "mapping_id", "calibration_id"):
            identifier(target[field], field)
        key = target["target_series_id"]
        if key in recipes or target["calibration_id"] in calibration_ids:
            raise ValueError("duplicate target or calibration id")
        calibration_ids.add(target["calibration_id"])
        recipe = {field: target[field] for field in RECIPE_FIELDS}
        if recipe["selected_kind"] not in ("raw", "constant", "seasonal"):
            raise ValueError("unknown selected_kind")
        if recipe["fit_action"] not in ("reuse", "refit") or (kind == "replay" and recipe["fit_action"] == "refit"):
            raise ValueError("invalid fit_action for context")
        ref_key = (recipe["reference_series_id"], recipe["reference_mapping_id"])
        if ref_key != (None, None) or recipe["selected_kind"] != "raw":
            if ref_key not in references:
                raise ValueError("target reference does not resolve to a requested native grid")
        recipes[key] = recipe
        target["required_utc_ns"] = _required_grid(
            target, ("history", "query", "lag_1h", "lag_24h", "boundary"), "model_support"
        )
    return hashlib.sha256(json.dumps(recipes, separators=(",", ":"), sort_keys=True,
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def _check_recipe_grid(target, record, references):
    grid = record.get("native_grid", {})
    if not isinstance(grid, dict):
        raise ValueError("ecofill native_grid must be an object")
    try:
        origin = utc_ns(grid.get("start_utc", target["model_support_start_utc"]))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("ecofill native_grid.start_utc must be a UTC timestamp") from exc

    # Admission has checked that every key has the phase of its inclusive start.
    # The recipe fixes that phase across periods, without fixing their dates.
    sid = target["target_series_id"]
    profiles = [(target, "model_support_start_utc")]
    ref = target["reference_series_id"]
    if ref in {sid, *record["aliases"]}:
        reference = references[ref, target["reference_mapping_id"]]
        fitted = target["selected_kind"] != "raw"
        if fitted:
            for field in ("cadence_minutes", "timestamp_convention"):
                if reference[field] != target[field]:
                    raise ValueError(f"{sid} fitted self-reference {field} differs from its ecofill recipe")
        if fitted or "start_utc" in grid:
            profiles.append((reference, "support_start_utc"))
    for profile, field in profiles:
        step_ns = profile["cadence_minutes"] * 60_000_000_000
        if (utc_ns(profile[field]) - origin) % step_ns:
            anchor = "ecofill recipe native_grid.start_utc" if "start_utc" in grid else "target native start"
            raise ValueError(f"{sid} {field} is off the {anchor} phase")


def ecofill_recipes(data, request):
    """Bind the full file and check the requested climate selections against its RF target records."""
    context = request["context"]
    if hashlib.sha256(data).hexdigest() != context["recipe_sha256"]:
        raise ValueError("ecofill recipe bytes differ from the pinned context")
    document = read_json(data)
    if not isinstance(document, dict) or document.get("schema") != "ecofill.v6_recipes/1" or not isinstance(
            document.get("targets"), dict):
        raise ValueError("expected an ecofill.v6_recipes/1 document with target records")
    digest(context["reference_snapshot_sha256"], "ecofill reference snapshot SHA-256")
    references = {(p["reference_series_id"], p["mapping_id"]): p for p in request["reference_profiles"]}
    for target in request["target_profiles"]:
        sid = target["target_series_id"]
        record = document["targets"][sid]
        fields = ("dataset", "physical_series_id", "variable", "reference_series_id", "cadence_minutes",
                  "timestamp_convention")
        optional = ("target_series_id", "mapping_id", "reference_mapping_id", "calibration_id", "fit_action")
        if not isinstance(record, dict) or any(record[key] != target[key] for key in fields) or any(
                record[key] != target[key] for key in optional if key in record):
            raise ValueError(f"ecofill recipe differs from climate profile for {sid}")
        if (target["cadence_minutes"] not in (30, 60) or not isinstance(record.get("aliases"), list)
                or not all(isinstance(alias, str) for alias in record["aliases"])
                or not isinstance(record.get("panels"), dict) or not isinstance(record.get("routes"), dict)
                or not isinstance(record.get("donors"), dict)
                or not all(isinstance(names, list) and all(isinstance(name, str) for name in names)
                           for names in record["panels"].values())):
            raise ValueError(f"invalid ecofill native cadence or RF recipe for {sid}")
        saved = record.get("saved_correction")
        selected = "raw" if saved is None else saved["selected_kind"]
        if target["selected_kind"] != selected or record.get("selected_kind", selected) != selected:
            raise ValueError(f"ecofill correction selection differs for {sid}")
        _check_recipe_grid(target, record, references)
    return document


def admit_request(path, *, request_sha256, context_id, kind, recipe_sha256, ecofill_recipe_bytes=None):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != request_sha256:
        raise ValueError("request bytes differ from caller pin")
    request = read_json(data)
    if request["schema"] != "ecofill.climate_request/2" or request["contract_sha256"] != CONTRACT_SHA256:
        raise ValueError("v2 request schema or frozen contract identity mismatch")
    context = request["context"]
    if (identifier(context["id"], "context id") != context_id or context["kind"] != kind
            or kind not in ("application", "replay")):
        raise ValueError("request context differs from caller")
    sources = _sources(request["source_identities"])
    for role, field in (("exclusions", "exclusions_sha256"), ("reference_snapshot", "reference_snapshot_sha256")):
        value = context[field]
        if role == "reference_snapshot" and value is None and not request["reference_profiles"]:
            expected = []
        else:
            expected = [digest(value, field)]
        if sources.get(role, []) != expected:
            raise ValueError(f"{field} differs from source identities")
    projected_sha256 = _profiles(request, kind)
    if context["recipe_sha256"] != recipe_sha256 or (
            ecofill_recipe_bytes is None and projected_sha256 != recipe_sha256):
        raise ValueError("recipe selections differ from context or caller pin")
    if ecofill_recipe_bytes is not None:
        ecofill_recipes(ecofill_recipe_bytes, request)
    return request
