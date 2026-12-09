"""Validate the dry-run pipeline graph and the products named by stage manifests."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

from .index_manifest import MANIFEST_TYPE_INDEX, MANIFEST_TYPE_PREPROCESSING, MODE_EXECUTE
from .indices_precipitation import PRECIPITATION_INDEX_SPECS_BY_ID
from .indices_temperature import TEMPERATURE_INDEX_SPECS_BY_ID
from .precipitation import PRECIPITATION_POLICY_LEGACY_UTC_MINUS_7

MANIFEST_TYPE_VALIDATION = "era5_land_validation_report"
PIPELINE_MANIFEST_TYPE = "era5_land_pipeline_run"

MODE_DRY_RUN = "dry-run"
SUPPORTED_MODES = frozenset({MODE_DRY_RUN, MODE_EXECUTE})

STATUS_PASSED = "passed"
STATUS_WARNING = "warning"
STATUS_FAILED = "failed"
STATUS_SKIPPED = "skipped"

SEVERITY_INFO = "info"
SEVERITY_WARNING = "warning"
SEVERITY_ERROR = "error"

EXECUTION_STATUS_PASSED = "passed"
EXECUTION_STATUS_PASSED_WITH_WARNINGS = "passed_with_warnings"
EXECUTION_STATUS_FAILED = "failed"

# Check IDs in canonical order. ``CANONICAL_CHECK_ORDER`` is the
# definitive ordering for the ``checks`` array in the report.
CHECK_PIPELINE_MANIFEST_EXISTS = "pipeline_manifest_exists"
CHECK_PIPELINE_MANIFEST_TYPE = "pipeline_manifest_type"
CHECK_PIPELINE_EXECUTION_STATUS = "pipeline_execution_status"
CHECK_PIPELINE_STEP_COUNT = "pipeline_step_count"
CHECK_PIPELINE_STEP_ORDER = "pipeline_step_order"
CHECK_PIPELINE_STEP_OUTPUTS_EXIST = "pipeline_step_outputs_exist"
CHECK_PIPELINE_STEP_HASHES_MATCH = "pipeline_step_output_hashes_match"
CHECK_PIPELINE_REQUIRES_NETWORK = "pipeline_requires_network_false"
CHECK_REGION_ID_CONSISTENT = "region_id_consistent"
CHECK_REGION_HASH_CONSISTENT = "region_geometry_hash_consistent"
CHECK_MANIFESTS_DRY_RUN_ONLY = "downstream_manifests_dry_run_only"
CHECK_NO_NC_FILES = "no_netcdf_files_in_output_root"
CHECK_NO_RAW_DIR = "no_raw_directory"
CHECK_NO_INTERMEDIATE_DIR = "no_intermediate_directory"
CHECK_NO_DERIVED_DIR = "no_derived_directory"
CHECK_DAILY_PRODUCTS = "daily_product_schemas"
CHECK_INDEX_PRODUCTS = "index_product_schemas"

CANONICAL_CHECK_ORDER: tuple[str, ...] = (
    CHECK_PIPELINE_MANIFEST_EXISTS,
    CHECK_PIPELINE_MANIFEST_TYPE,
    CHECK_PIPELINE_EXECUTION_STATUS,
    CHECK_PIPELINE_STEP_COUNT,
    CHECK_PIPELINE_STEP_ORDER,
    CHECK_PIPELINE_STEP_OUTPUTS_EXIST,
    CHECK_PIPELINE_STEP_HASHES_MATCH,
    CHECK_PIPELINE_REQUIRES_NETWORK,
    CHECK_REGION_ID_CONSISTENT,
    CHECK_REGION_HASH_CONSISTENT,
    CHECK_MANIFESTS_DRY_RUN_ONLY,
    CHECK_NO_NC_FILES,
    CHECK_NO_RAW_DIR,
    CHECK_NO_INTERMEDIATE_DIR,
    CHECK_NO_DERIVED_DIR,
    CHECK_DAILY_PRODUCTS,
    CHECK_INDEX_PRODUCTS,
)

EXPECTED_STEP_ORDER: tuple[str, ...] = (
    "validate_region",
    "plan_downloads",
    "acquire_daily_stats_dry_run",
    "acquire_precipitation_dry_run",
    "preprocess_daily_stats_dry_run",
    "preprocess_precipitation_dry_run",
    "indices_temperature_dry_run",
    "indices_precipitation_dry_run",
)

# Map M001-M007 manifest_type -> mode-field expectation for the
# downstream-manifests-dry-run-only check. The region manifest and the
# download plan manifest are special-cased (no ``mode`` field).
DOWNSTREAM_MANIFEST_MODE_FIELD: dict[str, str | None] = {
    None: None,                                 # M001 region manifest has no manifest_type
    "era5_land_download_plan": None,            # M002 has download_execution_status, not mode
    "era5_land_acquisition_run": MODE_DRY_RUN,
    "era5_land_preprocessing_run": MODE_DRY_RUN,
    "era5_land_index_run": MODE_DRY_RUN,
}

TEMPERATURE_DAILY_VARIABLES = ("tmax", "tmin", "tmean", "u10m", "v10m")
PRECIPITATION_DAILY_VARIABLE = "pr"
TEMPERATURE_DAILY_UNITS = "degC"
WIND_DAILY_UNITS_CANDIDATES = ("m/s", "m s-1", "K")  # wind preserves source units in M004
PRECIPITATION_DAILY_UNITS = "mm/day"

INDEX_TEMPERATURE_IDS = tuple(TEMPERATURE_INDEX_SPECS_BY_ID)
INDEX_PRECIPITATION_IDS = tuple(PRECIPITATION_INDEX_SPECS_BY_ID)
INDEX_SPECS = TEMPERATURE_INDEX_SPECS_BY_ID | PRECIPITATION_INDEX_SPECS_BY_ID
DAILY_UNITS = {
    "tmax": TEMPERATURE_DAILY_UNITS, "tmin": TEMPERATURE_DAILY_UNITS, "tmean": TEMPERATURE_DAILY_UNITS,
    "u10m": WIND_DAILY_UNITS_CANDIDATES, "v10m": WIND_DAILY_UNITS_CANDIDATES,
    PRECIPITATION_DAILY_VARIABLE: PRECIPITATION_DAILY_UNITS,
}
PRODUCT_CHECKS = {
    MANIFEST_TYPE_PREPROCESSING: CHECK_DAILY_PRODUCTS,
    MANIFEST_TYPE_INDEX: CHECK_INDEX_PRODUCTS,
}


class ValidationError(ValueError):
    """Raised when validation cannot run (bad inputs); distinct from check failures."""


@dataclass(frozen=True)
class CheckResult:
    check_id: str
    status: str
    severity: str
    message: str
    artifact_path: str | None = None
    products: tuple[CheckResult, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "check_id": self.check_id,
            "status": self.status,
            "severity": self.severity,
            "message": self.message,
        }
        if self.artifact_path is not None:
            record["artifact_path"] = self.artifact_path
        if self.products:
            record["products"] = [product.to_dict() for product in self.products]
        return record


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def compute_file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _as_posix(p: Path | str) -> str:
    return str(p).replace("\\", "/")


def _read_json_object(path: Path, *, label: str) -> dict[str, Any]:
    if not path.exists():
        raise ValidationError(f"{label} not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValidationError(f"{label} is not valid JSON: {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValidationError(f"{label} must be a JSON object: {path}")
    return data


def load_pipeline_manifest(path: Path) -> dict[str, Any]:
    return _read_json_object(path, label="pipeline manifest")


def _run_member(output_root: Path, declared_root: Any, name: Any) -> Path:
    """Resolve producer paths (often already root-prefixed) inside the caller's root."""
    if not isinstance(name, str) or not name:
        raise ValidationError("missing output_path")
    root = output_root.resolve()
    member = Path(name)
    if not member.is_absolute() and PureWindowsPath(name).anchor:
        raise ValidationError(f"foreign or drive-relative output_path: {name!r}")
    if member.drive.startswith("\\\\") and member.drive.casefold() not in {
        root.drive.casefold(), output_root.absolute().drive.casefold(),
    }:
        raise ValidationError(f"output_path on a different network share: {name!r}")
    if isinstance(declared_root, str):
        producer = Path(declared_root)
        if member.is_relative_to(producer) and (not member.is_absolute() or producer.resolve() == root):
            # Relative declarations are portable. An absolute prefix must identify this run.
            member = member.relative_to(producer)
    if member.is_absolute():
        prefix = output_root.absolute()
        if not member.is_relative_to(prefix):
            prefix = root
        if not member.is_relative_to(prefix):
            raise ValidationError(f"output_path outside the run root: {name!r}")
        member = member.relative_to(prefix)
    if ".." in member.parts:
        raise ValidationError(f"output_path outside the run root: {name!r}")
    resolved = (root / member).resolve()
    if not resolved.is_relative_to(root) or resolved == root:
        raise ValidationError(f"output_path outside the run root: {name!r}")
    return resolved


# ---------------------------------------------------------------------------
# Manifest-graph check builders
# ---------------------------------------------------------------------------


def _check_manifest_type(pipeline: dict[str, Any], path: Path) -> CheckResult:
    actual = pipeline.get("manifest_type")
    if actual == PIPELINE_MANIFEST_TYPE:
        return CheckResult(
            CHECK_PIPELINE_MANIFEST_TYPE, STATUS_PASSED, SEVERITY_INFO,
            f"manifest_type is {PIPELINE_MANIFEST_TYPE!r}",
            artifact_path=_as_posix(path),
        )
    return CheckResult(
        CHECK_PIPELINE_MANIFEST_TYPE, STATUS_FAILED, SEVERITY_ERROR,
        f"manifest_type {actual!r} != expected {PIPELINE_MANIFEST_TYPE!r}",
        artifact_path=_as_posix(path),
    )


def _check_execution_status(pipeline: dict[str, Any], path: Path) -> CheckResult:
    status = pipeline.get("execution_status")
    if status == "completed_dry_run":
        return CheckResult(
            CHECK_PIPELINE_EXECUTION_STATUS, STATUS_PASSED, SEVERITY_INFO,
            "pipeline execution_status is 'completed_dry_run'",
            artifact_path=_as_posix(path),
        )
    return CheckResult(
        CHECK_PIPELINE_EXECUTION_STATUS, STATUS_FAILED, SEVERITY_ERROR,
        f"pipeline execution_status {status!r} != 'completed_dry_run'",
        artifact_path=_as_posix(path),
    )


def _check_step_count(pipeline: dict[str, Any], path: Path) -> CheckResult:
    steps = pipeline.get("steps") or []
    if len(steps) == len(EXPECTED_STEP_ORDER):
        return CheckResult(
            CHECK_PIPELINE_STEP_COUNT, STATUS_PASSED, SEVERITY_INFO,
            f"pipeline carries {len(steps)} steps",
            artifact_path=_as_posix(path),
        )
    return CheckResult(
        CHECK_PIPELINE_STEP_COUNT, STATUS_FAILED, SEVERITY_ERROR,
        f"step_count {len(steps)} != expected {len(EXPECTED_STEP_ORDER)}",
        artifact_path=_as_posix(path),
    )


def _check_step_order(pipeline: dict[str, Any], path: Path) -> CheckResult:
    ids = tuple(s.get("step_id") for s in pipeline.get("steps") or [])
    if ids == EXPECTED_STEP_ORDER:
        return CheckResult(
            CHECK_PIPELINE_STEP_ORDER, STATUS_PASSED, SEVERITY_INFO,
            "pipeline step_id order matches the canonical M008 sequence",
            artifact_path=_as_posix(path),
        )
    return CheckResult(
        CHECK_PIPELINE_STEP_ORDER, STATUS_FAILED, SEVERITY_ERROR,
        f"pipeline step_id order {ids!r} != expected {EXPECTED_STEP_ORDER!r}",
        artifact_path=_as_posix(path),
    )


def _read_step_outputs(
    pipeline: dict[str, Any], output_root: Path,
) -> tuple[CheckResult, CheckResult, list[tuple[Path, dict[str, Any]]]]:
    missing: list[str] = []
    mismatched: list[str] = []
    downstream: list[tuple[Path, dict[str, Any]]] = []
    for step in pipeline.get("steps") or []:
        expected = step.get("output_hash")
        try:
            path = _run_member(output_root, pipeline.get("output_root"), step.get("output_path"))
            if not path.is_file():
                raise ValidationError(f"step output missing or not a regular file: {path}")
            if expected is not None:
                actual = compute_file_hash(path)
                if actual != expected:
                    mismatched.append(f"{path}: expected {expected} got {actual}")
        except (ValueError, OSError, RuntimeError) as exc:
            missing.append(str(exc))
            if expected is not None:
                mismatched.append(str(exc))
            continue
        try:
            downstream.append((path, _read_json_object(path, label="step output")))
        except ValidationError as exc:
            missing.append(str(exc))
    existence = CheckResult(
        CHECK_PIPELINE_STEP_OUTPUTS_EXIST, STATUS_FAILED if missing else STATUS_PASSED,
        SEVERITY_ERROR if missing else SEVERITY_INFO,
        f"missing step outputs or unreadable manifests: {missing}" if missing else
        "every pipeline step's declared output_path exists on disk",
    )
    hashes = CheckResult(
        CHECK_PIPELINE_STEP_HASHES_MATCH, STATUS_FAILED if mismatched else STATUS_PASSED,
        SEVERITY_ERROR if mismatched else SEVERITY_INFO,
        f"output_hash mismatches: {mismatched}" if mismatched else
        "every pipeline step's output_hash matches the file bytes",
    )
    return existence, hashes, downstream


def _check_requires_network(pipeline: dict[str, Any], path: Path) -> CheckResult:
    if pipeline.get("requires_network") is False:
        return CheckResult(
            CHECK_PIPELINE_REQUIRES_NETWORK, STATUS_PASSED, SEVERITY_INFO,
            "pipeline manifest declares requires_network = false",
            artifact_path=_as_posix(path),
        )
    return CheckResult(
        CHECK_PIPELINE_REQUIRES_NETWORK, STATUS_FAILED, SEVERITY_ERROR,
        f"pipeline manifest requires_network={pipeline.get('requires_network')!r} != False",
        artifact_path=_as_posix(path),
    )


def _check_region_id_consistent(downstream: list[tuple[Path, dict[str, Any]]]) -> CheckResult:
    ids: set[str] = set()
    for path, data in downstream:
        rid = data.get("region_id")
        if rid is not None:
            ids.add(rid)
    if len(ids) <= 1:
        return CheckResult(
            CHECK_REGION_ID_CONSISTENT, STATUS_PASSED, SEVERITY_INFO,
            f"region_id consistent across downstream manifests: {sorted(ids)}",
        )
    return CheckResult(
        CHECK_REGION_ID_CONSISTENT, STATUS_FAILED, SEVERITY_ERROR,
        f"region_id disagreement across downstream manifests: {sorted(ids)}",
    )


def _check_region_hash_consistent(downstream: list[tuple[Path, dict[str, Any]]]) -> CheckResult:
    hashes: set[str] = set()
    for path, data in downstream:
        h = data.get("region_geometry_hash") or data.get("geometry_hash")
        if h is not None:
            hashes.add(h)
    if len(hashes) <= 1:
        return CheckResult(
            CHECK_REGION_HASH_CONSISTENT, STATUS_PASSED, SEVERITY_INFO,
            f"region geometry hash consistent across downstream manifests: {sorted(hashes)}",
        )
    return CheckResult(
        CHECK_REGION_HASH_CONSISTENT, STATUS_FAILED, SEVERITY_ERROR,
        f"region geometry hash disagreement across downstream manifests: {sorted(hashes)}",
    )


def _check_downstream_dry_run_only(downstream: list[tuple[Path, dict[str, Any]]]) -> CheckResult:
    offenders: list[str] = []
    for path, data in downstream:
        mt = data.get("manifest_type")
        expected_mode = DOWNSTREAM_MANIFEST_MODE_FIELD.get(mt)
        if expected_mode is not None:
            actual_mode = data.get("mode")
            if actual_mode != expected_mode:
                offenders.append(f"{path.name}: mode={actual_mode!r} != {expected_mode!r}")
        # requires_network must be false where present; absence is fine for M001 region manifest.
        if "requires_network" in data and data["requires_network"] is not False:
            offenders.append(f"{path.name}: requires_network={data['requires_network']!r} != False")
    if not offenders:
        return CheckResult(
            CHECK_MANIFESTS_DRY_RUN_ONLY, STATUS_PASSED, SEVERITY_INFO,
            "every downstream manifest declares mode=dry-run (where applicable) and requires_network=false",
        )
    return CheckResult(
        CHECK_MANIFESTS_DRY_RUN_ONLY, STATUS_FAILED, SEVERITY_ERROR,
        f"downstream manifests not dry-run-only: {offenders}",
    )


# ---------------------------------------------------------------------------
# Side-effect policy checks
# ---------------------------------------------------------------------------


def _check_no_netcdf_files(output_root: Path) -> CheckResult:
    found = [str(p) for p in output_root.rglob("*.nc")]
    found.extend(str(p) for p in output_root.rglob("*.nc4"))
    if not found:
        return CheckResult(
            CHECK_NO_NC_FILES, STATUS_PASSED, SEVERITY_INFO,
            f"no NetCDF files under {_as_posix(output_root)}",
            artifact_path=_as_posix(output_root),
        )
    return CheckResult(
        CHECK_NO_NC_FILES, STATUS_FAILED, SEVERITY_ERROR,
        f"unexpected NetCDF files present under {_as_posix(output_root)}: {found}",
        artifact_path=_as_posix(output_root),
    )


def _check_no_directory(output_root: Path, subdir: str, *, check_id: str) -> CheckResult:
    target = output_root / subdir
    if not target.exists():
        return CheckResult(
            check_id, STATUS_PASSED, SEVERITY_INFO,
            f"no {subdir!r} directory under {_as_posix(output_root)}",
            artifact_path=_as_posix(target),
        )
    return CheckResult(
        check_id, STATUS_FAILED, SEVERITY_ERROR,
        f"unexpected {subdir!r} directory present under {_as_posix(output_root)}",
        artifact_path=_as_posix(target),
    )


# ---------------------------------------------------------------------------
# Product-schema validators (lazy NetCDF imports)
# ---------------------------------------------------------------------------


def validate_daily_product(
    path: Path,
    *,
    project_variable: str,
    expected_year: int | None = None,
    expected_units: str | tuple[str, ...] | None = None,
    precipitation_policy: str | None = None,
) -> CheckResult:
    """Validate a single daily-product NetCDF.

    Checks: variable name present; ``time`` / ``lat`` / ``lon`` coords;
    units match expectation if given; year coverage matches
    ``expected_year`` when given; at least one finite cell exists;
    not an all-NaN product. Returns a single ``CheckResult`` whose
    ``check_id`` is namespaced ``daily/{project_variable}/{year}``.
    """
    import numpy as np
    import xarray as xr

    check_id = f"daily/{project_variable}/{expected_year or 'any'}"
    if not path.is_file():
        return CheckResult(check_id, STATUS_FAILED, SEVERITY_ERROR,
                           f"daily product missing or not a regular file: {path}",
                           artifact_path=_as_posix(path))
    try:
        with xr.open_dataset(path) as ds:
            ds.load()
    except Exception as exc:  # noqa: BLE001 -- propagate as check failure
        return CheckResult(check_id, STATUS_FAILED, SEVERITY_ERROR,
                           f"could not open daily product {path}: {exc}",
                           artifact_path=_as_posix(path))
    if project_variable not in ds.data_vars:
        return CheckResult(check_id, STATUS_FAILED, SEVERITY_ERROR,
                           f"variable {project_variable!r} not in {list(ds.data_vars)}",
                           artifact_path=_as_posix(path))
    da = ds[project_variable]
    for coord in ("time", "lat", "lon"):
        if coord not in da.coords and coord not in da.dims:
            return CheckResult(check_id, STATUS_FAILED, SEVERITY_ERROR,
                               f"coord/dim {coord!r} missing from {project_variable}",
                               artifact_path=_as_posix(path))
    if expected_units is not None:
        units = da.attrs.get("units")
        candidates = (expected_units,) if isinstance(expected_units, str) else tuple(expected_units)
        if units not in candidates:
            return CheckResult(check_id, STATUS_FAILED, SEVERITY_ERROR,
                               f"units {units!r} not in expected {candidates!r}",
                               artifact_path=_as_posix(path))
    if expected_year is not None:
        try:
            dates = da["time"].dt
            in_range = dates.year == expected_year
            if project_variable == "pr" and precipitation_policy == PRECIPITATION_POLICY_LEGACY_UTC_MINUS_7:
                # The first UTC hours of January 1 contribute to this local day.
                in_range |= (dates.year == expected_year - 1) & (dates.month == 12) & (dates.day == 31)
        except AttributeError:
            return CheckResult(check_id, STATUS_FAILED, SEVERITY_ERROR,
                               "daily time coordinate does not contain dates",
                               artifact_path=_as_posix(path))
        if not in_range.size or not in_range.values.all():
            return CheckResult(check_id, STATUS_FAILED, SEVERITY_ERROR,
                               f"year coverage does not match expected year {expected_year}",
                               artifact_path=_as_posix(path))
    arr = np.asarray(da.values, dtype="float64")
    if np.isnan(arr).all():
        return CheckResult(check_id, STATUS_FAILED, SEVERITY_ERROR,
                           f"all values are NaN for {project_variable}",
                           artifact_path=_as_posix(path))
    finite_mask = np.isfinite(arr)
    if not finite_mask.any():
        return CheckResult(check_id, STATUS_FAILED, SEVERITY_ERROR,
                           f"no finite values for {project_variable}",
                           artifact_path=_as_posix(path))
    # All-zero is suspicious for precipitation / temperature; warn rather than fail.
    finite_values = arr[finite_mask]
    if finite_values.size > 0 and (finite_values == 0).all():
        return CheckResult(check_id, STATUS_WARNING, SEVERITY_WARNING,
                           f"all finite values are zero for {project_variable}",
                           artifact_path=_as_posix(path))
    return CheckResult(check_id, STATUS_PASSED, SEVERITY_INFO,
                       f"daily product {project_variable} for {expected_year or 'any'} ok",
                       artifact_path=_as_posix(path))


def validate_index_product(
    path: Path,
    *,
    index_id: str,
    expected_units: str | tuple[str, ...] | None = None,
) -> CheckResult:
    """Validate a single annual index-product NetCDF."""
    import numpy as np
    import xarray as xr

    check_id = f"index/{index_id}"
    if not path.is_file():
        return CheckResult(check_id, STATUS_FAILED, SEVERITY_ERROR,
                           f"index product missing or not a regular file: {path}",
                           artifact_path=_as_posix(path))
    try:
        # Count indices store numerical days. Keep their units and missing values.
        with xr.open_dataset(path, decode_timedelta=False) as ds:
            ds.load()
    except Exception as exc:  # noqa: BLE001
        return CheckResult(check_id, STATUS_FAILED, SEVERITY_ERROR,
                           f"could not open index product {path}: {exc}",
                           artifact_path=_as_posix(path))
    if index_id not in ds.data_vars:
        return CheckResult(check_id, STATUS_FAILED, SEVERITY_ERROR,
                           f"index variable {index_id!r} not in {list(ds.data_vars)}",
                           artifact_path=_as_posix(path))
    da = ds[index_id]
    if "time" not in da.coords and "time" not in da.dims:
        return CheckResult(check_id, STATUS_FAILED, SEVERITY_ERROR,
                           f"index {index_id!r} missing 'time' axis",
                           artifact_path=_as_posix(path))
    if expected_units is not None:
        units = da.attrs.get("units")
        candidates = (expected_units,) if isinstance(expected_units, str) else tuple(expected_units)
        if units not in candidates:
            return CheckResult(check_id, STATUS_FAILED, SEVERITY_ERROR,
                               f"index {index_id!r} units {units!r} not in expected {candidates!r}",
                               artifact_path=_as_posix(path))
    arr = np.asarray(da.values, dtype="float64")
    if np.isnan(arr).all():
        return CheckResult(check_id, STATUS_FAILED, SEVERITY_ERROR,
                           f"index {index_id!r} is all-NaN",
                           artifact_path=_as_posix(path))
    if not np.isfinite(arr).any():
        return CheckResult(check_id, STATUS_FAILED, SEVERITY_ERROR,
                           f"index {index_id!r} has no finite values",
                           artifact_path=_as_posix(path))
    return CheckResult(check_id, STATUS_PASSED, SEVERITY_INFO,
                       f"index product {index_id!r} ok",
                       artifact_path=_as_posix(path))


def _validate_stage_record(
    record: Any, stage: dict[str, Any], manifest_path: Path, output_root: Path, position: int,
) -> CheckResult:
    daily = stage["manifest_type"] == MANIFEST_TYPE_PREPROCESSING
    check_id = f"{manifest_path.name}/results/{position}"
    artifact = _as_posix(manifest_path)
    try:
        if not isinstance(record, dict):
            raise ValidationError("result must be an object")
        status = record.get("status")
        if daily and status == "deferred" and not record.get("output_path"):
            return CheckResult(check_id, STATUS_SKIPPED, SEVERITY_INFO,
                               record.get("reason") or "daily product deferred", artifact)
        if status not in (("preprocessed" if daily else "computed"), "skipped_existing"):
            raise ValidationError(f"stage result did not produce an output (status={status!r})")
        path = _run_member(output_root, stage.get("output_root"), record.get("output_path"))
        artifact = _as_posix(path)
        if daily:
            variable, year = record.get("project_variable"), record.get("year")
            if not isinstance(variable, str) or variable not in DAILY_UNITS or type(year) is not int:
                raise ValidationError(f"invalid daily product declaration: variable={variable!r}, year={year!r}")
            return validate_daily_product(path, project_variable=variable, expected_year=year,
                                          expected_units=DAILY_UNITS[variable],
                                          precipitation_policy=stage.get("precipitation_policy"))
        index_id = record.get("index_id")
        if not isinstance(index_id, str) or index_id not in INDEX_SPECS:
            raise ValidationError(f"unknown index_id: {index_id!r}")
        return validate_index_product(path, index_id=index_id, expected_units=INDEX_SPECS[index_id].units)
    except (OSError, ValueError, TypeError, OverflowError, RuntimeError) as exc:
        return CheckResult(check_id, STATUS_FAILED, SEVERITY_ERROR, str(exc), artifact)


def _check_products(
    downstream: list[tuple[Path, dict[str, Any]]], manifest_type: str, output_root: Path,
) -> CheckResult:
    check_id = PRODUCT_CHECKS[manifest_type]
    products: list[CheckResult] = []
    for path, stage in downstream:
        if stage.get("manifest_type") != manifest_type or stage.get("mode") == MODE_DRY_RUN:
            continue
        records = stage.get("results")
        if stage.get("mode") != MODE_EXECUTE or not isinstance(records, list) or not records:
            products.append(CheckResult(check_id, STATUS_FAILED, SEVERITY_ERROR,
                                        "expected execute mode and a non-empty results list", _as_posix(path)))
            continue
        products.extend(_validate_stage_record(row, stage, path, output_root, i) for i, row in enumerate(records))

    if not products:
        daily = manifest_type == MANIFEST_TYPE_PREPROCESSING
        kind = "daily" if daily else "index"
        directory = output_root / ("intermediate/daily" if daily else "derived/indices")
        return CheckResult(check_id, STATUS_SKIPPED, SEVERITY_INFO,
                           f"no {kind} products to validate under {_as_posix(directory)} (dry-run state)",
                           _as_posix(directory))
    counts = Counter(product.status for product in products)
    priority = (STATUS_FAILED, STATUS_WARNING, STATUS_PASSED, STATUS_SKIPPED)
    status = next(item for item in priority if counts[item])
    severity = {STATUS_FAILED: SEVERITY_ERROR, STATUS_WARNING: SEVERITY_WARNING}.get(status, SEVERITY_INFO)
    summary = ", ".join(f"{counts[item]} {item}" for item in priority if counts[item])
    return CheckResult(check_id, status, severity, summary, products=tuple(products))


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_validation(
    *,
    pipeline_manifest_path: Path,
    output_root: Path,
    mode: str = MODE_DRY_RUN,
) -> list[CheckResult]:
    """Run the canonical check sequence and return results in stable order."""
    if mode != MODE_DRY_RUN:
        raise ValidationError(f"pipeline mode {mode!r} is not one of {[MODE_DRY_RUN]}")

    results: list[CheckResult] = []
    if not pipeline_manifest_path.exists():
        results.append(CheckResult(
            CHECK_PIPELINE_MANIFEST_EXISTS, STATUS_FAILED, SEVERITY_ERROR,
            f"pipeline manifest not found: {pipeline_manifest_path}",
            artifact_path=_as_posix(pipeline_manifest_path),
        ))
        for cid in CANONICAL_CHECK_ORDER[1:]:
            results.append(CheckResult(
                cid, STATUS_SKIPPED, SEVERITY_INFO,
                "skipped: pipeline manifest missing",
            ))
        return results
    results.append(CheckResult(
        CHECK_PIPELINE_MANIFEST_EXISTS, STATUS_PASSED, SEVERITY_INFO,
        f"pipeline manifest found at {_as_posix(pipeline_manifest_path)}",
        artifact_path=_as_posix(pipeline_manifest_path),
    ))

    try:
        pipeline = load_pipeline_manifest(pipeline_manifest_path)
    except ValidationError as exc:
        results.append(CheckResult(
            CHECK_PIPELINE_MANIFEST_TYPE, STATUS_FAILED, SEVERITY_ERROR,
            f"pipeline manifest unreadable: {exc}",
            artifact_path=_as_posix(pipeline_manifest_path),
        ))
        for cid in CANONICAL_CHECK_ORDER[2:]:
            results.append(CheckResult(cid, STATUS_SKIPPED, SEVERITY_INFO,
                                       "skipped: pipeline manifest unreadable"))
        return results

    results.append(_check_manifest_type(pipeline, pipeline_manifest_path))
    results.append(_check_execution_status(pipeline, pipeline_manifest_path))
    results.append(_check_step_count(pipeline, pipeline_manifest_path))
    results.append(_check_step_order(pipeline, pipeline_manifest_path))
    existence, hashes, downstream = _read_step_outputs(pipeline, output_root)
    results.extend((existence, hashes))
    results.append(_check_requires_network(pipeline, pipeline_manifest_path))

    results.append(_check_region_id_consistent(downstream))
    results.append(_check_region_hash_consistent(downstream))
    results.append(_check_downstream_dry_run_only(downstream))

    results.append(_check_no_netcdf_files(output_root))
    results.append(_check_no_directory(output_root, "raw", check_id=CHECK_NO_RAW_DIR))
    results.append(_check_no_directory(output_root, "intermediate", check_id=CHECK_NO_INTERMEDIATE_DIR))
    results.append(_check_no_directory(output_root, "derived", check_id=CHECK_NO_DERIVED_DIR))

    for manifest_type in PRODUCT_CHECKS:
        results.append(_check_products(downstream, manifest_type, output_root))

    return results


def derive_execution_status(results: list[CheckResult]) -> str:
    has_failed = any(r.status == STATUS_FAILED for r in results)
    has_warning = any(r.status == STATUS_WARNING for r in results)
    if has_failed:
        return EXECUTION_STATUS_FAILED
    if has_warning:
        return EXECUTION_STATUS_PASSED_WITH_WARNINGS
    return EXECUTION_STATUS_PASSED


def _extract_region_provenance(
    pipeline: dict[str, Any] | None,
    output_root: Path,
) -> tuple[str, str]:
    """Pull (region_id, region_geometry_hash) from the M001 region manifest if available."""
    if pipeline is None:
        return "", ""
    for step in pipeline.get("steps") or []:
        if step.get("step_id") == "validate_region":
            try:
                path = _run_member(output_root, pipeline.get("output_root"), step.get("output_path"))
                data = _read_json_object(path, label="region manifest")
            except (OSError, ValueError, RuntimeError):
                return "", ""
            return data.get("region_id") or "", data.get("geometry_hash") or data.get("region_geometry_hash") or ""
    return "", ""


def build_validation_report(
    *,
    pipeline_manifest: dict[str, Any] | None,
    pipeline_manifest_path: Path,
    pipeline_manifest_hash: str | None,
    mode: str,
    output_root: Path,
    results: list[CheckResult],
    created_by: str,
) -> dict[str, Any]:
    region_id, region_geometry_hash = _extract_region_provenance(pipeline_manifest, output_root)
    return _build_report(
        {"pipeline_manifest_path": _as_posix(pipeline_manifest_path),
         "pipeline_manifest_hash": pipeline_manifest_hash or "", "region_id": region_id,
         "region_geometry_hash": region_geometry_hash, "run_id": (pipeline_manifest or {}).get("run_id", "")},
        mode, output_root, results, created_by,
    )


def validate_stage_manifest(
    path: Path, *, output_root: Path, mode: str = MODE_EXECUTE, created_by: str,
) -> dict[str, Any]:
    stage = _read_json_object(path, label="stage manifest")
    manifest_type = stage.get("manifest_type")
    if not isinstance(manifest_type, str) or manifest_type not in PRODUCT_CHECKS:
        raise ValidationError("expected a preprocessing or index manifest")
    if stage.get("mode") != mode:
        raise ValidationError(f"stage mode {stage.get('mode')!r} does not match validation mode {mode!r}")
    check = _check_products([(path, stage)], manifest_type, output_root)
    return _build_report(
        {"stage_manifest_path": _as_posix(path), "stage_manifest_hash": compute_file_hash(path),
         "region_id": stage.get("region_id", ""), "region_geometry_hash": stage.get("region_geometry_hash", "")},
        mode, output_root, [check], created_by,
    )


def _build_report(
    source: dict[str, Any], mode: str, output_root: Path, results: list[CheckResult], created_by: str,
) -> dict[str, Any]:
    if mode not in SUPPORTED_MODES:
        raise ValidationError(f"mode {mode!r} is not supported")
    counts = {STATUS_PASSED: 0, STATUS_WARNING: 0, STATUS_FAILED: 0, STATUS_SKIPPED: 0}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
    report: dict[str, Any] = {
        "manifest_type": MANIFEST_TYPE_VALIDATION,
        **source,
        "mode": mode,
        "output_root": _as_posix(output_root),
        "check_count": len(results),
        "passed_count": counts[STATUS_PASSED],
        "warning_count": counts[STATUS_WARNING],
        "failed_count": counts[STATUS_FAILED],
        "skipped_count": counts[STATUS_SKIPPED],
        "checks": [r.to_dict() for r in results],
        "created_by": created_by,
        "requires_network": False,
        "execution_status": derive_execution_status(results),
    }
    return report


def write_validation_report(output_path: Path, report: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False)
    output_path.write_text(text + "\n", encoding="utf-8")


__all__ = [
    "CANONICAL_CHECK_ORDER",
    "CHECK_DAILY_PRODUCTS",
    "CHECK_INDEX_PRODUCTS",
    "CHECK_MANIFESTS_DRY_RUN_ONLY",
    "CHECK_NO_DERIVED_DIR",
    "CHECK_NO_INTERMEDIATE_DIR",
    "CHECK_NO_NC_FILES",
    "CHECK_NO_RAW_DIR",
    "CHECK_PIPELINE_EXECUTION_STATUS",
    "CHECK_PIPELINE_MANIFEST_EXISTS",
    "CHECK_PIPELINE_MANIFEST_TYPE",
    "CHECK_PIPELINE_REQUIRES_NETWORK",
    "CHECK_PIPELINE_STEP_COUNT",
    "CHECK_PIPELINE_STEP_HASHES_MATCH",
    "CHECK_PIPELINE_STEP_ORDER",
    "CHECK_PIPELINE_STEP_OUTPUTS_EXIST",
    "CHECK_REGION_HASH_CONSISTENT",
    "CHECK_REGION_ID_CONSISTENT",
    "CheckResult",
    "EXECUTION_STATUS_FAILED",
    "EXECUTION_STATUS_PASSED",
    "EXECUTION_STATUS_PASSED_WITH_WARNINGS",
    "EXPECTED_STEP_ORDER",
    "INDEX_PRECIPITATION_IDS",
    "INDEX_TEMPERATURE_IDS",
    "MANIFEST_TYPE_VALIDATION",
    "MODE_DRY_RUN",
    "MODE_EXECUTE",
    "PRECIPITATION_DAILY_UNITS",
    "PRECIPITATION_DAILY_VARIABLE",
    "PIPELINE_MANIFEST_TYPE",
    "SEVERITY_ERROR",
    "SEVERITY_INFO",
    "SEVERITY_WARNING",
    "STATUS_FAILED",
    "STATUS_PASSED",
    "STATUS_SKIPPED",
    "STATUS_WARNING",
    "SUPPORTED_MODES",
    "TEMPERATURE_DAILY_UNITS",
    "TEMPERATURE_DAILY_VARIABLES",
    "ValidationError",
    "WIND_DAILY_UNITS_CANDIDATES",
    "build_validation_report",
    "compute_file_hash",
    "derive_execution_status",
    "load_pipeline_manifest",
    "run_validation",
    "validate_daily_product",
    "validate_index_product",
    "validate_stage_manifest",
    "write_validation_report",
]
