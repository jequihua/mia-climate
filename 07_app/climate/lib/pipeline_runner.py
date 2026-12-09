"""Local dry-run pipeline orchestration for milestone 008.

This module composes the M001-M007 script boundaries into one
auditable canonical dry-run sequence and writes a deterministic
``pipeline_manifest.json`` summarizing each step's command argv,
exit code, output path, and output SHA-256 hash.

The runner does **not** perform live CDS downloads, does **not**
open NetCDF in dry-run, and does **not** add new science. It only
re-invokes existing scripts via their ``main(argv)`` functions and
records the result.

``cdsapi`` and other heavy scientific dependencies are imported
lazily by the downstream scripts on the execute paths; this module
does not import them at module scope, and dry-run never triggers
the lazy load.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

MANIFEST_TYPE_PIPELINE = "era5_land_pipeline_run"

MODE_DRY_RUN = "dry-run"
SUPPORTED_MODES = frozenset({MODE_DRY_RUN})

STEP_STATUS_SUCCEEDED = "succeeded"
STEP_STATUS_FAILED = "failed"
STEP_STATUS_SKIPPED = "skipped"

EXECUTION_STATUS_COMPLETED_DRY_RUN = "completed_dry_run"
EXECUTION_STATUS_FAILED = "failed"

# Step identifiers. Eight canonical steps for the M001-M007 dry-run sequence.
STEP_VALIDATE_REGION = "validate_region"
STEP_PLAN_DOWNLOADS = "plan_downloads"
STEP_ACQUIRE_DAILY_STATS = "acquire_daily_stats_dry_run"
STEP_ACQUIRE_PRECIPITATION = "acquire_precipitation_dry_run"
STEP_PREPROCESS_DAILY_STATS = "preprocess_daily_stats_dry_run"
STEP_PREPROCESS_PRECIPITATION = "preprocess_precipitation_dry_run"
STEP_INDICES_TEMPERATURE = "indices_temperature_dry_run"
STEP_INDICES_PRECIPITATION = "indices_precipitation_dry_run"

CANONICAL_STEP_ORDER: tuple[str, ...] = (
    STEP_VALIDATE_REGION,
    STEP_PLAN_DOWNLOADS,
    STEP_ACQUIRE_DAILY_STATS,
    STEP_ACQUIRE_PRECIPITATION,
    STEP_PREPROCESS_DAILY_STATS,
    STEP_PREPROCESS_PRECIPITATION,
    STEP_INDICES_TEMPERATURE,
    STEP_INDICES_PRECIPITATION,
)


class PipelineRunnerError(ValueError):
    """Raised when the pipeline runner cannot orchestrate the canonical sequence."""


@dataclass(frozen=True)
class StepSpec:
    step_id: str
    description: str
    script_filename: str
    build_argv: Callable[[dict[str, Any]], list[str]]
    output_path_key: Callable[[dict[str, Any]], str]


@dataclass(frozen=True)
class StepResult:
    step_id: str
    script: str
    argv: tuple[str, ...]
    output_path: str
    output_hash: str | None
    exit_code: int
    status: str
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "step_id": self.step_id,
            "script": self.script,
            "argv": list(self.argv),
            "output_path": self.output_path,
            "exit_code": self.exit_code,
            "status": self.status,
        }
        if self.output_hash is not None:
            record["output_hash"] = self.output_hash
        if self.error is not None:
            record["error"] = self.error
        return record


# ---------------------------------------------------------------------------
# Step argv builders
# ---------------------------------------------------------------------------


def _argv_validate_region(config: dict[str, Any]) -> list[str]:
    region = config["region"]
    run = config["run"]
    return [
        "--region-id", region["region_id"],
        "--geometry", region["geometry_path"],
        "--output", run["region_manifest_path"],
    ]


def _argv_plan_downloads(config: dict[str, Any]) -> list[str]:
    run = config["run"]
    plan = config["download_plan"]
    return [
        "--region-manifest", run["region_manifest_path"],
        "--output", run["download_manifest_path"],
        "--start-year", str(plan["start_year"]),
        "--end-year", str(plan["end_year"]),
    ]


def _argv_acquire_daily_stats(config: dict[str, Any]) -> list[str]:
    run = config["run"]
    pipeline = config["pipeline"]
    return [
        "--download-manifest", run["download_manifest_path"],
        "--output", run["acquisition_manifest_path"],
        "--output-root", run["output_root"],
        "--mode", MODE_DRY_RUN,
        "--limit", str(pipeline["acquisition_daily_stats_limit"]),
    ]


def _argv_acquire_precipitation(config: dict[str, Any]) -> list[str]:
    run = config["run"]
    pipeline = config["pipeline"]
    argv = [
        "--download-manifest", run["download_manifest_path"],
        "--output", run["acquisition_manifest_precipitation_dry_run_path"],
        "--output-root", run["output_root"],
        "--mode", MODE_DRY_RUN,
    ]
    for request_id in pipeline["precipitation_acquisition_request_ids"]:
        argv.extend(["--request-id", request_id])
    return argv


def _argv_preprocess_daily_stats(config: dict[str, Any]) -> list[str]:
    run = config["run"]
    return [
        "--acquisition-manifest", run["acquisition_manifest_path"],
        "--download-manifest", run["download_manifest_path"],
        "--region-manifest", run["region_manifest_path"],
        "--output", run["preprocessing_manifest_path"],
        "--output-root", run["output_root"],
        "--mode", MODE_DRY_RUN,
    ]


def _argv_preprocess_precipitation(config: dict[str, Any]) -> list[str]:
    run = config["run"]
    pipeline = config["pipeline"]
    return [
        "--acquisition-manifest", run["acquisition_manifest_precipitation_dry_run_path"],
        "--download-manifest", run["download_manifest_path"],
        "--region-manifest", run["region_manifest_path"],
        "--output", run["preprocessing_manifest_precipitation_path"],
        "--output-root", run["output_root"],
        "--mode", MODE_DRY_RUN,
        "--precipitation-policy", pipeline["precipitation_policy"],
    ]


def _argv_indices_temperature(config: dict[str, Any]) -> list[str]:
    run = config["run"]
    return [
        "--preprocessing-manifest", run["preprocessing_manifest_path"],
        "--output", run["index_manifest_path"],
        "--output-root", run["output_root"],
        "--mode", MODE_DRY_RUN,
    ]


def _argv_indices_precipitation(config: dict[str, Any]) -> list[str]:
    run = config["run"]
    return [
        "--preprocessing-manifest", run["preprocessing_manifest_precipitation_path"],
        "--output", run["index_manifest_precipitation_path"],
        "--output-root", run["output_root"],
        "--mode", MODE_DRY_RUN,
        "--index-family", "precipitation",
    ]


# ---------------------------------------------------------------------------
# Step spec table
# ---------------------------------------------------------------------------


STEP_SPECS: tuple[StepSpec, ...] = (
    StepSpec(
        step_id=STEP_VALIDATE_REGION,
        description="Validate the canonical region polygon and write the region manifest.",
        script_filename="00_validate_region.py",
        build_argv=_argv_validate_region,
        output_path_key=lambda c: c["run"]["region_manifest_path"],
    ),
    StepSpec(
        step_id=STEP_PLAN_DOWNLOADS,
        description="Plan the ERA5-Land download requests for the configured year range.",
        script_filename="01_plan_downloads.py",
        build_argv=_argv_plan_downloads,
        output_path_key=lambda c: c["run"]["download_manifest_path"],
    ),
    StepSpec(
        step_id=STEP_ACQUIRE_DAILY_STATS,
        description="Dry-run daily-statistics acquisition (first N requests).",
        script_filename="02_download_era5_land.py",
        build_argv=_argv_acquire_daily_stats,
        output_path_key=lambda c: c["run"]["acquisition_manifest_path"],
    ),
    StepSpec(
        step_id=STEP_ACQUIRE_PRECIPITATION,
        description="Dry-run precipitation acquisition for the configured H1+H2 chunks.",
        script_filename="02_download_era5_land.py",
        build_argv=_argv_acquire_precipitation,
        output_path_key=lambda c: c["run"]["acquisition_manifest_precipitation_dry_run_path"],
    ),
    StepSpec(
        step_id=STEP_PREPROCESS_DAILY_STATS,
        description="Dry-run daily-statistics preprocessing.",
        script_filename="03_preprocess_daily.py",
        build_argv=_argv_preprocess_daily_stats,
        output_path_key=lambda c: c["run"]["preprocessing_manifest_path"],
    ),
    StepSpec(
        step_id=STEP_PREPROCESS_PRECIPITATION,
        description="Dry-run precipitation preprocessing under the configured policy.",
        script_filename="03_preprocess_daily.py",
        build_argv=_argv_preprocess_precipitation,
        output_path_key=lambda c: c["run"]["preprocessing_manifest_precipitation_path"],
    ),
    StepSpec(
        step_id=STEP_INDICES_TEMPERATURE,
        description="Dry-run temperature climate indices.",
        script_filename="04_compute_indices.py",
        build_argv=_argv_indices_temperature,
        output_path_key=lambda c: c["run"]["index_manifest_path"],
    ),
    StepSpec(
        step_id=STEP_INDICES_PRECIPITATION,
        description="Dry-run precipitation climate indices.",
        script_filename="04_compute_indices.py",
        build_argv=_argv_indices_precipitation,
        output_path_key=lambda c: c["run"]["index_manifest_precipitation_path"],
    ),
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def compute_file_hash(path: Path) -> str:
    """Return a stable ``sha256:<hex>`` over the bytes of ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def load_config(path: Path) -> dict[str, Any]:
    """Read and minimally validate a pipeline config (e.g. configs/rbmn_local.json)."""
    if not path.exists():
        raise PipelineRunnerError(f"config not found: {path}")
    if not path.is_file():
        raise PipelineRunnerError(f"config path is not a file: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PipelineRunnerError(f"config is not valid JSON: {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise PipelineRunnerError(
            f"config must be a JSON object, got {type(data).__name__}: {path}"
        )
    for required_top in ("region", "run", "download_plan", "pipeline"):
        if required_top not in data:
            raise PipelineRunnerError(
                f"config {path} is missing required top-level key: {required_top!r}"
            )
    return data


def _as_posix(path: Path | str) -> str:
    return str(path).replace("\\", "/")


def _load_script_main(script_filename: str, *, repo_root: Path) -> Callable[[list[str] | None], int]:
    """Load a digit-prefixed script via ``importlib.util`` and return its ``main``.

    The numbered script filenames (e.g. ``02_download_era5_land.py``) are
    not importable as a normal module, so the tests and now this runner
    use ``importlib.util`` to load them on demand. Loading is deferred
    until step execution so ``import lib.pipeline_runner`` stays light.
    """
    import importlib.util

    script_path = repo_root / "scripts" / script_filename
    if not script_path.exists():
        raise PipelineRunnerError(f"script not found: {script_path}")
    module_name = f"pipeline_runner__script__{script_filename.replace('.', '_').replace('/', '_')}"
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise PipelineRunnerError(f"could not load script: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    main_fn = getattr(module, "main", None)
    if not callable(main_fn):
        raise PipelineRunnerError(f"script has no callable main(): {script_path}")
    return main_fn  # type: ignore[return-value]


def default_step_runner(
    spec: StepSpec, argv: list[str], *, repo_root: Path
) -> tuple[int, str | None]:
    """Default real-script runner: load the script via importlib and call main(argv).

    Returns ``(exit_code, error_message_or_None)``. Exceptions are
    captured as exit code 2 plus an error message so the manifest
    records the failure rather than crashing the runner.
    """
    try:
        main_fn = _load_script_main(spec.script_filename, repo_root=repo_root)
        exit_code = int(main_fn(argv))
    except SystemExit as exc:
        # argparse / scripts that call ``raise SystemExit(rc)``.
        exit_code = int(exc.code) if exc.code is not None else 0
        return exit_code, None
    except Exception as exc:  # noqa: BLE001 - capture into manifest, do not abort the runner
        return 2, f"{type(exc).__name__}: {exc}"
    return exit_code, None


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_pipeline(
    config: dict[str, Any],
    *,
    repo_root: Path,
    mode: str = MODE_DRY_RUN,
    step_runner: Callable[..., tuple[int, str | None]] | None = None,
) -> list[StepResult]:
    """Run the canonical eight-step dry-run sequence in order.

    Stops on the first failed step; subsequent steps are recorded as
    ``status = "skipped"`` (with exit_code -1 and no output_hash).

    ``step_runner`` defaults to ``default_step_runner``; tests inject a
    fake to avoid invoking the real scripts.
    """
    if mode not in SUPPORTED_MODES:
        raise PipelineRunnerError(
            f"mode {mode!r} is not one of {sorted(SUPPORTED_MODES)}; "
            "M008 only supports dry-run"
        )
    runner = step_runner or default_step_runner
    results: list[StepResult] = []
    aborted = False
    for spec in STEP_SPECS:
        argv = list(spec.build_argv(config))
        output_path_str = _as_posix(spec.output_path_key(config))
        if aborted:
            results.append(
                StepResult(
                    step_id=spec.step_id,
                    script=spec.script_filename,
                    argv=tuple(argv),
                    output_path=output_path_str,
                    output_hash=None,
                    exit_code=-1,
                    status=STEP_STATUS_SKIPPED,
                )
            )
            continue
        exit_code, error = runner(spec, argv, repo_root=repo_root)
        output_hash: str | None = None
        if exit_code == 0:
            output_file = Path(output_path_str)
            if output_file.exists():
                output_hash = compute_file_hash(output_file)
            else:
                # Step claimed success but did not produce its declared output.
                exit_code = 2
                error = f"declared output missing: {output_path_str}"
        status = STEP_STATUS_SUCCEEDED if exit_code == 0 else STEP_STATUS_FAILED
        results.append(
            StepResult(
                step_id=spec.step_id,
                script=spec.script_filename,
                argv=tuple(argv),
                output_path=output_path_str,
                output_hash=output_hash,
                exit_code=exit_code,
                status=status,
                error=error,
            )
        )
        if status != STEP_STATUS_SUCCEEDED:
            aborted = True
    return results


def derive_execution_status(results: list[StepResult]) -> str:
    """Top-level pipeline status: completed only if every step succeeded."""
    if results and all(r.status == STEP_STATUS_SUCCEEDED for r in results):
        return EXECUTION_STATUS_COMPLETED_DRY_RUN
    return EXECUTION_STATUS_FAILED


def build_pipeline_manifest(
    *,
    config: dict[str, Any],
    config_path: Path,
    config_hash: str,
    mode: str,
    results: list[StepResult],
    created_by: str,
) -> dict[str, Any]:
    """Assemble the deterministic pipeline manifest dict."""
    if mode not in SUPPORTED_MODES:
        raise PipelineRunnerError(f"mode {mode!r} is not supported")
    succeeded = sum(1 for r in results if r.status == STEP_STATUS_SUCCEEDED)
    failed = sum(1 for r in results if r.status == STEP_STATUS_FAILED)
    skipped = sum(1 for r in results if r.status == STEP_STATUS_SKIPPED)
    run = config["run"]
    failed_step: str | None = None
    for r in results:
        if r.status == STEP_STATUS_FAILED:
            failed_step = r.step_id
            break
    manifest: dict[str, Any] = {
        "manifest_type": MANIFEST_TYPE_PIPELINE,
        "config_path": _as_posix(config_path),
        "config_hash": config_hash,
        "mode": mode,
        "run_id": run["run_id"],
        "output_root": run["output_root"],
        "step_count": len(results),
        "succeeded_count": succeeded,
        "failed_count": failed,
        "skipped_count": skipped,
        "steps": [r.to_dict() for r in results],
        "created_by": created_by,
        "requires_network": False,
        "execution_status": derive_execution_status(results),
    }
    if failed_step is not None:
        manifest["failed_step"] = failed_step
    return manifest


def write_pipeline_manifest(output_path: Path, manifest: dict[str, Any]) -> None:
    """Write the pipeline manifest as deterministic JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False)
    output_path.write_text(text + "\n", encoding="utf-8")


__all__ = [
    "CANONICAL_STEP_ORDER",
    "EXECUTION_STATUS_COMPLETED_DRY_RUN",
    "EXECUTION_STATUS_FAILED",
    "MANIFEST_TYPE_PIPELINE",
    "MODE_DRY_RUN",
    "PipelineRunnerError",
    "STEP_ACQUIRE_DAILY_STATS",
    "STEP_ACQUIRE_PRECIPITATION",
    "STEP_INDICES_PRECIPITATION",
    "STEP_INDICES_TEMPERATURE",
    "STEP_PLAN_DOWNLOADS",
    "STEP_PREPROCESS_DAILY_STATS",
    "STEP_PREPROCESS_PRECIPITATION",
    "STEP_SPECS",
    "STEP_STATUS_FAILED",
    "STEP_STATUS_SKIPPED",
    "STEP_STATUS_SUCCEEDED",
    "STEP_VALIDATE_REGION",
    "SUPPORTED_MODES",
    "StepResult",
    "StepSpec",
    "build_pipeline_manifest",
    "compute_file_hash",
    "default_step_runner",
    "derive_execution_status",
    "load_config",
    "run_pipeline",
    "write_pipeline_manifest",
]

# Hourly configuration is an opt-in local workflow. Import the scientific extras
# inside this branch so the daily dry-run still works without them.
def _request_coverage(records, expected, dates):
    """Report the union of qualified hours, clipped to this request's exact UTC grid."""
    import numpy as np
    from .hourly_assets import _hour_ranges, _iso

    hour = np.timedelta64(1, "h")
    combined = dict(requested_dates=dates, expected_hours=len(expected),
                    requested_start_utc=_iso(expected[0]), requested_end_utc=_iso(expected[-1]))
    for ranges, count in (("hour_ranges", "observed_hours"), ("available_hour_ranges", "available_hours")):
        parts = [np.arange(np.datetime64(first[:-1], "h"), np.datetime64(last[:-1], "h") + hour, hour)
                 for r in records for first, last in r[ranges]]
        hours = np.intersect1d(expected, np.concatenate(parts)) if parts else expected[:0]
        combined[ranges], combined[count] = _hour_ranges(hours), len(hours)
        if ranges == "hour_ranges":
            combined["first_utc"] = _iso(hours[0]) if hours.size else None
            combined["last_utc"] = _iso(hours[-1]) if hours.size else None
            combined["service_lag_hours"] = int((expected[-1] - hours[-1]) / hour) if hours.size else None
    combined["missing_hours"] = len(expected) - combined["available_hours"]
    combined["coverage"] = "partial" if combined["missing_hours"] else "complete"
    return combined


def _qualify_request(config_root, request, asset, prior_requests, regional_paths):
    from .acquisition import resolve_target_path
    from .hourly_assets import _requested_hours, inspect_hourly_asset

    payload = request["payload"]
    expected = _requested_hours(payload)
    dates = [f"{payload['year']}-{payload['month'][0]}-{day}" for day in payload["day"]]
    records, covered_dates = {}, set()
    for prior_id, summary in prior_requests.items():
        for record in summary.get("responses", [summary]):
            origin_id = record.get("source_request_id", prior_id)
            source_dates = record.get("source_requested_dates", record["requested_dates"])
            digest = record["sha256"]
            binding = (origin_id, digest)
            if binding in records or not set(dates).intersection(source_dates):
                continue
            # Requalify the original response with its own calendar and bound
            # region. A broader month's file can supply a narrower lag request.
            if any(day[:7] != dates[0][:7] for day in source_dates):
                raise PipelineRunnerError("prior response has an incompatible request calendar")
            original = dict(request, payload=dict(payload, day=[day[8:] for day in source_dates]))
            checked = inspect_hourly_asset(regional_paths[digest], original)
            records[binding] = dict(checked, sha256=digest, requested_dates=source_dates,
                                    source_request_id=origin_id, source_requested_dates=source_dates)
            covered_dates.update(source_dates)
    if asset is not None:
        path = resolve_target_path(config_root, asset["path"])
        digest = compute_file_hash(path)
        if digest != asset["sha256"]:
            raise PipelineRunnerError("raw file differs from its pinned SHA-256")
        # A local response may have the same bytes under a new request ID.
        # Only a broader archived file needs the historical-calendar projection.
        previous = next((r for r in records.values() if r["sha256"] == digest), None)
        outside_request = (previous is not None
                           and _request_coverage([previous], expected, dates)["observed_hours"] < previous["observed_hours"])
        if not outside_request:
            checked = inspect_hourly_asset(path, request)
            records[request["request_id"], digest] = dict(
                checked, sha256=digest, requested_dates=dates,
                source_request_id=request["request_id"], source_requested_dates=dates)
            regional_paths[digest] = path
            covered_dates.update(dates)
    if set(dates) - covered_dates:
        raise PipelineRunnerError("planned dates need a named local response or qualified prior coverage")

    responses = list(records.values())
    coverage = _request_coverage(responses, expected, dates)
    if len(responses) == 1:
        single = responses[0]
        if single["source_requested_dates"] == dates:
            return dict(single, **coverage)
        # Whole-file diagnostics (such as missing grid-cell counts) belong
        # to the original response, even when it supplies only one lag day.
        return dict(coverage, sha256=single["sha256"], responses=responses)
    return dict(coverage, responses=responses)


def plan_hourly_region(config_root, region_id, region):
    """Build the same regional plan for acquisition and exchange qualification."""
    from datetime import date
    from .acquisition import resolve_target_path
    from .download_plan import build_ecofill_manifest
    from .regions import load_region_manifest

    region_path = region["region_manifest"]
    metadata = load_region_manifest(resolve_target_path(config_root, region_path))
    if metadata["region_id"] != region_id:
        raise PipelineRunnerError("region and manifest identity mismatch")
    options = dict(region["plan"])
    for key in ("start_date", "end_date", "fit_start_date", "fit_end_date"):
        options[key] = date.fromisoformat(options[key]) if options.get(key) is not None else None
    if type(options["exterior_hour"]) is not bool:
        raise PipelineRunnerError("exterior_hour must be boolean")
    return build_ecofill_manifest(region_manifest=metadata, region_manifest_path=Path(region_path),
                                  created_by="ecofill-t2m", **options)


def _hourly_region(config_root, region_id, region, prior, paths, availability):
    from .acquisition import resolve_target_path
    from .ecofill_temperature import _identity, extract_hourly_temperature

    plan = plan_hourly_region(config_root, region_id, region)
    assets = region["assets"]
    planned = {r["request_id"] for r in plan["requests"]}
    requests = {}
    regional_paths = {}
    frozen = None
    geometry_id = _identity([plan["region_geometry_hash"], plan["bbox_north_west_south_east"]])
    if prior:
        old_manifest, old_folder, mappings, _ = prior
        old_info = old_manifest["availability"]["region_inputs"][region_id]
        if geometry_id != old_info["geometry_id"]:
            raise PipelineRunnerError("append region geometry mismatch")
        if "stations" in region and _identity(region["stations"]) != old_info["stations_id"]:
            raise PipelineRunnerError("append station configuration mismatch")
        stations_id = old_info["stations_id"]
        frozen = mappings[region_id]
        old_hashes = set(old_manifest["regions"][region_id]["raw_hashes"])
        for name, binding in old_manifest["members"].items():
            if name.startswith("raw/") and binding["sha256"] in old_hashes:
                regional_paths[binding["sha256"]] = resolve_target_path(old_folder, name)
        requests.update(old_manifest["availability"]["requests"][region_id])
    else:
        stations_id = _identity(region["stations"])
    if set(assets) - planned:
        raise PipelineRunnerError("raw assets contain an unplanned request ID")
    prior_requests = requests.copy()
    for request in plan["requests"]:
        request_id = request["request_id"]
        requests[request_id] = _qualify_request(config_root, request, assets.get(request_id),
                                                prior_requests, regional_paths)
    extracted = extract_hourly_temperature(regional_paths.values(), None if prior else region["stations"],
                                           frozen_mapping=frozen)
    if extracted["raw_hashes"] != sorted(regional_paths):
        raise PipelineRunnerError("raw bytes changed after request qualification")
    paths.update({digest[7:] + ".nc": path for digest, path in regional_paths.items()})
    availability["requests"][region_id] = requests
    availability["region_inputs"][region_id] = dict(geometry_id=geometry_id, stations_id=stations_id,
                                                    plan_id=_identity(plan), raw_windows=plan["raw_windows"])
    return extracted, plan


def _hourly_fit(target, reference, context, extraction, temporal, plan):
    from .ecofill_exchange import station_grid_id
    from .ecofill_temperature import (
        _identity, _row_mask, _utc, align_hourly_temperature, correction_context, reference_permissions,
    )

    policy = target["fit"]
    if reference is None:
        reference = dict(utc=[], source_id="no_reference_rows", values_c=[], source_present=[],
                         authenticated=[], permitted=[], kind=[])
    stamps = [_utc(t) for t in reference["utc"]]
    size = len(stamps)
    present = _row_mask(reference["source_present"], size)
    permitted = _row_mask(reference["permitted"], size)
    truth = _row_mask(reference["authenticated"], size)
    kinds = reference["kind"]
    if len(kinds) != size or any(k not in ("supplied", "prediction") for k in kinds):
        raise PipelineRunnerError("invalid reference kind")
    # Denied observations and model predictions cannot donate fit or choice
    # truth indirectly through a supplied descendant.
    forbidden = [(target["reference_id"], t) for t, kind, keep, exists in zip(stamps, kinds, permitted, present)
                 if kind != "supplied" or not keep or not exists]
    admitted, _ = reference_permissions(target["reference_id"], stamps, physical_sources=context["physical_sources"],
                                        parents=context["parents"], confirmation=forbidden, outer_block=[], inner_block=[])
    fit_rows, choices = (_row_mask(policy[k], size) for k in ("fit_rows", "choice_rows"))
    fit_window = plan["fit_window"] or plan["query_window"]
    query_window = plan["query_window"]
    for stamp, fitting, choosing in zip(stamps, fit_rows, choices):
        day = stamp.date().isoformat()
        in_fit = fit_window["start_date"] <= day <= fit_window["end_date"]
        in_query = query_window["start_date"] <= day <= query_window["end_date"]
        if (fitting and not in_fit) or (choosing and not (in_fit or in_query)):
            raise PipelineRunnerError("fit or choice timestamp outside its planned window")
    hourly = extraction["era_raw_c"][target["station_id"]]
    raw = align_hourly_temperature(extraction["utc"], hourly, stamps, **temporal)["era_raw_c"]
    return correction_context(**context, timestamps=stamps, era_raw_c=raw, original_reference_c=reference["values_c"],
                              original_value_id=reference["source_id"], authenticated=truth & admitted,
                              fit_rows=fit_rows, choice_rows=choices, policy=policy["policy"],
                              source_id=extraction["asset_version"], alignment_id=_identity(temporal),
                              grid_id=station_grid_id(extraction["mapping"], target["station_id"]))


def _hourly_target(target, scope, extraction, plan, prior):
    from .ecofill_temperature import _utc

    context = {k: target[k] for k in ("target_id", "reference_id", "physical_sources",
                                       "confirmation", "outer_block", "inner_block")}
    context["scope"] = scope
    parents = {}
    for entry in target["parents"]:
        child = tuple(entry["child"])
        parents.setdefault(child, []).extend(tuple(p) for p in entry["parents"])
    context["parents"] = parents
    temporal = dict(cadence_minutes=plan["cadence_minutes"], convention=plan["alignment"], replay=False)
    if target["panel"] in ("C3", "C4") and plan["lag_hours"] != 24:
        raise PipelineRunnerError("lagged panels require 24h planning support")
    queries = [_utc(t) for t in target["query_utc"]]
    if not queries or any(not plan["query_window"]["start_date"] <= t.date().isoformat()
                          <= plan["query_window"]["end_date"] for t in queries):
        raise PipelineRunnerError("empty or out-of-window target query grid")
    reference = target.get("reference")
    if prior:
        manifest, _, _, fits = prior
        name = target["target_id"]
        saved = fits[name]
        old_ctx = manifest["targets"][name]
        if ("fit" in target or target["saved_calibration_id"] != saved["calibration_id"]
                or old_ctx["region_id"] != target["region_id"] or old_ctx["station_id"] != target["station_id"]):
            raise PipelineRunnerError("append requires the pinned prior target, station and calibration")
        if min(queries) <= _utc(manifest["coverage"][name]["requested"][1]):
            raise PipelineRunnerError("append query overlaps the prior prediction period")
        fit = saved
    else:
        if "saved_calibration_id" in target:
            raise PipelineRunnerError("saved calibration requires a pinned prior exchange")
        fit = _hourly_fit(target, reference, context, extraction, temporal, plan)
    return dict(region_id=target["region_id"], station_id=target["station_id"], temporal=temporal, fit=fit,
                query_utc=queries, feature_inputs=dict(context, panel=target["panel"], reference=reference))


def run_ecofill_pipeline(config_path: Path, output: Path) -> dict[str, Any]:
    """Qualify named local responses against the plan, publish, and reopen one new version."""
    from .acquisition import resolve_target_path
    from .ecofill_exchange import validate_exchange, write_exchange
    from .ecofill_temperature import _identity, _required_id

    config_path, output = Path(config_path), Path(output)
    config_root = config_path.resolve().parent
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["profile"] != "ecofill-t2m" or config["scope"] not in ("application", "evaluation"):
        raise PipelineRunnerError("expected an offline ecofill-t2m application or evaluation config")
    if output.exists():
        raise PipelineRunnerError("exchange output must be a new directory")
    scope = config["scope"]
    availability = dict(config["availability"], requests={}, region_inputs={})
    prior = None
    if "prior_exchange" in config:
        pin = config["prior_exchange"]
        _required_id(pin["version_id"], "prior version")
        previous = resolve_target_path(config_root, pin["path"])
        if output.resolve().is_relative_to(previous.resolve()):
            raise PipelineRunnerError("append output is inside the prior exchange")
        old = validate_exchange(previous, expected_scope=scope, expected_version=pin["version_id"])
        mappings, calibrations = (json.loads(resolve_target_path(previous, name).read_text(encoding="utf-8"))
                                  for name in ("station_mapping.json", "calibration.json"))
        prior = old, previous, mappings, calibrations["targets"]
        availability["prior_exchange"] = dict(version_id=old["version_id"], manifest_sha256=compute_file_hash(previous / "manifest.json"))
    paths, regions, plans = {}, {}, {}
    for name, region in config["regions"].items():
        regions[name], plans[name] = _hourly_region(config_root, name, region, prior, paths, availability)
    targets = [_hourly_target(t, scope, regions[t["region_id"]], plans[t["region_id"]], prior)
               for t in config["targets"]]
    product = Path(__file__).resolve().parents[1]
    sources = ("lib/pipeline_runner.py", "lib/ecofill_exchange.py", "lib/ecofill_temperature.py",
               "lib/regions.py", "lib/download_plan.py", "lib/hourly_assets.py", "lib/acquisition.py",
               "scripts/10_prepare_ecofill_predictors.py")
    code_id = _identity({name: compute_file_hash(product / name) for name in sources})
    result = write_exchange(output, scope=scope, regions=regions, targets=targets, raw_assets=paths,
                            config_id=_identity(config), code_id=code_id, availability=availability)
    exclusions = {t["fit"]["target_id"]: t["fit"]["exclusions_id"] for t in targets}
    published = validate_exchange(output, expected_scope=scope, expected_version=result["version_id"],
                                  expected_exclusions=exclusions)
    if prior:
        validate_exchange(previous, expected_scope=scope, expected_version=pin["version_id"])
        if compute_file_hash(previous / "manifest.json") != availability["prior_exchange"]["manifest_sha256"]:
            raise PipelineRunnerError("prior manifest bytes changed during append")
    return published
