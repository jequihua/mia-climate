"""ERA5-Land download planning helpers.

Pure helpers for milestone 002. They build a deterministic, reviewable
"download plan" manifest from a region manifest produced by milestone 001.

No code in this module talks to Copernicus, imports ``cdsapi``, opens
NetCDF files, or hits the network. The planned request payloads are
designed so a future adapter can hand them to the CDS API without
recomputation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

from .regions import (
    REGION_MANIFEST_REQUIRED_FIELDS,
    RegionValidationError,
    load_region_manifest,
)

DAILY_STATISTICS_DATASET = "derived-era5-land-daily-statistics"
HOURLY_PRECIPITATION_DATASET = "reanalysis-era5-land"

DAILY_STATISTICS_FREQUENCY = "6_hourly"
DAILY_STATISTICS_TIME_ZONE = "utc-07:00"

HOURLY_PRECIPITATION_DATA_FORMAT = "netcdf"
HOURLY_PRECIPITATION_DOWNLOAD_FORMAT = "unarchived"

MIN_PLANNABLE_YEAR = 1950
MAX_PLANNABLE_YEAR = 2100
PLANNABLE_YEAR_WINDOW_RATIONALE = (
    "ERA5-Land begins in 1950-01-01 per the CDS dataset documentation; an "
    "upper bound of 2100 is a generous future-proof cap well beyond any "
    "near-term run. This is a planning guard against typos and inverted "
    "ranges, not a CDS availability claim."
)

MONTHS = tuple(f"{m:02d}" for m in range(1, 13))
DAYS = tuple(f"{d:02d}" for d in range(1, 32))
HOURS = tuple(f"{h:02d}:00" for h in range(0, 24))

PRECIPITATION_SEMESTERS = (
    {"chunk_id": "H1", "months": tuple(f"{m:02d}" for m in range(1, 7))},
    {"chunk_id": "H2", "months": tuple(f"{m:02d}" for m in range(7, 13))},
)


@dataclass(frozen=True)
class DailyStatisticVariable:
    project_variable: str
    cds_variable: str
    daily_statistic: str


DAILY_STATISTIC_VARIABLES: tuple[DailyStatisticVariable, ...] = (
    DailyStatisticVariable("tmax", "2m_temperature", "daily_maximum"),
    DailyStatisticVariable("tmin", "2m_temperature", "daily_minimum"),
    DailyStatisticVariable("tmean", "2m_temperature", "daily_mean"),
    DailyStatisticVariable("u10m", "10m_u_component_of_wind", "daily_mean"),
    DailyStatisticVariable("v10m", "10m_v_component_of_wind", "daily_mean"),
)

HOURLY_PRECIPITATION_PROJECT_VARIABLE = "pr"
HOURLY_PRECIPITATION_CDS_VARIABLE = "total_precipitation"

HOURLY_TEMPERATURE_PROJECT_VARIABLE = "t2m"
HOURLY_TEMPERATURE_CDS_VARIABLE = "2m_temperature"


class DownloadPlanError(ValueError):
    """Raised when a download plan cannot be constructed."""


def validate_year_range(start_year: int, end_year: int) -> tuple[int, int]:
    """Confirm ``start_year`` and ``end_year`` form a usable inclusive range."""
    if not isinstance(start_year, int) or isinstance(start_year, bool):
        raise DownloadPlanError(f"start_year must be an int, got {type(start_year).__name__}")
    if not isinstance(end_year, int) or isinstance(end_year, bool):
        raise DownloadPlanError(f"end_year must be an int, got {type(end_year).__name__}")
    if start_year > end_year:
        raise DownloadPlanError(
            f"start_year ({start_year}) must be <= end_year ({end_year})"
        )
    if start_year < MIN_PLANNABLE_YEAR or end_year > MAX_PLANNABLE_YEAR:
        raise DownloadPlanError(
            f"year range [{start_year}, {end_year}] is outside the plannable window "
            f"[{MIN_PLANNABLE_YEAR}, {MAX_PLANNABLE_YEAR}]"
        )
    return start_year, end_year


def _check_region_manifest(manifest: dict[str, Any]) -> None:
    missing = [f for f in REGION_MANIFEST_REQUIRED_FIELDS if f not in manifest]
    if missing:
        raise DownloadPlanError(
            f"region manifest is missing required fields: {missing}"
        )


def _daily_statistics_request_id(project_variable: str, year: int) -> str:
    return f"era5_daily_stats__{project_variable}__{year}"


def _hourly_precipitation_request_id(year: int, chunk_id: str) -> str:
    return f"era5_hourly_pr__{year}_{chunk_id}"


def _daily_statistics_output_path(project_variable: str, year: int) -> str:
    return f"raw/era5_land/daily_statistics/{project_variable}/{year}.nc"


def _hourly_precipitation_output_path(year: int, chunk_id: str) -> str:
    return f"raw/era5_land/hourly_precipitation/{year}_{chunk_id}.nc"


def build_daily_statistics_requests(
    *, region_manifest: dict[str, Any], start_year: int, end_year: int
) -> list[dict[str, Any]]:
    """One request per (project variable, year) for ERA5-Land daily statistics."""
    _check_region_manifest(region_manifest)
    validate_year_range(start_year, end_year)
    area = list(region_manifest["bbox_north_west_south_east"])
    requests: list[dict[str, Any]] = []
    for variable in DAILY_STATISTIC_VARIABLES:
        for year in range(start_year, end_year + 1):
            payload = {
                "variable": [variable.cds_variable],
                "daily_statistic": variable.daily_statistic,
                "year": str(year),
                "month": list(MONTHS),
                "day": list(DAYS),
                "time_zone": DAILY_STATISTICS_TIME_ZONE,
                "frequency": DAILY_STATISTICS_FREQUENCY,
                "area": area,
            }
            requests.append(
                {
                    "request_id": _daily_statistics_request_id(
                        variable.project_variable, year
                    ),
                    "request_kind": "daily_statistics",
                    "dataset": DAILY_STATISTICS_DATASET,
                    "project_variables": [variable.project_variable],
                    "cds_variables": [variable.cds_variable],
                    "year": year,
                    "output_path": _daily_statistics_output_path(
                        variable.project_variable, year
                    ),
                    "payload": payload,
                }
            )
    return requests


def build_hourly_precipitation_requests(
    *, region_manifest: dict[str, Any], start_year: int, end_year: int
) -> list[dict[str, Any]]:
    """Two semester requests per year for ERA5-Land hourly total precipitation."""
    _check_region_manifest(region_manifest)
    validate_year_range(start_year, end_year)
    area = list(region_manifest["bbox_north_west_south_east"])
    requests: list[dict[str, Any]] = []
    for year in range(start_year, end_year + 1):
        for semester in PRECIPITATION_SEMESTERS:
            chunk_id: str = semester["chunk_id"]
            months: tuple[str, ...] = semester["months"]
            payload = {
                "variable": [HOURLY_PRECIPITATION_CDS_VARIABLE],
                "year": str(year),
                "month": list(months),
                "day": list(DAYS),
                "time": list(HOURS),
                "data_format": HOURLY_PRECIPITATION_DATA_FORMAT,
                "download_format": HOURLY_PRECIPITATION_DOWNLOAD_FORMAT,
                "area": area,
            }
            requests.append(
                {
                    "request_id": _hourly_precipitation_request_id(year, chunk_id),
                    "request_kind": "hourly_precipitation",
                    "dataset": HOURLY_PRECIPITATION_DATASET,
                    "project_variables": [HOURLY_PRECIPITATION_PROJECT_VARIABLE],
                    "cds_variables": [HOURLY_PRECIPITATION_CDS_VARIABLE],
                    "year": year,
                    "chunk_id": chunk_id,
                    "output_path": _hourly_precipitation_output_path(year, chunk_id),
                    "payload": payload,
                }
            )
    return requests


def _temperature_payload(region_manifest: dict[str, Any], year: int, months: list[str],
                         days: list[str]) -> dict[str, Any]:
    return {
        "variable": [HOURLY_TEMPERATURE_CDS_VARIABLE],
        "year": str(year),
        "month": months,
        "day": days,
        "time": list(HOURS),
        "data_format": HOURLY_PRECIPITATION_DATA_FORMAT,
        "download_format": HOURLY_PRECIPITATION_DOWNLOAD_FORMAT,
        "area": list(region_manifest["bbox_north_west_south_east"]),
    }


def build_hourly_temperature_requests(
    *, region_manifest: dict[str, Any], start_year: int, end_year: int
) -> list[dict[str, Any]]:
    """Plan two semester chunks per year of instantaneous temperature in K.

    Times are UTC; no daily statistic, time shift, or deaccumulation applies.
    """
    _check_region_manifest(region_manifest)
    validate_year_range(start_year, end_year)
    requests: list[dict[str, Any]] = []
    for year in range(start_year, end_year + 1):
        for semester in PRECIPITATION_SEMESTERS:
            chunk_id = semester["chunk_id"]
            requests.append(
                {
                    "request_id": f"era5_hourly_t2m__{year}_{chunk_id}",
                    "request_kind": "hourly_temperature",
                    "dataset": HOURLY_PRECIPITATION_DATASET,
                    "project_variables": [HOURLY_TEMPERATURE_PROJECT_VARIABLE],
                    "cds_variables": [HOURLY_TEMPERATURE_CDS_VARIABLE],
                    "year": year,
                    "chunk_id": chunk_id,
                    "output_path": f"raw/era5_land/hourly_temperature/{year}_{chunk_id}.nc",
                    "payload": _temperature_payload(
                        region_manifest, year, list(semester["months"]), list(DAYS)
                    ),
                }
            )
    return requests


def build_ecofill_manifest(
    *, region_manifest: dict[str, Any], region_manifest_path: Path, start_date: date,
    end_date: date, fit_start_date: date | None, fit_end_date: date | None,
    lag_hours: int, exterior_hour: bool, cadence_minutes: int, alignment: str, created_by: str,
) -> dict[str, Any]:
    """Cover inclusive prediction and fit dates on a UTC grid with full CDS days."""
    _check_region_manifest(region_manifest)
    if lag_hours not in (0, 24):
        raise DownloadPlanError("lag_hours must be 0 or 24")
    if cadence_minutes not in (30, 60) or alignment not in ("instant", "left_mean", "end_mean"):
        raise DownloadPlanError("unsupported temperature grid cadence or alignment")
    if (fit_start_date is None) != (fit_end_date is None):
        raise DownloadPlanError("supply both fit dates")

    def support(first: date, last: date, lag: int) -> tuple[datetime, datetime]:
        if first > last:
            raise DownloadPlanError("start date must be on or before end date")
        validate_year_range(first.year, last.year)
        # An end-labelled interval at midnight starts in the previous hourly segment.
        start = datetime.combine(first, time()) - timedelta(hours=lag + (alignment == "end_mean"))
        needs_next_hour = exterior_hour or cadence_minutes == 30 or alignment == "left_mean"
        end = datetime.combine(last, time(23)) + timedelta(hours=needs_next_hour)
        validate_year_range(start.year, end.year)
        return start, end

    spans = [support(start_date, end_date, lag_hours)]
    fit_window = None
    if fit_start_date is not None and fit_end_date is not None:
        spans.append(support(fit_start_date, fit_end_date, 0))
        fit_window = {"start_date": fit_start_date.isoformat(), "end_date": fit_end_date.isoformat()}
        spans.sort()
        (first, last), (other_first, other_last) = spans
        if other_first <= last + timedelta(hours=1):
            spans = [(first, max(last, other_last))]
    plan = _ecofill_hourly_plan(region_manifest, region_manifest_path, spans, created_by, daily_chunks=False)
    return dict(plan, profile="ecofill-t2m", fit_window=fit_window, lag_hours=lag_hours,
                query_window={"start_date": start_date.isoformat(), "end_date": end_date.isoformat()},
                cadence_minutes=cadence_minutes, alignment=alignment, exterior_hour=exterior_hour)


def build_v2_region_plan(request, *, region_manifest, region_manifest_path, mapping_regions):
    """Plan one region from the exact keys of the admitted target and reference grids."""
    _check_region_manifest(region_manifest)
    hour_ns = 3_600_000_000_000
    bounds = []
    for profile in (*request["target_profiles"], *request["reference_profiles"]):
        mapping = profile["mapping_id"]
        region_id = mapping_regions.get(mapping)
        if not isinstance(region_id, str) or not region_id.strip():
            raise DownloadPlanError(f"missing region for mapping {mapping}")
        if region_id == region_manifest["region_id"]:
            duration = profile["cadence_minutes"] * 60_000_000_000
            for key in profile["required_utc_ns"]:
                first = key // hour_ns
                last = (key + duration + hour_ns - 1) // hour_ns
                bounds.append((first, last))
    if not bounds:
        raise DownloadPlanError("region has no requested native timestamps")

    # Keep sparse periods sparse. Merge only overlapping or adjacent raw hours.
    merged = []
    for first, last in sorted(bounds):
        if merged and first <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], last))
        else:
            merged.append((first, last))
    epoch = datetime(1970, 1, 1)
    try:
        spans = [(epoch + timedelta(hours=first), epoch + timedelta(hours=last)) for first, last in merged]
    except OverflowError as exc:
        raise DownloadPlanError("padded temperature interval outside the plannable years") from exc
    validate_year_range(spans[0][0].year, spans[-1][1].year)
    # Stable UTC-day units retain the same owner across history, lag and endpoint overlap.
    plan = _ecofill_hourly_plan(region_manifest, region_manifest_path, spans, "ecofill-v2", daily_chunks=True)
    return dict(plan, profile="ecofill-t2m-v2")


def _ecofill_hourly_plan(region_manifest, region_manifest_path, spans, created_by, *, daily_chunks):
    north, west, south, east = region_manifest["bbox_north_west_south_east"]
    if not (-90 <= south <= north <= 90 and -180 <= west <= east <= 180):
        raise DownloadPlanError("temperature request needs a valid latitude/longitude box")
    if not isinstance(region_manifest["region_id"], str) or not region_manifest["region_id"].strip():
        raise DownloadPlanError("temperature request needs a region ID")

    # CDS requests use whole days, even for an interval ending at midnight.
    days_by_chunk = {}
    for first, last in spans:
        day = first.date()
        while day <= last.date():
            chunk = (day.year, day.month, day.day if daily_chunks else 0)
            days_by_chunk.setdefault(chunk, set()).add(day.day)
            day += timedelta(days=1)

    dataset = HOURLY_PRECIPITATION_DATASET
    requests = []
    for (year, month, _), days in sorted(days_by_chunk.items()):
        payload = _temperature_payload(region_manifest, year, [f"{month:02d}"],
                                       [f"{day:02d}" for day in sorted(days)])
        identity = [region_manifest["region_id"], region_manifest["geometry_hash"], dataset, payload]
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"),
                                           allow_nan=False).encode()).hexdigest()
        chunk = f"{year:04d}-{month:02d}-{min(days):02d}_{year:04d}-{month:02d}-{max(days):02d}"
        requests.append({
            "request_id": f"ecofill_t2m__{chunk}__{digest}",
            "request_kind": "hourly_temperature",
            "dataset": dataset,
            "project_variables": [HOURLY_TEMPERATURE_PROJECT_VARIABLE],
            "cds_variables": [HOURLY_TEMPERATURE_CDS_VARIABLE],
            "year": year,
            "chunk_id": chunk,
            "output_path": f"raw/era5_land/ecofill_t2m/{chunk}_{digest}.nc",
            "payload": payload,
        })
    return {
        "manifest_type": "era5_land_download_plan",
        "region_id": region_manifest["region_id"],
        "region_manifest_path": _as_posix(region_manifest_path),
        "region_geometry_hash": region_manifest["geometry_hash"],
        "bbox_north_west_south_east": list(region_manifest["bbox_north_west_south_east"]),
        "start_year": spans[0][0].year,
        "end_year": spans[-1][1].year,
        "raw_windows": [
            {"start_utc": first.isoformat() + "Z", "end_utc": last.isoformat() + "Z"}
            for first, last in spans
        ],
        "datasets": {dataset: {
            "request_kind": "hourly_temperature", "project_variables": [HOURLY_TEMPERATURE_PROJECT_VARIABLE],
            "cds_variables": [HOURLY_TEMPERATURE_CDS_VARIABLE], "request_count": len(requests),
            "temperature_time_zone": "UTC", "temperature_units": "K",
        }},
        "requests": requests,
        "created_by": created_by,
        "requires_network": False,
        "download_execution_status": "planned_only",
    }


def build_download_manifest(
    *,
    region_manifest: dict[str, Any],
    region_manifest_path: Path,
    start_year: int,
    end_year: int,
    created_by: str = "scripts/01_plan_downloads.py",
    include_hourly_temperature: bool = False,
) -> dict[str, Any]:
    """Assemble a plan, optionally appending hourly temperature requests.

    Omitting the option preserves the original daily/precipitation plan.
    """
    if not isinstance(include_hourly_temperature, bool):
        raise DownloadPlanError("include_hourly_temperature must be a bool")
    _check_region_manifest(region_manifest)
    validate_year_range(start_year, end_year)
    daily_requests = build_daily_statistics_requests(
        region_manifest=region_manifest,
        start_year=start_year,
        end_year=end_year,
    )
    precip_requests = build_hourly_precipitation_requests(
        region_manifest=region_manifest,
        start_year=start_year,
        end_year=end_year,
    )
    requests = daily_requests + precip_requests
    datasets = {
        DAILY_STATISTICS_DATASET: {
            "request_kind": "daily_statistics",
            "project_variables": [v.project_variable for v in DAILY_STATISTIC_VARIABLES],
            "cds_variables": sorted({v.cds_variable for v in DAILY_STATISTIC_VARIABLES}),
            "request_count": len(daily_requests),
            "frequency": DAILY_STATISTICS_FREQUENCY,
            "time_zone": DAILY_STATISTICS_TIME_ZONE,
            "chunking": "per_variable_per_year",
        },
        HOURLY_PRECIPITATION_DATASET: {
            "request_kind": "hourly_precipitation",
            "project_variables": [HOURLY_PRECIPITATION_PROJECT_VARIABLE],
            "cds_variables": [HOURLY_PRECIPITATION_CDS_VARIABLE],
            "request_count": len(precip_requests),
            "data_format": HOURLY_PRECIPITATION_DATA_FORMAT,
            "download_format": HOURLY_PRECIPITATION_DOWNLOAD_FORMAT,
            "chunking": "semester_per_year",
            "time_zone_policy": "open: precipitation timezone is not yet decided; see 90_legacy_review/migration_decision_log.md open decisions",
        },
    }
    if include_hourly_temperature:
        temperature_requests = build_hourly_temperature_requests(
            region_manifest=region_manifest,
            start_year=start_year,
            end_year=end_year,
        )
        requests.extend(temperature_requests)
        hourly = datasets[HOURLY_PRECIPITATION_DATASET]
        hourly["request_kind"] = "hourly_precipitation_and_temperature"
        hourly["project_variables"].append(HOURLY_TEMPERATURE_PROJECT_VARIABLE)
        hourly["cds_variables"].append(HOURLY_TEMPERATURE_CDS_VARIABLE)
        hourly["request_count"] += len(temperature_requests)
        hourly["temperature_time_zone"] = "UTC"
        hourly["temperature_units"] = "K"
    manifest: dict[str, Any] = {
        "manifest_type": "era5_land_download_plan",
        "region_id": region_manifest["region_id"],
        "region_manifest_path": _as_posix(region_manifest_path),
        "region_geometry_hash": region_manifest["geometry_hash"],
        "bbox_north_west_south_east": list(region_manifest["bbox_north_west_south_east"]),
        "start_year": start_year,
        "end_year": end_year,
        "datasets": datasets,
        "requests": requests,
        "created_by": created_by,
        "requires_network": False,
        "download_execution_status": "planned_only",
    }
    return manifest


def write_download_manifest(output_path: Path, manifest: dict[str, Any]) -> None:
    """Write the legacy plan with its original UTF-8/CRLF byte representation."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False)
    output_path.write_text(text + "\n", encoding="utf-8", newline="\r\n")


def plan_downloads(
    *,
    region_manifest_path: Path,
    output_path: Path,
    start_year: int | None = None,
    end_year: int | None = None,
    created_by: str = "scripts/01_plan_downloads.py",
    include_hourly_temperature: bool = False,
    profile: str | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    fit_start_date: date | None = None,
    fit_end_date: date | None = None,
    lag_hours: int | None = None,
    exterior_hour: bool = False,
    cadence_minutes: int | None = None,
    alignment: str | None = None,
) -> dict[str, Any]:
    """End-to-end: load region manifest, build plan, return the manifest dict."""
    try:
        region_manifest = load_region_manifest(region_manifest_path)
    except RegionValidationError as exc:
        raise DownloadPlanError(str(exc)) from exc
    if profile == "ecofill-t2m":
        if start_year is not None or end_year is not None or include_hourly_temperature:
            raise DownloadPlanError("year and additive temperature options apply to legacy plans")
        if start_date is None or end_date is None:
            raise DownloadPlanError("ecofill-t2m requires --start-date and --end-date")
        return build_ecofill_manifest(
            region_manifest=region_manifest, region_manifest_path=region_manifest_path,
            start_date=start_date, end_date=end_date, fit_start_date=fit_start_date,
            fit_end_date=fit_end_date, lag_hours=24 if lag_hours is None else lag_hours,
            exterior_hour=exterior_hour, cadence_minutes=60 if cadence_minutes is None else cadence_minutes,
            alignment="instant" if alignment is None else alignment, created_by=created_by,
        )
    if profile is not None or exterior_hour or any(value is not None for value in (
        start_date, end_date, fit_start_date, fit_end_date, lag_hours, cadence_minutes, alignment
    )):
        raise DownloadPlanError("UTC date and support options require --profile ecofill-t2m")
    if start_year is None or end_year is None:
        raise DownloadPlanError("year plans require --start-year and --end-year")
    return build_download_manifest(
        region_manifest=region_manifest,
        region_manifest_path=region_manifest_path,
        start_year=start_year,
        end_year=end_year,
        created_by=created_by,
        include_hourly_temperature=include_hourly_temperature,
    )


def _as_posix(path: Path) -> str:
    return str(path).replace("\\", "/")


__all__ = [
    "DAILY_STATISTICS_DATASET",
    "DAILY_STATISTICS_FREQUENCY",
    "DAILY_STATISTICS_TIME_ZONE",
    "DAILY_STATISTIC_VARIABLES",
    "DailyStatisticVariable",
    "DownloadPlanError",
    "HOURLY_PRECIPITATION_CDS_VARIABLE",
    "HOURLY_PRECIPITATION_DATASET",
    "HOURLY_PRECIPITATION_DATA_FORMAT",
    "HOURLY_PRECIPITATION_DOWNLOAD_FORMAT",
    "HOURLY_PRECIPITATION_PROJECT_VARIABLE",
    "HOURLY_TEMPERATURE_CDS_VARIABLE",
    "HOURLY_TEMPERATURE_PROJECT_VARIABLE",
    "MAX_PLANNABLE_YEAR",
    "MIN_PLANNABLE_YEAR",
    "PRECIPITATION_SEMESTERS",
    "build_daily_statistics_requests",
    "build_download_manifest",
    "build_hourly_precipitation_requests",
    "build_hourly_temperature_requests",
    "plan_downloads",
    "validate_year_range",
    "write_download_manifest",
]
