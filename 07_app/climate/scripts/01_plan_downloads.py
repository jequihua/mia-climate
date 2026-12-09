"""Generate a deterministic ERA5-Land download plan manifest.

Run from the repository root, for example:

    python scripts/01_plan_downloads.py \\
        --region-manifest runs/dev_region/region_manifest.json \\
        --output runs/dev_region/download_manifest.json \\
        --start-year 2000 \\
        --end-year 2024

PowerShell-friendly equivalent (Windows):

    .\\.venv\\Scripts\\python.exe scripts\\01_plan_downloads.py `
        --region-manifest runs/dev_region/region_manifest.json `
        --output runs/dev_region/download_manifest.json `
        --start-year 2000 `
        --end-year 2024

This script does not contact Copernicus, does not require ``cdsapi``, and
does not read or write NetCDF files. It produces a planning artifact only.
Add ``--include-hourly-temperature`` to append hourly 2m temperature
requests to a separate plan; existing plans are unchanged without the flag.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.download_plan import (
    DownloadPlanError,
    plan_downloads,
    write_download_manifest,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a deterministic ERA5-Land download plan manifest from a "
            "region manifest. Does not contact Copernicus."
        )
    )
    parser.add_argument(
        "--region-manifest",
        required=True,
        type=Path,
        help="Path to a region manifest produced by scripts/00_validate_region.py.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Path for the download plan manifest JSON (parent dirs are created).",
    )
    parser.add_argument(
        "--start-year",
        type=int,
        help="Inclusive start year (e.g. 2000).",
    )
    parser.add_argument(
        "--end-year",
        type=int,
        help="Inclusive end year (e.g. 2024).",
    )
    parser.add_argument("--profile", choices=["ecofill-t2m"], help="Plan hourly temperature alone.")
    parser.add_argument("--start-date", type=date.fromisoformat, help="First prediction date (UTC, inclusive).")
    parser.add_argument("--end-date", type=date.fromisoformat, help="Last prediction date (UTC, inclusive).")
    parser.add_argument("--fit-start-date", type=date.fromisoformat, help="First reference fitting date (UTC).")
    parser.add_argument("--fit-end-date", type=date.fromisoformat, help="Last reference fitting date (UTC).")
    parser.add_argument("--lag-hours", type=int, choices=[0, 24],
                        help="Hours of prediction history required (ecofill default 24).")
    parser.add_argument("--cadence-minutes", type=int, choices=[30, 60],
                        help="UTC prediction and fitting cadence (default 60 minutes).")
    parser.add_argument("--alignment", choices=["instant", "left_mean", "end_mean"],
                        help="Temperature sampling convention (default instant).")
    parser.add_argument("--exterior-hour", action="store_true",
                        help="Require support through the last timestamp plus cadence for v6 replay.")
    parser.add_argument(
        "--include-hourly-temperature",
        action="store_true",
        help=(
            "Append hourly 2m temperature requests (UTC, Kelvin), two chunks "
            "per year. Default plans include daily statistics and precipitation only."
        ),
    )
    parser.add_argument(
        "--created-by",
        default="scripts/01_plan_downloads.py",
        help="Free-form identifier recorded in the manifest's 'created_by' field.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        manifest = plan_downloads(
            region_manifest_path=args.region_manifest,
            output_path=args.output,
            start_year=args.start_year,
            end_year=args.end_year,
            created_by=args.created_by,
            include_hourly_temperature=args.include_hourly_temperature,
            profile=args.profile,
            start_date=args.start_date,
            end_date=args.end_date,
            fit_start_date=args.fit_start_date,
            fit_end_date=args.fit_end_date,
            lag_hours=args.lag_hours,
            exterior_hour=args.exterior_hour,
            cadence_minutes=args.cadence_minutes,
            alignment=args.alignment,
        )
    except DownloadPlanError as exc:
        print(f"download planning failed: {exc}", file=sys.stderr)
        return 2
    write_download_manifest(args.output, manifest)
    print(f"wrote download plan: {args.output}")
    if args.profile:
        print(f"prediction dates (UTC): {args.start_date} through {args.end_date}")
        for raw in manifest["raw_windows"]:
            print(f"required raw hours (UTC): {raw['start_utc']} through {raw['end_utc']}")
    request_kinds = " + ".join(dict.fromkeys(r["request_kind"] for r in manifest["requests"]))
    print(
        f"requests planned: {len(manifest['requests'])} "
        f"({request_kinds}, "
        f"years {manifest['start_year']}-{manifest['end_year']})"
    )
    print(f"download_execution_status: {manifest['download_execution_status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
