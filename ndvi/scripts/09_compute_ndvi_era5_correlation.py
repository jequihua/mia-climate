"""Compute NDVI / ERA5 lagged cross-correlations from an aligned monthly CSV.

M012 foundation: reads a monthly point time-series CSV with columns
``point_id``, ``lat``, ``lon``, ``month``, ``ndvi``, ``era5_variable``,
``era5_value`` and writes:

- a summary CSV with one row per (point, ERA5 variable) pair recording
  the best-lag Pearson correlation;
- a manifest JSON with input hash, lag window, row/point/variable counts,
  and execution status.

Positive lag means ERA5 leads NDVI (vegetation responds k months later).
No network access, no NetCDF, no MODIS download.

Reference command (PowerShell):

    .\\.venv\\Scripts\\python.exe scripts\\09_compute_ndvi_era5_correlation.py `
        --input tests/fixtures/ndvi_era5_monthly_points.csv `
        --output-summary runs/dev_region/ndvi_era5_correlation_summary.csv `
        --output-manifest runs/dev_region/ndvi_era5_correlation_manifest.json `
        --min-lag -6 `
        --max-lag 6
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.ndvi_era5_correlation import (
    DEFAULT_MAX_LAG,
    DEFAULT_MIN_LAG,
    NdviEra5CorrelationError,
    build_manifest,
    compute_all_correlations,
    compute_file_hash,
    load_input_csv,
    write_manifest,
    write_summary_csv,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compute NDVI / ERA5 lagged Pearson cross-correlations from an "
            "already-aligned monthly point time-series CSV. Writes a summary "
            "CSV and a manifest JSON. No network, no NetCDF."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to the aligned monthly CSV (point_id, lat, lon, month, ndvi, era5_variable, era5_value).",
    )
    parser.add_argument(
        "--output-summary",
        required=True,
        type=Path,
        help="Output path for the correlation summary CSV.",
    )
    parser.add_argument(
        "--output-manifest",
        required=True,
        type=Path,
        help="Output path for the correlation manifest JSON.",
    )
    parser.add_argument(
        "--min-lag",
        type=int,
        default=DEFAULT_MIN_LAG,
        help=f"Minimum lag in months to test (default {DEFAULT_MIN_LAG}).",
    )
    parser.add_argument(
        "--max-lag",
        type=int,
        default=DEFAULT_MAX_LAG,
        help=f"Maximum lag in months to test (default {DEFAULT_MAX_LAG}).",
    )
    parser.add_argument(
        "--created-by",
        default="scripts/09_compute_ndvi_era5_correlation.py",
        help="Free-form identifier recorded in the manifest's 'created_by' field.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.min_lag > args.max_lag:
        print(
            f"error: --min-lag ({args.min_lag}) must be <= --max-lag ({args.max_lag})",
            file=sys.stderr,
        )
        return 2

    try:
        rows = load_input_csv(args.input)
        input_hash = compute_file_hash(args.input)

        result_rows = compute_all_correlations(
            rows,
            min_lag=args.min_lag,
            max_lag=args.max_lag,
        )

        point_ids = sorted({r["point_id"] for r in rows})
        era5_variables = sorted({r["era5_variable"] for r in rows})

        write_summary_csv(args.output_summary, result_rows)
        output_hash = compute_file_hash(args.output_summary)

        manifest = build_manifest(
            input_path=args.input,
            input_hash=input_hash,
            output_summary_path=args.output_summary,
            output_summary_hash=output_hash,
            min_lag=args.min_lag,
            max_lag=args.max_lag,
            total_rows=len(rows),
            point_ids=point_ids,
            era5_variables=era5_variables,
            result_rows=result_rows,
            created_by=args.created_by,
        )

        write_manifest(args.output_manifest, manifest)

    except NdviEra5CorrelationError as exc:
        print(f"correlation failed: {exc}", file=sys.stderr)
        return 2

    print(f"wrote summary: {args.output_summary}")
    print(f"wrote manifest: {args.output_manifest}")
    print(
        f"points={manifest['point_count']} "
        f"variables={len(manifest['era5_variable_list'])} "
        f"ok={manifest['ok_count']} "
        f"skipped={manifest['skipped_count']}"
    )
    print(f"execution_status: {manifest['execution_status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
