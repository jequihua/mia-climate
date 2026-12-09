"""Validate a dry-run pipeline or the products named by a preprocessing or index stage."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.validation import (
    MODE_DRY_RUN,
    MODE_EXECUTE,
    SUPPORTED_MODES,
    ValidationError,
    build_validation_report,
    compute_file_hash,
    load_pipeline_manifest,
    run_validation,
    validate_stage_manifest,
    write_validation_report,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Check the dry-run pipeline graph or validate NetCDF products named "
            "in a preprocessing or index manifest. Write the checks to a JSON report."
        )
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--pipeline-manifest",
        type=Path,
        help="Path to the M008 pipeline manifest (e.g. runs/dev_region/pipeline_manifest.json).",
    )
    source.add_argument(
        "--stage-manifest", type=Path,
        help="Manifest written by 03_preprocess_daily.py or 04_compute_indices.py.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Path for the validation report JSON (parent dirs are created).",
    )
    parser.add_argument(
        "--output-root",
        required=True,
        type=Path,
        help="Run root containing the declared products or dry-run graph.",
    )
    parser.add_argument(
        "--mode",
        choices=sorted(SUPPORTED_MODES),
        help="Expected execution mode. Defaults to dry-run for a pipeline and execute for a stage.",
    )
    parser.add_argument(
        "--created-by",
        default="scripts/06_validate_outputs.py",
        help="Free-form identifier recorded in the report's 'created_by' field.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.stage_manifest:
            report = validate_stage_manifest(
                args.stage_manifest, output_root=args.output_root,
                mode=args.mode or MODE_EXECUTE, created_by=args.created_by,
            )
        else:
            mode = args.mode or MODE_DRY_RUN
            pipeline_manifest_hash = None
            pipeline_manifest = None
            if args.pipeline_manifest.exists():
                pipeline_manifest_hash = compute_file_hash(args.pipeline_manifest)
                pipeline_manifest = load_pipeline_manifest(args.pipeline_manifest)
            results = run_validation(
                pipeline_manifest_path=args.pipeline_manifest, output_root=args.output_root, mode=mode,
            )
            report = build_validation_report(
                pipeline_manifest=pipeline_manifest, pipeline_manifest_path=args.pipeline_manifest,
                pipeline_manifest_hash=pipeline_manifest_hash, mode=mode, output_root=args.output_root,
                results=results, created_by=args.created_by,
            )
    except ValidationError as exc:
        print(f"validation failed: {exc}", file=sys.stderr)
        return 2
    write_validation_report(args.output, report)
    print(f"wrote validation report: {args.output}")
    print(
        f"mode={report['mode']} "
        f"passed={report['passed_count']} "
        f"warning={report['warning_count']} "
        f"failed={report['failed_count']} "
        f"skipped={report['skipped_count']}"
    )
    print(f"execution_status: {report['execution_status']}")
    if report["execution_status"] == "failed":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
