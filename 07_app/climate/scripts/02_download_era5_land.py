"""Run the ERA5-Land acquisition adapter against an M002 download manifest.

Default behavior is dry-run: validate the download manifest, plan request
targets, and write an acquisition manifest without contacting Copernicus.

Live downloads require ``--mode execute`` and the ``cdsapi`` package; CDS
credentials are read from the normal ``~/.cdsapirc`` / environment chain.

Reference dry-run command (PowerShell, Windows):

    .\\.venv\\Scripts\\python.exe scripts\\02_download_era5_land.py `
        --download-manifest runs/dev_region/download_manifest.json `
        --output runs/dev_region/acquisition_manifest.json `
        --output-root runs/dev_region `
        --mode dry-run `
        --limit 3

Hourly temperature execution requires the acquisition and preprocessing extras.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.acquisition import (
    AcquisitionError,
    MANIFEST_TYPE_ACQUISITION,
    MODE_DRY_RUN,
    MODE_EXECUTE,
    VALID_MODES,
    is_hourly_temperature,
    build_acquisition_manifest,
    compute_manifest_hash,
    execute_results,
    load_cdsapi_client,
    load_download_manifest,
    plan_results,
    resolve_target_path,
    select_requests,
    write_acquisition_manifest,
)


class _AcquisitionParser(argparse.ArgumentParser):
    def error(self, message):
        # argparse includes offending argument values in its default diagnostic.
        super().error("invalid acquisition arguments (see --help)")


def _build_parser() -> argparse.ArgumentParser:
    parser = _AcquisitionParser(
        description=(
            "Plan or execute ERA5-Land downloads from an M002 download "
            "manifest. Defaults to dry-run; live downloads require "
            "--mode execute and a cdsapi installation."
        )
    )
    parser.add_argument(
        "--download-manifest",
        required=True,
        type=Path,
        help="Path to a download manifest produced by scripts/01_plan_downloads.py.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Path for the acquisition manifest JSON (parent dirs are created).",
    )
    parser.add_argument(
        "--output-root",
        required=True,
        type=Path,
        help="Directory under which request output_path values are resolved.",
    )
    parser.add_argument(
        "--mode",
        default=MODE_DRY_RUN,
        choices=sorted(VALID_MODES),
        help="dry-run (default) plans requests without I/O; execute calls cdsapi.",
    )
    parser.add_argument(
        "--request-id",
        action="append",
        default=None,
        dest="request_ids",
        help="Restrict to this request_id; repeatable. Defaults to all requests.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most this many requests (after --request-id filtering).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Fetch again in execute mode. Hourly temperature revisions retain earlier versions.",
    )
    parser.add_argument("--deadline-seconds", type=int, default=900,
                        help="Total time available for CDS retrievals, including retries (default 900).")
    parser.add_argument(
        "--created-by",
        default="scripts/02_download_era5_land.py",
        help="Free-form identifier recorded in the manifest's 'created_by' field.",
    )
    return parser


def _check_destinations(plan: dict, source: Path, summary: Path, root: Path) -> None:
    source, summary = source.resolve(), summary.resolve()
    reserved = (root / ".hourly-assets").resolve()
    if summary == source or summary.is_relative_to(reserved):
        raise AcquisitionError("output collides with protected input or storage")
    for request in plan["requests"]:
        target = resolve_target_path(root, request["output_path"]).resolve()
        if target in (source, summary) or target.is_relative_to(reserved):
            raise AcquisitionError("raw destination collides with protected input or storage")
    if summary.exists():
        # A summary from an append run must not replace an older raw file, even
        # when the new plan no longer mentions that file.
        with summary.open("rb") as stream:
            if stream.read(1) != b"{":
                raise AcquisitionError("expected an acquisition manifest at output")
            stream.seek(0)
            existing = json.load(stream)
        if not isinstance(existing, dict) or existing.get("manifest_type") != MANIFEST_TYPE_ACQUISITION:
            raise AcquisitionError("expected an acquisition manifest at output")


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    stage = "invalid download manifest"
    try:
        download_manifest = load_download_manifest(args.download_manifest)
        download_manifest_hash = compute_manifest_hash(args.download_manifest)
        stage = "invalid selection (unknown request_id or limit)"
        filtered = select_requests(
            download_manifest["requests"],
            request_ids=args.request_ids,
            limit=args.limit,
        )
        stage = "invalid acquisition destination"
        _check_destinations(download_manifest, args.download_manifest, args.output, args.output_root)
        if args.mode == MODE_DRY_RUN:
            results = plan_results(filtered, output_root=args.output_root)
        else:
            if any(is_hourly_temperature(request, download_manifest) for request in filtered):
                # Check both supported readers before starting any request in a mixed plan.
                try:
                    for module in ("numpy", "xarray", "scipy.io", "h5py", "h5netcdf"):
                        importlib.import_module(module)
                except (ImportError, OSError):
                    print("hourly temperature acquisition requires the preprocessing extra "
                          "alongside the acquisition extra", file=sys.stderr)
                    return 2
            stage = "invalid CDS deadline or acquisition request"
            client = load_cdsapi_client(deadline_seconds=args.deadline_seconds)
            results = execute_results(
                filtered,
                client=client,
                output_root=args.output_root,
                overwrite=args.overwrite,
                region=download_manifest,
            )
        stage = "could not write acquisition manifest"
        manifest = build_acquisition_manifest(
            download_manifest=download_manifest,
            download_manifest_path=args.download_manifest,
            download_manifest_hash=download_manifest_hash,
            mode=args.mode,
            output_root=args.output_root,
            results=results,
            created_by=args.created_by,
        )
        write_acquisition_manifest(args.output, manifest)
    except KeyboardInterrupt:
        print("acquisition interrupted", file=sys.stderr)
        return 130
    except (ValueError, OSError, RuntimeError):
        print(f"acquisition failed: {stage}", file=sys.stderr)
        return 2
    print("wrote acquisition manifest")
    print(
        f"mode={manifest['mode']} "
        f"planned={manifest['planned_count']} "
        f"skipped={manifest['skipped_count']} "
        f"downloaded={manifest['downloaded_count']} "
        f"failed={manifest['failed_count']}"
    )
    print(f"execution_status: {manifest['execution_status']}")
    if args.mode == MODE_EXECUTE and manifest["execution_status"] in ("partial", "failed"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
