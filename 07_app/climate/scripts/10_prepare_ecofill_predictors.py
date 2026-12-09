"""Prepare or validate a local hourly temperature exchange."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Prepare an exchange from a local ecofill-t2m config.")
    run.add_argument("--config", type=Path, required=True, help="Hourly runner JSON config.")
    run.add_argument("--output", type=Path, required=True, help="New exchange directory.")
    historical = commands.add_parser("replay-m029", help="Authenticate and compare the seven archived M029 cases.")
    historical.add_argument("--archive", required=True, type=Path, help="Read-only M029 evidence root.")
    historical.add_argument("--scratch", required=True, type=Path, help="Existing private directory outside the archive.")
    pinned_request = argparse.ArgumentParser(add_help=False)
    pinned_request.add_argument("--config", type=Path, required=True)
    pinned_request.add_argument("--request-sha256", required=True, help="Raw SHA-256 of the caller's config.")
    pinned_request.add_argument("--context-id", required=True)
    pinned_request.add_argument("--kind", required=True, choices=["application", "replay"])
    pinned_request.add_argument("--recipe-sha256", required=True)
    pinned_request.add_argument("--ecofill-recipes", type=Path,
                                help="Use the full pinned ecofill.v6_recipes/1 file and ecofill reference Parquet.")
    commands.add_parser("admit-v2", help="Validate a pinned v2 request and print its native grids.",
                        parents=[pinned_request])
    run_v2 = commands.add_parser("run-v2", help="Prepare a v2 product from pinned local inputs.",
                                 parents=[pinned_request])
    run_v2.add_argument("--inputs", type=Path, required=True, help="Local asset and evidence bindings JSON.")
    run_v2.add_argument("--ecofill-target-observations", type=Path,
                        help="Target Parquet bound by the request's target_observations SHA-256.")
    run_v2.add_argument("--output", type=Path, required=True, help="New v2 exchange directory.")
    reopen = commands.add_parser("validate-v2", help="Reopen both v2 tables and validate the caller's pins.")
    reopen.add_argument("--exchange", type=Path, required=True)
    reopen.add_argument("--manifest-sha256", required=True)
    reopen.add_argument("--context", type=Path, required=True, help="Caller JSON with the expected context.")
    reopen.add_argument("--engine-sha256", required=True)
    validate = commands.add_parser("validate", help="Reopen and check a published exchange.")
    validate.add_argument("--exchange", type=Path, required=True, help="Exchange directory.")
    validate.add_argument("--scope", required=True, choices=["application", "evaluation", "replay"])
    validate.add_argument("--version", help="Expected manifest version_id.")
    validate.add_argument("--exclusions", type=Path, help="JSON object mapping target IDs to expected exclusions_id values.")
    args = parser.parse_args(argv)
    try:
        if args.command == "replay-m029":
            from lib.ecofill_replay import historical_receipt

            receipt = historical_receipt(args.archive, args.scratch)
            print(json.dumps(receipt, indent=2, allow_nan=False))
            return 0 if receipt["passed"] else 1
        if args.command == "validate-v2":
            from lib.ecofill_v2.exchange import validate_product
            from lib.ecofill_v2.profiles import read_json

            manifest = validate_product(args.exchange, manifest_sha256=args.manifest_sha256,
                                        context=read_json(args.context.read_bytes()), engine_sha256=args.engine_sha256)
            print(json.dumps({"product_id": manifest["product_id"], "manifest_sha256": args.manifest_sha256}))
            return 0
        if args.command in ("admit-v2", "run-v2"):
            from lib.ecofill_v2.profiles import admit_request

            recipe_bytes = args.ecofill_recipes.read_bytes() if args.ecofill_recipes is not None else None
            request = admit_request(args.config, request_sha256=args.request_sha256,
                                    context_id=args.context_id, kind=args.kind, recipe_sha256=args.recipe_sha256,
                                    ecofill_recipe_bytes=recipe_bytes)
            if args.command == "run-v2":
                from lib.ecofill_v2.pipeline import run_product

                target_file = args.ecofill_target_observations
                result = run_product(request, args.inputs, args.output, request_sha256=args.request_sha256,
                                     ecofill_recipe_bytes=recipe_bytes,
                                     target_observations=target_file.read_bytes() if target_file is not None else None)
            else:
                result = request
            print(json.dumps(result))
            return 0
        if args.command == "run":
            from lib.pipeline_runner import run_ecofill_pipeline

            manifest = run_ecofill_pipeline(args.config, args.output)
        else:
            from lib.ecofill_exchange import validate_exchange

            exclusions = None
            if args.exclusions is not None:
                exclusions = json.loads(args.exclusions.read_text(encoding="utf-8"))
                if not isinstance(exclusions, dict):
                    raise ValueError("--exclusions requires a JSON object mapping target IDs to exclusion IDs")
            manifest = validate_exchange(args.exchange, expected_scope=args.scope,
                                         expected_version=args.version, expected_exclusions=exclusions)
    except (OSError, ValueError, KeyError, TypeError, IndexError, ImportError, OverflowError) as exc:
        print(f"ecofill {args.command} failed: {exc}", file=sys.stderr)
        return 2
    coverage = manifest["coverage"].values()
    print(json.dumps({
        "version_id": manifest["version_id"],
        "scope": manifest["scope"],
        "unavailable_query_rows": sum(c["requested_count"] - c["actual_count"] for c in coverage),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
