"""Prepare a fresh climate exchange and its matching offline ecofill configuration."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

CLIMATE = Path(__file__).resolve().parents[2]
if not (CLIMATE / "lib/acquisition.py").is_file():
    CLIMATE = CLIMATE / "07_app/climate"
sys.path.insert(0, str(CLIMATE))
from lib.acquisition import resolve_target_path
from lib.ecofill_v2.profiles import read_json


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_application(root, *, request_name="request.json", inputs_name="inputs.json",
                        recipes_name="recipes.json", observations_name="observations.parquet",
                        request_sha256=None):
    """Use one frozen application recipe and its reference observations on both sides."""
    root = Path(root).resolve(strict=True)
    config_path = root / "config.json"
    exchange = root / "climate"
    if config_path.exists() or exchange.exists():
        raise FileExistsError("Use a fresh input bundle. config.json or climate already exists.")
    request_path = resolve_target_path(root, request_name)
    inputs_path = resolve_target_path(root, inputs_name)
    recipes_path = resolve_target_path(root, recipes_name)
    observations_path = resolve_target_path(root, observations_name)
    request_bytes = request_path.read_bytes()
    request_pin = hashlib.sha256(request_bytes).hexdigest()
    if request_sha256 is not None and request_sha256 != request_pin:
        raise ValueError("Request bytes differ from the supplied SHA-256.")
    request = read_json(request_bytes)
    context = request["context"]
    if context["kind"] != "application":
        raise ValueError("The RF application workflow requires an application climate request.")
    inputs = read_json(inputs_path.read_bytes())
    references_path = resolve_target_path(inputs_path.parent, inputs["observations"])

    def binding(path):
        return {"path": path.relative_to(root).as_posix(), "sha256": file_hash(path)}

    recipes = binding(recipes_path)
    refs = binding(references_path)
    if (recipes["sha256"] != context["recipe_sha256"] or
            refs["sha256"] != context["reference_snapshot_sha256"]):
        raise ValueError("The request must pin the full ecofill recipe and reference Parquet bytes.")
    observations = refs if observations_path == references_path else binding(observations_path)
    target_pins = [source["sha256"] for source in request["source_identities"]
                   if source["role"] == "target_observations"]
    if target_pins and target_pins != [observations["sha256"]]:
        raise ValueError("Target observation bytes differ from the request used to derive the UTC grids.")
    config = {
        "schema": "ecofill.v6_application/1",
        "recipes": recipes, "observations": observations, "references": refs,
        "context": context, "targets": [p["target_series_id"] for p in request["target_profiles"]],
        "checkpoints": {}, "output": "/output",
    }
    written = subprocess.run(
        [sys.executable, "-B", str(CLIMATE / "scripts" / "10_prepare_ecofill_predictors.py"),
         "run-v2", "--config", str(request_path), "--request-sha256", request_pin,
         "--inputs", str(inputs_path), "--context-id", context["id"], "--kind", context["kind"],
         "--ecofill-recipes", str(recipes_path), "--recipe-sha256", recipes["sha256"],
         *(["--ecofill-target-observations", str(observations_path)] if target_pins else []),
         "--output", str(exchange)], capture_output=True, text=True,
    )
    if written.returncode:
        raise ValueError(written.stderr.strip() or f"Climate writer exited {written.returncode}.")
    climate = binding(exchange / "manifest.json")
    if climate["sha256"] != json.loads(written.stdout)["manifest_sha256"]:
        raise ValueError("Published climate manifest differs from the writer receipt.")
    config["climate"] = climate
    with config_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(config, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Local bundle directory.")
    parser.add_argument("--request", default="request.json", help="Bundle-relative climate request.")
    parser.add_argument("--bindings", default="inputs.json", help="Bundle-relative climate asset bindings.")
    parser.add_argument("--recipes", default="recipes.json", help="Bundle-relative frozen ecofill v6 recipe.")
    parser.add_argument("--observations", default="observations.parquet", help="Bundle-relative target observations.")
    parser.add_argument("--request-sha256", help="Independently supplied SHA-256 of the climate request.")
    args = parser.parse_args()
    result = prepare_application(args.inputs, request_name=args.request, inputs_name=args.bindings,
                                 recipes_name=args.recipes, observations_name=args.observations,
                                 request_sha256=args.request_sha256)
    print(json.dumps({"climate": result["climate"], "targets": result["targets"]}))
