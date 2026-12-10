"""Run the qualified offline ecofill application, or build and run the synthetic example."""

import argparse
import csv
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMAGE = "ecofill@sha256:d372c352fcb70be4b89ec8f79232c79ab043edbaef4048bc695c56e148eeef2a"
PLATFORM_MANIFEST = "sha256:1167cf1c4e06a8fea07f667bbc52be3445ab09ced42266ff72fea46679c5a897"
BUILD_COMMIT = "33e8cf19fdddb194c8066f8b2999f0726e46fdc2"


def mount(source, destination, *, readonly=False):
    fields = ["type=bind", f"source={source}", f"target={destination}"]
    if readonly:
        fields.append("readonly")
    record = io.StringIO()
    csv.writer(record, lineterminator="").writerow(fields)
    return record.getvalue()


def checked_image():
    result = subprocess.run(
        ["docker", "image", "inspect", "--platform", "linux/amd64", IMAGE],
        capture_output=True, text=True,
    )
    if result.returncode:
        raise ValueError("Start Docker and load the supplied ecofill image archive first.")
    image, = json.loads(result.stdout)
    # Docker's local store can describe either the selected platform manifest
    # or its parent OCI index. That pinned index has one Linux/amd64 child.
    accepted_descriptors = {PLATFORM_MANIFEST, IMAGE.split("@")[1]}
    if (image["Descriptor"]["digest"] not in accepted_descriptors
            or (image["Os"], image["Architecture"]) != ("linux", "amd64")
            or image["Config"]["Labels"]["org.opencontainers.image.revision"] != BUILD_COMMIT):
        raise ValueError("Installed ecofill image differs from the qualified Linux/amd64 build.")


def run_application(inputs, output, run_id, *, example):
    from readback import verify_files

    inputs = inputs.resolve(strict=True)
    output = output.resolve()
    if output.is_relative_to(inputs) or inputs.is_relative_to(output):
        raise ValueError("Choose separate input and output directories.")
    config_path = inputs / "config.json"
    original_config = config_path.read_bytes()
    if json.loads(original_config)["output"] != "/output":
        raise ValueError("Set the config output to the writable /output mount.")
    output.mkdir(parents=True, exist_ok=False)
    docker = ["docker", "run", "--rm", "--pull=never", "--platform", "linux/amd64",
              "--network", "none", "--mount", mount(inputs, "/inputs", readonly=True),
              "--mount", mount(output, "/output"), IMAGE]
    evidence = {}
    for action, extra in (("validate", []), ("plan", ["--output", "/output/plan"]),
                          ("run", ["--run-id", run_id])):
        cmd = docker + [action, "--config", "/inputs/config.json", *extra]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
        if result.returncode and not (action == "run" and result.returncode == 2):
            raise ValueError(f"ecofill {action} exited {result.returncode}: {result.stdout.strip()}")
        report = json.loads(result.stdout)
        evidence[action] = {"exit_code": result.returncode, "status": report["status"]}
        if action == "run":
            evidence[action]["filled_cells"] = report["filled_cells"]
    if original_config != config_path.read_bytes():
        raise ValueError("Config changed during the run.")
    _, _, _, hashes = verify_files(inputs, output, run_id)
    if hashes["reopened_fill_count"] != evidence["run"]["filled_cells"]:
        raise ValueError("Reopened fill count differs from the ecofill run.")
    receipt = {"reader_revision": BUILD_COMMIT, "linux_amd64_manifest": PLATFORM_MANIFEST,
               "config_sha256": hashlib.sha256(original_config).hexdigest(),
               "commands": evidence, "readback": hashes}
    if example:
        observed = subprocess.run([sys.executable, "-B", str(HERE / "readback.py"),
                                   "--inputs", str(inputs), "--output", str(output),
                                   "--run-id", run_id], stdout=subprocess.PIPE, text=True, check=True)
        receipt["example_readback"] = json.loads(observed.stdout)
    with (output / "joint_receipt.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": evidence["run"]["status"], "filled_cells": evidence["run"]["filled_cells"],
                      "output": str(output / run_id), "receipt": str(output / "joint_receipt.json")}))
    return evidence["run"]["exit_code"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--example", type=Path, help="Build and run the RF example in a new directory.")
    source.add_argument("--inputs", type=Path, help="Read-only prepared bundle containing config.json.")
    parser.add_argument("--output", type=Path, help="New results directory for --inputs.")
    args = parser.parse_args()
    if bool(args.inputs) != bool(args.output):
        parser.error("--inputs and --output must be used together")
    checked_image()
    if args.example:
        args.example.mkdir(parents=True, exist_ok=False)
        inputs, output = args.example / "inputs", args.example / "output"
        subprocess.run([sys.executable, "-B", str(HERE / "prepare_example.py"),
                        "--inputs", str(inputs)], check=True)
        return run_application(inputs, output, "joint-smoke", example=True)
    return run_application(args.inputs, args.output, "application", example=False)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f"Offline application failed: {error}")
