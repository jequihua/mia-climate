"""Exercise the local image twice, then compare the results with the native CLI."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pyarrow.parquet as pq

from build import CLI, HERE, PRODUCT, TAG

FIXTURE_FILES = ("application.json", "region.json", "region.geojson", "synthetic_hourly.nc")


def parity(native, linux):
    a, b = [json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            for folder in (native, linux)]
    for key in ("config_id", "code_id", "source_id", "units", "regions", "availability", "coverage"):
        if a[key] != b[key]:
            raise ValueError(f"manifest parity mismatch: {key}")
    raw = {name: binding for name, binding in a["members"].items() if name.startswith("raw/")}
    if not raw or raw != {n: v for n, v in b["members"].items() if n.startswith("raw/")}:
        raise ValueError("archived input hash or size mismatch")
    for name in ("predictors.parquet", "lineage.parquet"):
        left, right = [pq.read_table(folder / name) for folder in (native, linux)]
        if not left.equals(right):
            raise ValueError(f"schema or value parity mismatch: {name}")
    differing_members = [name for name in sorted(a["members"].keys() | b["members"].keys())
                         if a["members"].get(name) != b["members"].get(name)]
    return {"raw": raw, "coverage": b["coverage"], "units": b["units"],
            "byte_different_members": differing_members}


def main():
    info, = json.loads(subprocess.check_output(["docker", "image", "inspect", TAG]))
    if (info["Os"], info["Architecture"]) != ("linux", "amd64"):
        raise ValueError("expected linux/amd64 image")
    image = info["Id"]
    entrypoint = info["Config"]["Entrypoint"]
    with tempfile.TemporaryDirectory(prefix="hourly-smoke-") as directory:
        work = Path(directory)
        inputs = work / "inputs"
        inputs.mkdir()
        for name in FIXTURE_FILES:
            shutil.copyfile(PRODUCT / "configs/ecofill_demo" / name, inputs / name)
        native = work / "native"
        subprocess.run([sys.executable, "-B", PRODUCT / CLI, "run", "--config",
                        inputs / "application.json", "--output", native], check=True)
        result = work / "result"
        result.mkdir()
        docker = ["docker", "run", "--rm", "--pull=never", "--network=none", "--read-only",
                  "--platform=linux/amd64", "--tmpfs", "/tmp:size=256m",
                  "-v", f"{HERE / 'measure.py'}:/measure.py:ro", "--entrypoint", "python"]
        invoke = [image, "/measure.py", *entrypoint]
        subprocess.run([*docker, "-v", f"{inputs}:/inputs:ro", "-v", f"{result}:/result",
                        *invoke, "run", "--config", "/inputs/application.json", "--output",
                        "/tmp/exchange"], check=True)
        linux = result / "exchange"
        version = json.loads((linux / "manifest.json").read_text())["version_id"]
        subprocess.run([*docker, "-v", f"{linux}:/exchange:ro", *invoke, "validate",
                        "--exchange", "/exchange", "--scope", "application", "--version", version],
                       check=True)
        print(json.dumps({"image": image, "parity": parity(native, linux)}, indent=2))


if __name__ == "__main__":
    main()
