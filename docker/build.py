"""Build the hourly CLI from named local files and the qualified wheel bundle."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PRODUCT = HERE.parent
LOCK = HERE / "requirements.lock"
WHEELS = HERE / "wheels"
if not (PRODUCT / "scripts/10_prepare_ecofill_predictors.py").is_file():
    workspace = HERE.parents[1]
    PRODUCT = workspace / "07_app/climate"
    LOCK = workspace / "05_governance/reviews/m006/M006_linux_wheels.lock"
    WHEELS = workspace / "local_state/m006-wheelhouse/cp312-linux-amd64/wheels"
BASE = "python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016"
TAG = "mia-climate-hourly:m006"
V2_TAG = "mia-climate-hourly:m008"
CLI = "scripts/10_prepare_ecofill_predictors.py"
SOURCES = (CLI, *("lib/" + name + ".py" for name in (
    "__init__", "acquisition", "download_plan", "ecofill_exchange", "ecofill_temperature",
    "hourly_assets", "pipeline_runner", "regions",
)))
V2_SOURCES = ("lib/ecofill_era5_math.py", "lib/ecofill_replay.py", *(
    f"lib/ecofill_v2/{name}.py" for name in (
        "alignment", "correction", "exchange", "extraction", "pipeline", "profiles",
        "records", "refit", "rf_inputs", "saved", "tables",
    )
))


def stage_context(context, *, v2=False, wheelhouse=None):
    wheelhouse = WHEELS if wheelhouse is None else wheelhouse
    shutil.copyfile(HERE / "Dockerfile", context / "Dockerfile")
    shutil.copyfile(LOCK, context / "requirements.lock")
    for name in SOURCES + (V2_SOURCES if v2 else ()):
        target = context / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PRODUCT / name, target)
    (context / "wheels").mkdir()
    lines = LOCK.read_text(encoding="utf-8").splitlines()
    for comment, requirement in zip(lines[::2], lines[1::2], strict=True):
        name = comment.removeprefix("# ")
        if Path(name).name != name or not name.endswith(".whl"):
            raise ValueError("invalid wheel filename in the qualified lock")
        target = context / "wheels" / name
        shutil.copyfile(wheelhouse / name, target)
        with target.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != requirement.split("--hash=sha256:")[1]:
                raise ValueError(f"wheel digest mismatch: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2", action="store_true", help=f"Include the v2 producer and tag as {V2_TAG}.")
    parser.add_argument("--wheelhouse", type=Path, default=WHEELS, help="Directory holding the locked Linux/amd64 wheels.")
    parser.add_argument("--tag", help="Local Docker tag for the built image.")
    args = parser.parse_args()
    subprocess.run(["docker", "image", "inspect", BASE], stdout=subprocess.DEVNULL, check=True)
    with tempfile.TemporaryDirectory(prefix="hourly-context-") as directory:
        stage_context(Path(directory), v2=args.v2, wheelhouse=args.wheelhouse)
        subprocess.run(["docker", "build", "--platform=linux/amd64", "--network=none",
                        "--pull=false", "-t", args.tag or (V2_TAG if args.v2 else TAG), directory], check=True,
                       env=dict(os.environ, DOCKER_BUILDKIT="0"))


if __name__ == "__main__":
    main()
