"""Exercise the daily commands in empty scratch, leaving the snapshot fixtures pristine."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
RUN = Path("runs/dev_region")


def _file_hash(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def test_daily_dry_run_and_validator(tmp_path):
    config_path = Path("configs/rbmn_local.json")
    geometry = Path("01_data/case_studies/rbmn.geojson")
    for path in (config_path, geometry):
        (tmp_path / path).parent.mkdir(parents=True)
        shutil.copyfile(ROOT / path, tmp_path / path)

    subprocess.run(
        [sys.executable, "-B", SCRIPTS / "05_run_pipeline.py",
         "--config", config_path, "--mode", "dry-run"],
        cwd=tmp_path, check=True,
    )
    pipeline_path = RUN / "pipeline_manifest.json"
    report_path = RUN / "validation_report.json"
    subprocess.run(
        [sys.executable, "-B", SCRIPTS / "06_validate_outputs.py",
         "--pipeline-manifest", pipeline_path, "--output", report_path,
         "--output-root", RUN, "--mode", "dry-run"],
        cwd=tmp_path, check=True,
    )
    pipeline = json.loads((tmp_path / pipeline_path).read_bytes())
    assert pipeline["succeeded_count"] == 8
    assert pipeline["config_hash"] == _file_hash(tmp_path / config_path)
    for step in pipeline["steps"]:
        assert step["output_hash"] == _file_hash(tmp_path / step["output_path"])

    run = tmp_path / RUN
    plan_hash = _file_hash(run / "download_manifest.json")
    assert plan_hash == _file_hash(ROOT / RUN / "download_manifest.json")
    region_hash = _file_hash(run / "region_manifest.json")
    for acquisition_name, suffix in (("acquisition_manifest.json", ""),
                                     ("acquisition_manifest_precipitation_dry_run.json", "_precipitation")):
        acquisition_path = run / acquisition_name
        acquisition = json.loads(acquisition_path.read_bytes())
        preprocessing_path = run / f"preprocessing_manifest{suffix}.json"
        preprocessing = json.loads(preprocessing_path.read_bytes())
        index = json.loads((run / f"index_manifest{suffix}.json").read_bytes())
        assert acquisition["download_manifest_hash"] == plan_hash
        assert preprocessing["download_manifest_hash"] == plan_hash
        assert preprocessing["acquisition_manifest_hash"] == _file_hash(acquisition_path)
        assert preprocessing["region_manifest_hash"] == region_hash
        assert index["preprocessing_manifest_hash"] == _file_hash(preprocessing_path)

    report = json.loads((tmp_path / report_path).read_bytes())
    assert report["pipeline_manifest_hash"] == _file_hash(tmp_path / pipeline_path)
    assert report["execution_status"] == "passed"
    assert report["passed_count"] == 15
    assert report["skipped_count"] == 2
    assert report["failed_count"] == 0
    assert report["warning_count"] == 0


def test_existing_lf_plan_retains_its_own_identity(tmp_path):
    original = (ROOT / RUN / "download_manifest.json").read_bytes()
    plan = tmp_path / "plan.json"
    lf_bytes = original.replace(b"\r\n", b"\n")
    assert lf_bytes != original
    plan.write_bytes(lf_bytes)
    subprocess.run(
        [sys.executable, "-B", SCRIPTS / "02_download_era5_land.py",
         "--download-manifest", plan, "--output", "acquisition.json",
         "--output-root", ".", "--limit", "1", "--mode", "dry-run"],
        cwd=tmp_path, check=True,
    )
    subprocess.run(
        [sys.executable, "-B", SCRIPTS / "03_preprocess_daily.py",
         "--download-manifest", plan, "--acquisition-manifest", "acquisition.json",
         "--region-manifest", ROOT / RUN / "region_manifest.json",
         "--output", "preprocessing.json", "--output-root", ".", "--mode", "dry-run"],
        cwd=tmp_path, check=True,
    )
    assert plan.read_bytes() == lf_bytes
    expected_hash = "sha256:" + hashlib.sha256(lf_bytes).hexdigest()
    for receipt in ("acquisition.json", "preprocessing.json"):
        manifest = json.loads((tmp_path / receipt).read_bytes())
        assert manifest["download_manifest_hash"] == expected_hash
        assert manifest["request_count"] == 1
