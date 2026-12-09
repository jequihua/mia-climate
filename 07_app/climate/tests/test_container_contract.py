"""Verify the offline build context without a registry, daemon or wheel cache."""

import hashlib
import json
import runpy
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]
RECIPE = ROOT / "06_infra/container"


def test_context_selects_only_hourly_sources_and_locked_wheels(tmp_path, monkeypatch):
    build = runpy.run_path(str(RECIPE / "build.py"))
    stage = build["stage_context"]
    wheels = tmp_path / "source-wheels"
    wheels.mkdir()
    wheel = wheels / "fixture.whl"
    wheel.write_bytes(b"fixture")
    (wheels / "unlisted.secret").write_bytes(b"excluded")
    lock = tmp_path / "requirements.lock"
    sha = hashlib.sha256(wheel.read_bytes()).hexdigest()
    lock.write_text(f"# fixture.whl\nfixture==1 --hash=sha256:{sha}\n")
    monkeypatch.setitem(stage.__globals__, "WHEELS", wheels)
    monkeypatch.setitem(stage.__globals__, "LOCK", lock)
    context = tmp_path / "context"
    context.mkdir()
    stage(context)
    assert {p.relative_to(context).as_posix() for p in context.rglob("*") if p.is_file()} == {
        "Dockerfile", "requirements.lock", "wheels/fixture.whl", "scripts/10_prepare_ecofill_predictors.py",
        "lib/__init__.py", "lib/acquisition.py", "lib/download_plan.py", "lib/ecofill_exchange.py",
        "lib/ecofill_temperature.py", "lib/hourly_assets.py", "lib/pipeline_runner.py", "lib/regions.py",
    }
    wheel.write_bytes(b"wrong bytes")
    other = tmp_path / "corrupt"
    other.mkdir()
    with pytest.raises(ValueError, match="wheel digest mismatch"):
        stage(other)


def test_final_image_uses_qualified_runtime_and_public_cli():
    build = runpy.run_path(str(RECIPE / "build.py"))
    lines = (RECIPE / "Dockerfile").read_text().splitlines()
    assert [s.split()[1] for s in lines if s.startswith("FROM ")] == [build["BASE"]] * 2
    entry, = [s.removeprefix("ENTRYPOINT ") for s in lines if s.startswith("ENTRYPOINT ")]
    assert json.loads(entry) == ["python", "/app/" + build["CLI"]]
