"""Locate shared examples and build inputs in release and development checkouts."""

from pathlib import Path

PRODUCT = Path(__file__).resolve().parents[1]
DOCKER = PRODUCT / "docker"
CLOUDRUN = DOCKER / "cloudrun"
EXAMPLE = PRODUCT / "examples" / "climate"
REPLAY_FIXTURES = PRODUCT / "tests/fixtures/ecofill"
JOINT = PRODUCT / "examples" / "ecofill"
CONTRACTS = PRODUCT / "contracts"
VECTORS = PRODUCT / "tests" / "fixtures" / "era5_correction.json"
