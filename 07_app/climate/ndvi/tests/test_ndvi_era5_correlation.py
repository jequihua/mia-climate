"""Tests for ``lib.ndvi_era5_correlation`` and ``scripts/09_compute_ndvi_era5_correlation.py``.

Synthetic in-memory series pin expected lag/correlation values for each
code path. The fixture at ``tests/fixtures/ndvi_era5_monthly_points.csv``
is used for end-to-end CLI and pipeline tests.

Three fixture points cover the three required DoD cases:
    pt_lag2_pos      -- best_lag=2, positive correlation
    pt_neg_corr      -- best_lag=0, negative correlation
    pt_insufficient  -- skipped: insufficient_overlap
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.ndvi_era5_correlation import (
    DEFAULT_MAX_LAG,
    DEFAULT_MIN_LAG,
    DEFAULT_MIN_OVERLAP,
    EXECUTION_STATUS_COMPLETED,
    MANIFEST_TYPE,
    OUTPUT_COLUMNS,
    REASON_INSUFFICIENT_OVERLAP,
    REASON_NAN_CONTAMINATED,
    REQUIRES_NETWORK,
    STATUS_OK,
    STATUS_SKIPPED,
    NdviEra5CorrelationError,
    build_manifest,
    compute_all_correlations,
    compute_file_hash,
    correlate_one_series,
    load_input_csv,
    write_manifest,
    write_summary_csv,
)

FIXTURE_CSV = REPO_ROOT / "tests" / "fixtures" / "ndvi_era5_monthly_points.csv"
CANONICAL_SUMMARY = REPO_ROOT / "runs" / "dev_region" / "ndvi_era5_correlation_summary.csv"
CANONICAL_MANIFEST = REPO_ROOT / "runs" / "dev_region" / "ndvi_era5_correlation_manifest.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sine_series(n: int, *, freq: int = 12, phase_offset: int = 0,
                 amplitude: float = 1.0, base: float = 0.0) -> list[float]:
    """Deterministic sinusoidal series of length n."""
    return [
        base + amplitude * math.sin(2 * math.pi * (t + phase_offset) / freq)
        for t in range(n)
    ]


# ---------------------------------------------------------------------------
# load_input_csv
# ---------------------------------------------------------------------------


def test_load_input_csv_fixture():
    rows = load_input_csv(FIXTURE_CSV)
    assert len(rows) == 108  # 36 months * 3 points
    assert all(r["era5_variable"] == "tmax" for r in rows)
    first = rows[0]
    assert first["point_id"] in {"pt_lag2_pos", "pt_neg_corr", "pt_insufficient"}
    assert isinstance(first["lat"], float)
    assert isinstance(first["lon"], float)


def test_load_input_csv_missing_file(tmp_path):
    with pytest.raises(NdviEra5CorrelationError, match="not found"):
        load_input_csv(tmp_path / "nonexistent.csv")


def test_load_input_csv_missing_columns(tmp_path):
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("point_id,lat,lon\n1,10,20\n", encoding="utf-8")
    with pytest.raises(NdviEra5CorrelationError, match="missing required columns"):
        load_input_csv(bad_csv)


def test_load_input_csv_empty(tmp_path):
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text(
        "point_id,lat,lon,month,ndvi,era5_variable,era5_value\n",
        encoding="utf-8",
    )
    with pytest.raises(NdviEra5CorrelationError, match="no data rows"):
        load_input_csv(empty_csv)


def test_load_input_csv_nan_ndvi(tmp_path):
    """Blank ndvi cell is loaded as None (not a crash)."""
    csv_path = tmp_path / "sparse.csv"
    csv_path.write_text(
        "point_id,lat,lon,month,ndvi,era5_variable,era5_value\n"
        "p1,10.0,-20.0,2000-01-01,,tmax,30.0\n",
        encoding="utf-8",
    )
    rows = load_input_csv(csv_path)
    assert rows[0]["ndvi"] is None


def test_load_input_csv_month_formats(tmp_path):
    """Both YYYY-MM-DD and YYYY-MM month formats are accepted."""
    csv_path = tmp_path / "months.csv"
    csv_path.write_text(
        "point_id,lat,lon,month,ndvi,era5_variable,era5_value\n"
        "p1,10.0,-20.0,2000-01,0.5,tmax,30.0\n"
        "p1,10.0,-20.0,2000-02-01,0.6,tmax,31.0\n",
        encoding="utf-8",
    )
    rows = load_input_csv(csv_path)
    assert rows[0]["month"] == "2000-01-01"
    assert rows[1]["month"] == "2000-02-01"


# ---------------------------------------------------------------------------
# _pearson_r via correlate_one_series (no direct import needed)
# ---------------------------------------------------------------------------


def test_pearson_perfect_positive():
    ndvi = _sine_series(36, amplitude=0.3, base=0.5)
    era5 = _sine_series(36, amplitude=7.0, base=27.0)
    result = correlate_one_series(ndvi, era5, min_lag=0, max_lag=0, min_overlap=6)
    assert result["status"] == STATUS_OK
    assert abs(result["best_correlation"] - 1.0) < 1e-6


def test_pearson_perfect_negative():
    ndvi = _sine_series(36, amplitude=-0.3, base=0.5)
    era5 = _sine_series(36, amplitude=7.0, base=27.0)
    result = correlate_one_series(ndvi, era5, min_lag=0, max_lag=0, min_overlap=6)
    assert result["status"] == STATUS_OK
    assert result["best_correlation"] < -0.999


def test_pearson_constant_series_skipped():
    """Constant ndvi yields NaN r -> no valid lag -> skipped."""
    ndvi = [0.5] * 36
    era5 = _sine_series(36, amplitude=7.0, base=27.0)
    result = correlate_one_series(ndvi, era5, min_lag=-1, max_lag=1, min_overlap=6)
    # constant ndvi -> r=nan -> all lags fail -> skipped
    assert result["status"] == STATUS_SKIPPED


def test_pearson_too_few_points():
    """Series shorter than min_overlap at every lag -> skipped."""
    ndvi = [0.5, 0.6]
    era5 = [30.0, 31.0]
    result = correlate_one_series(ndvi, era5, min_lag=-1, max_lag=1, min_overlap=6)
    assert result["status"] == STATUS_SKIPPED


# ---------------------------------------------------------------------------
# correlate_one_series -- aligned_valid_pairs behaviour
# ---------------------------------------------------------------------------


def test_positive_lag_alignment():
    """At lag=2, ndvi[2:] is aligned with era5[:n-2]."""
    ndvi = _sine_series(36, phase_offset=-2, amplitude=0.3, base=0.5)
    era5 = _sine_series(36, amplitude=7.0, base=27.0)
    result = correlate_one_series(ndvi, era5, min_lag=-6, max_lag=6, min_overlap=6)
    assert result["status"] == STATUS_OK
    assert result["best_lag_months"] == 2
    assert result["best_correlation"] > 0.99


def test_negative_lag_alignment():
    """At lag=-2, ndvi[:n-2] is aligned with era5[2:]."""
    ndvi = _sine_series(36, phase_offset=2, amplitude=0.3, base=0.5)
    era5 = _sine_series(36, amplitude=7.0, base=27.0)
    result = correlate_one_series(ndvi, era5, min_lag=-6, max_lag=6, min_overlap=6)
    assert result["status"] == STATUS_OK
    assert result["best_lag_months"] == -2
    assert result["best_correlation"] > 0.99


# ---------------------------------------------------------------------------
# correlate_one_series -- status / reason paths
# ---------------------------------------------------------------------------


def test_correlate_ok_positive_lag():
    ndvi = _sine_series(36, phase_offset=-2, amplitude=0.3, base=0.5)
    era5 = _sine_series(36, amplitude=7.0, base=27.0)
    result = correlate_one_series(ndvi, era5, min_lag=-6, max_lag=6, min_overlap=6)
    assert result["status"] == STATUS_OK
    assert result["best_lag_months"] == 2
    assert result["best_correlation"] > 0.0
    assert result["abs_correlation"] > 0.99
    assert result["n_months"] == 36
    assert result["n_overlap"] >= 30


def test_correlate_ok_negative_corr():
    ndvi = [0.5 - 0.3 * math.sin(2 * math.pi * t / 12) for t in range(36)]
    era5 = [27.0 + 7.0 * math.sin(2 * math.pi * t / 12) for t in range(36)]
    result = correlate_one_series(ndvi, era5, min_lag=-6, max_lag=6, min_overlap=6)
    assert result["status"] == STATUS_OK
    assert result["best_lag_months"] == 0
    assert result["best_correlation"] < -0.99
    assert result["abs_correlation"] > 0.99


def test_correlate_skipped_insufficient_overlap():
    """Only 3 valid ndvi values -> never reaches min_overlap=6 at any lag."""
    ndvi = [0.5 if t < 3 else None for t in range(36)]
    era5 = [27.0 + 7.0 * math.sin(2 * math.pi * t / 12) for t in range(36)]
    result = correlate_one_series(ndvi, era5, min_lag=-6, max_lag=6, min_overlap=6)
    assert result["status"] == STATUS_SKIPPED
    assert result["reason"] == REASON_INSUFFICIENT_OVERLAP
    assert result["best_lag_months"] is None
    assert result["best_correlation"] is None
    assert result["abs_correlation"] is None
    assert result["n_months"] == 36
    assert result["n_overlap"] == 3  # 3 valid pairs at lag=0


def test_correlate_skipped_nan_contaminated():
    """All ndvi values None -> 0 valid pairs at lag=0 -> nan_contaminated."""
    ndvi = [None] * 36
    era5 = [27.0 + 7.0 * math.sin(2 * math.pi * t / 12) for t in range(36)]
    result = correlate_one_series(ndvi, era5, min_lag=-6, max_lag=6, min_overlap=6)
    assert result["status"] == STATUS_SKIPPED
    assert result["reason"] == REASON_NAN_CONTAMINATED
    assert result["n_overlap"] == 0


# ---------------------------------------------------------------------------
# compute_all_correlations -- grouping, dedup, sort
# ---------------------------------------------------------------------------


def test_compute_all_correlations_fixture():
    rows = load_input_csv(FIXTURE_CSV)
    results = compute_all_correlations(rows, min_lag=-6, max_lag=6)
    assert len(results) == 3

    by_id = {r["point_id"]: r for r in results}

    p1 = by_id["pt_lag2_pos"]
    assert p1["status"] == STATUS_OK
    assert p1["best_lag_months"] == 2
    assert p1["best_correlation"] > 0.99
    assert p1["era5_variable"] == "tmax"

    p2 = by_id["pt_neg_corr"]
    assert p2["status"] == STATUS_OK
    assert p2["best_lag_months"] == 0
    assert p2["best_correlation"] < -0.99

    p3 = by_id["pt_insufficient"]
    assert p3["status"] == STATUS_SKIPPED
    assert p3["reason"] == REASON_INSUFFICIENT_OVERLAP


def test_compute_all_correlations_dedup(tmp_path):
    """Duplicate months in a group are silently dropped (first kept)."""
    csv_path = tmp_path / "dup.csv"
    lines = [
        "point_id,lat,lon,month,ndvi,era5_variable,era5_value",
    ]
    for t in range(24):
        m = f"200{t//12}-{t%12+1:02d}-01"
        ndvi = 0.5 + 0.3 * math.sin(2 * math.pi * (t - 2) / 12)
        era5 = 27.0 + 7.0 * math.sin(2 * math.pi * t / 12)
        lines.append(f"p1,10.0,-20.0,{m},{ndvi:.6f},tmax,{era5:.6f}")
    # Add a duplicate of month 0
    lines.append(f"p1,10.0,-20.0,2000-01-01,0.99,tmax,99.0")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rows = load_input_csv(csv_path)
    results = compute_all_correlations(rows, min_lag=-6, max_lag=6)
    # The duplicate row is dropped; correlation should still work on the 24 clean rows
    assert results[0]["status"] == STATUS_OK
    assert results[0]["n_months"] == 24  # dup dropped, so 24 rows


def test_compute_all_correlations_sorted_output(tmp_path):
    """Results are in sorted (point_id, era5_variable) order."""
    csv_path = tmp_path / "two.csv"
    lines = ["point_id,lat,lon,month,ndvi,era5_variable,era5_value"]
    for t in range(24):
        m = f"200{t//12}-{t%12+1:02d}-01"
        lines.append(f"z_pt,10.0,-20.0,{m},0.5,tmax,27.0")
        lines.append(f"a_pt,10.0,-20.0,{m},0.5,tmax,27.0")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rows = load_input_csv(csv_path)
    results = compute_all_correlations(rows, min_lag=0, max_lag=0)
    assert results[0]["point_id"] == "a_pt"
    assert results[1]["point_id"] == "z_pt"


# ---------------------------------------------------------------------------
# write_summary_csv and write_manifest
# ---------------------------------------------------------------------------


def test_write_summary_csv_columns(tmp_path):
    rows = load_input_csv(FIXTURE_CSV)
    results = compute_all_correlations(rows, min_lag=-6, max_lag=6)
    out_path = tmp_path / "summary.csv"
    write_summary_csv(out_path, results)
    assert out_path.exists()
    with open(out_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert list(reader.fieldnames) == OUTPUT_COLUMNS
        data = list(reader)
    assert len(data) == 3


def test_write_summary_csv_deterministic(tmp_path):
    rows = load_input_csv(FIXTURE_CSV)
    results = compute_all_correlations(rows, min_lag=-6, max_lag=6)
    p1 = tmp_path / "run1.csv"
    p2 = tmp_path / "run2.csv"
    write_summary_csv(p1, results)
    write_summary_csv(p2, results)
    assert p1.read_bytes() == p2.read_bytes()


def test_write_manifest_deterministic(tmp_path):
    rows = load_input_csv(FIXTURE_CSV)
    results = compute_all_correlations(rows, min_lag=-6, max_lag=6)
    summary_path = tmp_path / "summary.csv"
    write_summary_csv(summary_path, results)
    output_hash = compute_file_hash(summary_path)
    input_hash = compute_file_hash(FIXTURE_CSV)

    def _make():
        m = build_manifest(
            input_path=FIXTURE_CSV,
            input_hash=input_hash,
            output_summary_path=summary_path,
            output_summary_hash=output_hash,
            min_lag=-6,
            max_lag=6,
            total_rows=len(rows),
            point_ids=sorted({r["point_id"] for r in rows}),
            era5_variables=sorted({r["era5_variable"] for r in rows}),
            result_rows=results,
            created_by="test",
        )
        p = tmp_path / f"manifest_{id(m)}.json"
        write_manifest(p, m)
        return p

    p1 = _make()
    p2 = _make()
    assert p1.read_bytes() == p2.read_bytes()


# ---------------------------------------------------------------------------
# build_manifest -- field checks
# ---------------------------------------------------------------------------


def test_build_manifest_required_fields():
    rows = load_input_csv(FIXTURE_CSV)
    results = compute_all_correlations(rows, min_lag=-6, max_lag=6)
    m = build_manifest(
        input_path=FIXTURE_CSV,
        input_hash="sha256:abc",
        output_summary_path=Path("runs/dev_region/ndvi_era5_correlation_summary.csv"),
        output_summary_hash="sha256:def",
        min_lag=-6,
        max_lag=6,
        total_rows=len(rows),
        point_ids=sorted({r["point_id"] for r in rows}),
        era5_variables=sorted({r["era5_variable"] for r in rows}),
        result_rows=results,
        created_by="test",
    )
    assert m["manifest_type"] == MANIFEST_TYPE
    assert m["requires_network"] is False
    assert m["execution_status"] == EXECUTION_STATUS_COMPLETED
    assert m["ok_count"] == 2
    assert m["skipped_count"] == 1
    assert m["point_count"] == 3
    assert m["min_lag_months"] == -6
    assert m["max_lag_months"] == 6
    assert m["era5_variable_list"] == ["tmax"]
    assert m["total_input_rows"] == 108


# ---------------------------------------------------------------------------
# Import safety
# ---------------------------------------------------------------------------


def test_import_safety():
    """Importing lib.ndvi_era5_correlation in a clean process must not eagerly load heavy libs."""
    import subprocess

    cmd = [
        sys.executable,
        "-c",
        (
            "import sys; sys.path.insert(0, '.'); "
            "import lib.ndvi_era5_correlation; "
            "heavy = ('xarray', 'rasterio', 'rioxarray', 'geopandas', 'cdsapi'); "
            "eager = [m for m in heavy if m in sys.modules]; "
            "assert eager == [], eager"
        ),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_ROOT))
    assert result.returncode == 0, f"import safety failed: {result.stderr}"


# ---------------------------------------------------------------------------
# CLI smoke tests
# ---------------------------------------------------------------------------


def _load_script():
    import importlib.util
    script_path = REPO_ROOT / "scripts" / "09_compute_ndvi_era5_correlation.py"
    spec = importlib.util.spec_from_file_location("ndvi_corr_script", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_exits_zero(tmp_path):
    script = _load_script()
    rc = script.main([
        "--input", str(FIXTURE_CSV),
        "--output-summary", str(tmp_path / "summary.csv"),
        "--output-manifest", str(tmp_path / "manifest.json"),
        "--min-lag", "-6",
        "--max-lag", "6",
    ])
    assert rc == 0
    assert (tmp_path / "summary.csv").exists()
    assert (tmp_path / "manifest.json").exists()


def test_cli_inverted_lag_range_returns_2(tmp_path):
    script = _load_script()
    rc = script.main([
        "--input", str(FIXTURE_CSV),
        "--output-summary", str(tmp_path / "s.csv"),
        "--output-manifest", str(tmp_path / "m.json"),
        "--min-lag", "3",
        "--max-lag", "-3",
    ])
    assert rc == 2


def test_cli_missing_input_returns_2(tmp_path):
    script = _load_script()
    rc = script.main([
        "--input", str(tmp_path / "no_such.csv"),
        "--output-summary", str(tmp_path / "s.csv"),
        "--output-manifest", str(tmp_path / "m.json"),
    ])
    assert rc == 2


# ---------------------------------------------------------------------------
# Canonical artifact pin (DoD)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not CANONICAL_MANIFEST.exists(),
    reason="canonical manifest not yet generated",
)
def test_canonical_manifest_type():
    data = json.loads(CANONICAL_MANIFEST.read_text(encoding="utf-8"))
    assert data["manifest_type"] == MANIFEST_TYPE
    assert data["requires_network"] is False
    assert data["execution_status"] == EXECUTION_STATUS_COMPLETED


@pytest.mark.skipif(
    not CANONICAL_SUMMARY.exists(),
    reason="canonical summary not yet generated",
)
def test_canonical_summary_has_required_rows():
    with open(CANONICAL_SUMMARY, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    statuses = {r["point_id"]: r["status"] for r in rows}
    lags = {r["point_id"]: r["best_lag_months"] for r in rows}
    corrs = {r["point_id"]: float(r["best_correlation"]) for r in rows if r["best_correlation"]}

    # One point with known positive best lag
    assert lags.get("pt_lag2_pos") == "2", lags
    # One point with known negative best correlation
    assert corrs.get("pt_neg_corr", 0.0) < -0.99, corrs
    # One point marked invalid
    assert statuses.get("pt_insufficient") == STATUS_SKIPPED, statuses


@pytest.mark.skipif(
    not CANONICAL_SUMMARY.exists() or not CANONICAL_MANIFEST.exists(),
    reason="canonical outputs not yet generated",
)
def test_canonical_outputs_deterministic(tmp_path):
    """Re-running the script produces byte-identical canonical outputs.

    The summary CSV is path-free: it must match byte-for-byte.
    The manifest contains the CLI path strings; we compare content-hash
    fields rather than raw bytes to avoid cross-platform path differences.
    """
    import subprocess

    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "09_compute_ndvi_era5_correlation.py"),
            "--input", str(FIXTURE_CSV),
            "--output-summary", str(tmp_path / "summary.csv"),
            "--output-manifest", str(tmp_path / "manifest.json"),
            "--min-lag", "-6",
            "--max-lag", "6",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

    # Summary CSV is path-free: must be byte-identical to canonical
    assert (tmp_path / "summary.csv").read_bytes() == CANONICAL_SUMMARY.read_bytes()

    # Manifest: compare content-hash fields (path strings may differ by run context)
    canonical = json.loads(CANONICAL_MANIFEST.read_text(encoding="utf-8"))
    produced = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    for key in ("input_hash", "output_summary_hash", "ok_count", "skipped_count",
                "point_count", "result_count", "total_input_rows", "manifest_type",
                "requires_network", "execution_status", "min_lag_months",
                "max_lag_months", "era5_variable_list"):
        assert produced[key] == canonical[key], f"field {key!r} differs"
