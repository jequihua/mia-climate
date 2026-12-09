"""NDVI / ERA5 lagged cross-correlation kernel for milestone 012.

Pure tabular helpers: load an already-aligned monthly point time-series
CSV, compute lagged Pearson correlations per (point, ERA5 variable) pair,
select the lag with maximum absolute correlation, and write a deterministic
summary CSV plus manifest JSON.

Input CSV columns (required):
    point_id, lat, lon, month, ndvi, era5_variable, era5_value

Output summary CSV columns:
    point_id, lat, lon, era5_variable, best_lag_months, best_correlation,
    abs_correlation, n_months, n_overlap, status, reason

Lag convention (matches MATLAB ``crosscorr(ndvi_series, era5_series)``):
    positive lag k  -> ERA5 leads NDVI by k months
                       (vegetation responds to climate k months later)
    negative lag k  -> NDVI leads ERA5 by |k| months
    lag 0           -> no shift

No xarray, rasterio, rioxarray, geopandas, or cdsapi dependency.
numpy is imported lazily inside ``_pearson_r`` only.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MANIFEST_TYPE = "ndvi_era5_cross_correlation"

STATUS_OK = "ok"
STATUS_SKIPPED = "skipped"

REASON_NONE = ""
REASON_INSUFFICIENT_OVERLAP = "insufficient_overlap"
REASON_NAN_CONTAMINATED = "nan_contaminated"

DEFAULT_MIN_LAG = -6
DEFAULT_MAX_LAG = 6
DEFAULT_MIN_OVERLAP = 6

EXECUTION_STATUS_COMPLETED = "completed"
EXECUTION_STATUS_FAILED = "failed"

REQUIRES_NETWORK = False

OUTPUT_COLUMNS = [
    "point_id",
    "lat",
    "lon",
    "era5_variable",
    "best_lag_months",
    "best_correlation",
    "abs_correlation",
    "n_months",
    "n_overlap",
    "status",
    "reason",
]

REQUIRED_INPUT_COLUMNS = frozenset(
    {"point_id", "lat", "lon", "month", "ndvi", "era5_variable", "era5_value"}
)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class NdviEra5CorrelationError(ValueError):
    """Raised when the input CSV or computation parameters are invalid."""


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def compute_file_hash(path: Path) -> str:
    """Return ``sha256:<hex>`` digest of the file at *path*."""
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return f"sha256:{h.hexdigest()}"


def _parse_float_or_none(value: str) -> float | None:
    """Parse a float from a CSV cell; return None if blank, NaN, or infinite."""
    v = value.strip()
    if not v:
        return None
    try:
        f = float(v)
    except ValueError:
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def _parse_month(value: str) -> str:
    """Normalize a month string to ISO ``YYYY-MM-DD`` with day fixed at 1.

    Accepts ``YYYY-MM`` or ``YYYY-MM-DD`` (and anything ``datetime.strptime``
    can parse with those two formats).
    """
    v = value.strip()
    for fmt in ("%Y-%m-%d", "%Y-%m"):
        try:
            dt = datetime.strptime(v, fmt)
            return date(dt.year, dt.month, 1).isoformat()
        except ValueError:
            continue
    raise NdviEra5CorrelationError(f"cannot parse month value {v!r}")


def load_input_csv(path: Path) -> list[dict[str, Any]]:
    """Load and parse the monthly point time-series CSV.

    Returns a list of row dicts with keys:
        ``point_id`` (str), ``lat`` (float), ``lon`` (float),
        ``month`` (str, ``YYYY-MM-DD``),
        ``ndvi`` (float or None), ``era5_variable`` (str),
        ``era5_value`` (float or None).

    Raises :exc:`NdviEra5CorrelationError` on missing file, missing columns,
    or unparseable lat/lon.
    """
    path = Path(path)
    if not path.exists():
        raise NdviEra5CorrelationError(f"input CSV not found: {path}")
    rows: list[dict[str, Any]] = []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise NdviEra5CorrelationError("input CSV appears empty (no header row)")
        missing = REQUIRED_INPUT_COLUMNS - {f.strip() for f in reader.fieldnames}
        if missing:
            raise NdviEra5CorrelationError(
                f"input CSV is missing required columns: {sorted(missing)}"
            )
        for lineno, raw in enumerate(reader, start=2):
            try:
                lat = _parse_float_or_none(raw["lat"])
                lon = _parse_float_or_none(raw["lon"])
                if lat is None or lon is None:
                    raise NdviEra5CorrelationError(
                        f"row {lineno}: lat or lon is missing or invalid"
                    )
                rows.append(
                    {
                        "point_id": raw["point_id"].strip(),
                        "lat": lat,
                        "lon": lon,
                        "month": _parse_month(raw["month"]),
                        "ndvi": _parse_float_or_none(raw["ndvi"]),
                        "era5_variable": raw["era5_variable"].strip(),
                        "era5_value": _parse_float_or_none(raw["era5_value"]),
                    }
                )
            except NdviEra5CorrelationError:
                raise
            except Exception as exc:
                raise NdviEra5CorrelationError(f"row {lineno}: {exc}") from exc
    if not rows:
        raise NdviEra5CorrelationError("input CSV has no data rows")
    return rows


# ---------------------------------------------------------------------------
# Math kernel
# ---------------------------------------------------------------------------


def _pearson_r(x: list[float], y: list[float]) -> float:
    """Pearson correlation coefficient for two equal-length lists.

    Returns ``nan`` if either vector is constant, or if ``len(x) < 2``.
    Imports numpy lazily.
    """
    import numpy as np

    if len(x) < 2:
        return float("nan")
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    xm = xa - xa.mean()
    ym = ya - ya.mean()
    denom_sq = float(np.dot(xm, xm)) * float(np.dot(ym, ym))
    if denom_sq == 0.0:
        return float("nan")
    return float(np.dot(xm, ym) / math.sqrt(denom_sq))


def _aligned_valid_pairs(
    ndvi: list[float | None],
    era5: list[float | None],
    lag: int,
) -> tuple[list[float], list[float]]:
    """Shift two series by *lag* steps and return only non-None paired values.

    Positive *lag*: ERA5 leads NDVI by ``lag`` months.
        Aligned slice: ``ndvi[lag:]`` vs ``era5[:n-lag]``.
    Negative *lag*: NDVI leads ERA5 by ``|lag|`` months.
        Aligned slice: ``ndvi[:n-|lag|]`` vs ``era5[|lag|:]``.
    Lag zero: full alignment, no shift.
    """
    n = len(ndvi)
    if lag > 0:
        nd_slice = ndvi[lag:]
        er_slice = era5[: n - lag]
    elif lag < 0:
        k = -lag
        nd_slice = ndvi[: n - k]
        er_slice = era5[k:]
    else:
        nd_slice = ndvi
        er_slice = era5
    valid_nd: list[float] = []
    valid_er: list[float] = []
    for nd, er in zip(nd_slice, er_slice):
        if nd is not None and er is not None:
            valid_nd.append(nd)
            valid_er.append(er)
    return valid_nd, valid_er


def correlate_one_series(
    ndvi: list[float | None],
    era5: list[float | None],
    *,
    min_lag: int = DEFAULT_MIN_LAG,
    max_lag: int = DEFAULT_MAX_LAG,
    min_overlap: int = DEFAULT_MIN_OVERLAP,
) -> dict[str, Any]:
    """Compute lagged Pearson correlations for one (point, variable) pair.

    Returns a dict with keys:
        ``best_lag_months``, ``best_correlation``, ``abs_correlation``,
        ``n_months``, ``n_overlap``, ``status``, ``reason``.

    *ndvi* and *era5* must be equal-length lists (may contain ``None`` for
    missing values).  ``len(ndvi)`` is recorded as ``n_months``.
    """
    n_months = len(ndvi)
    best_lag: int | None = None
    best_r: float | None = None
    best_n: int = 0

    for lag in range(min_lag, max_lag + 1):
        valid_nd, valid_er = _aligned_valid_pairs(ndvi, era5, lag)
        if len(valid_nd) < min_overlap:
            continue
        r = _pearson_r(valid_nd, valid_er)
        if math.isnan(r):
            continue
        if best_r is None or abs(r) > abs(best_r):
            best_r = r
            best_lag = lag
            best_n = len(valid_nd)

    if best_r is None:
        # Determine reason: check how many valid pairs exist at lag=0
        valid_nd_0, _ = _aligned_valid_pairs(ndvi, era5, 0)
        n_valid_at_0 = len(valid_nd_0)
        if n_valid_at_0 == 0:
            reason = REASON_NAN_CONTAMINATED
        else:
            reason = REASON_INSUFFICIENT_OVERLAP
        return {
            "best_lag_months": None,
            "best_correlation": None,
            "abs_correlation": None,
            "n_months": n_months,
            "n_overlap": n_valid_at_0,
            "status": STATUS_SKIPPED,
            "reason": reason,
        }

    return {
        "best_lag_months": best_lag,
        "best_correlation": round(best_r, 8),
        "abs_correlation": round(abs(best_r), 8),
        "n_months": n_months,
        "n_overlap": best_n,
        "status": STATUS_OK,
        "reason": REASON_NONE,
    }


# ---------------------------------------------------------------------------
# Pipeline over all (point, variable) groups
# ---------------------------------------------------------------------------


def compute_all_correlations(
    rows: list[dict[str, Any]],
    *,
    min_lag: int = DEFAULT_MIN_LAG,
    max_lag: int = DEFAULT_MAX_LAG,
    min_overlap: int = DEFAULT_MIN_OVERLAP,
) -> list[dict[str, Any]]:
    """Group rows by ``(point_id, era5_variable)`` and correlate each group.

    Groups are processed in sorted order for deterministic output.
    Duplicate months within a group are dropped (first occurrence kept).
    """
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (row["point_id"], row["era5_variable"])
        groups[key].append(row)

    results: list[dict[str, Any]] = []
    for (point_id, era5_variable), group_rows in sorted(groups.items()):
        group_rows.sort(key=lambda r: r["month"])

        seen_months: set[str] = set()
        deduped: list[dict[str, Any]] = []
        for r in group_rows:
            if r["month"] not in seen_months:
                seen_months.add(r["month"])
                deduped.append(r)

        lat = deduped[0]["lat"]
        lon = deduped[0]["lon"]
        ndvi_arr = [r["ndvi"] for r in deduped]
        era5_arr = [r["era5_value"] for r in deduped]

        corr = correlate_one_series(
            ndvi_arr,
            era5_arr,
            min_lag=min_lag,
            max_lag=max_lag,
            min_overlap=min_overlap,
        )

        results.append(
            {
                "point_id": point_id,
                "lat": lat,
                "lon": lon,
                "era5_variable": era5_variable,
                **corr,
            }
        )

    return results


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------


def write_summary_csv(path: Path, result_rows: list[dict[str, Any]]) -> None:
    """Write the correlation summary CSV with stable column order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for row in result_rows:
            writer.writerow({col: ("" if row.get(col) is None else row.get(col, "")) for col in OUTPUT_COLUMNS})


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    """Write the manifest JSON (sorted keys, 2-space indent, no timestamp)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Manifest builder
# ---------------------------------------------------------------------------


def build_manifest(
    *,
    input_path: Path,
    input_hash: str,
    output_summary_path: Path,
    output_summary_hash: str,
    min_lag: int,
    max_lag: int,
    total_rows: int,
    point_ids: list[str],
    era5_variables: list[str],
    result_rows: list[dict[str, Any]],
    created_by: str,
) -> dict[str, Any]:
    """Assemble a deterministic manifest dict for the correlation run."""
    ok_count = sum(1 for r in result_rows if r["status"] == STATUS_OK)
    skipped_count = sum(1 for r in result_rows if r["status"] == STATUS_SKIPPED)
    return {
        "created_by": created_by,
        "era5_variable_list": sorted(era5_variables),
        "execution_status": EXECUTION_STATUS_COMPLETED,
        "input_hash": input_hash,
        "input_path": str(input_path).replace("\\", "/"),
        "manifest_type": MANIFEST_TYPE,
        "max_lag_months": max_lag,
        "min_lag_months": min_lag,
        "ok_count": ok_count,
        "output_summary_hash": output_summary_hash,
        "output_summary_path": str(output_summary_path).replace("\\", "/"),
        "point_count": len(point_ids),
        "requires_network": REQUIRES_NETWORK,
        "result_count": len(result_rows),
        "skipped_count": skipped_count,
        "total_input_rows": total_rows,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

__all__ = [
    "DEFAULT_MAX_LAG",
    "DEFAULT_MIN_LAG",
    "DEFAULT_MIN_OVERLAP",
    "EXECUTION_STATUS_COMPLETED",
    "EXECUTION_STATUS_FAILED",
    "MANIFEST_TYPE",
    "OUTPUT_COLUMNS",
    "REASON_INSUFFICIENT_OVERLAP",
    "REASON_NAN_CONTAMINATED",
    "REASON_NONE",
    "REQUIRES_NETWORK",
    "REQUIRED_INPUT_COLUMNS",
    "STATUS_OK",
    "STATUS_SKIPPED",
    "NdviEra5CorrelationError",
    "build_manifest",
    "compute_all_correlations",
    "compute_file_hash",
    "correlate_one_series",
    "load_input_csv",
    "write_manifest",
    "write_summary_csv",
]
