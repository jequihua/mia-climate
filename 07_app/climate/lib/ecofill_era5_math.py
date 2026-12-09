"""Shared ERA5 additive residual correction. Times are UTC Unix nanoseconds."""

import numpy as np

ENGINE_ID = "ecofill.era5_math/1"
EPOCH_NS = 1_704_067_200_000_000_000
DAY_NS = 86_400_000_000_000
YEAR_DAYS = 365.2425


def _times(values):
    t = np.asarray(values)
    if t.ndim != 1 or t.dtype.kind != "i" or t.dtype.itemsize != 8:
        raise ValueError("times must be a one-dimensional int64 UTC nanosecond array")
    return t


def _values(values, shape):
    result = np.asarray(values, dtype=np.float64)
    if result.shape != shape:
        raise ValueError("values and times must have equal one-dimensional shapes")
    return result


def design(times, kind):
    t = _times(times)
    if kind == "constant":
        return np.ones((len(t), 1))
    if kind != "seasonal":
        raise ValueError("expected constant or seasonal fit")
    # Avoid signed integer overflow for dates near the lower nanosecond limit.
    days = (t - EPOCH_NS) / DAY_NS
    early = t < np.iinfo(np.int64).min + EPOCH_NS
    days[early] = t[early] / DAY_NS - EPOCH_NS / DAY_NS
    phase = 2 * np.pi * (days % YEAR_DAYS) / YEAR_DAYS
    return np.column_stack((np.ones(len(t)), np.sin(phase), np.cos(phase)))


def stats(times, residual, kind):
    """Sufficient statistics over rows already selected by the caller."""
    x = design(times, kind)
    y = _values(residual, (len(x),))
    return x.T @ x, x.T @ y, len(y)


def solve(xtx, xty, n, kind):
    p = {"constant": 1, "seasonal": 3}.get(kind)
    x = np.asarray(xtx, dtype=np.float64)
    y = np.asarray(xty, dtype=np.float64)
    if p is None or x.shape != (p, p) or y.shape != (p,):
        raise ValueError("statistics dimensions do not match correction kind")
    if n < p:
        return None
    tolerance = 1e-9 * max(1.0, float(np.abs(x).max()))
    if np.linalg.matrix_rank(x, tol=tolerance) < p or np.linalg.cond(x) > 1e10:
        return None
    return np.linalg.solve(x, y)


def downdate(full, times, residual, kind):
    """Remove exactly the originally eligible rows in the excluded block."""
    xtx, xty, n = full
    bx, by, bn = stats(times, residual, kind)
    return solve(xtx - bx, xty - by, n - bn, kind)


def fit_correction(times, era, truth_values, kind, *, truth_mask, exclusion_mask):
    t = _times(times)
    raw = _values(era, t.shape)
    truth = _values(truth_values, t.shape)
    masks = (np.asarray(truth_mask), np.asarray(exclusion_mask))
    if any(m.dtype != bool or m.shape != t.shape for m in masks):
        raise ValueError("truth_mask and exclusion_mask must be boolean vectors matching times")
    ok = masks[0] & ~masks[1] & np.isfinite(raw) & np.isfinite(truth)
    n = int(ok.sum())
    if kind == "raw":
        return {"kind": kind, "coef": [], "n": n}
    coef = solve(*stats(t[ok], truth[ok] - raw[ok], kind), kind)
    if coef is None:
        return None
    return {"kind": kind, "coef": coef.tolist(), "n": n}


def apply_correction(times, era, correction):
    t = _times(times)
    raw = _values(era, t.shape)
    if correction is None or correction["kind"] == "raw":
        return raw.copy()
    x = design(t, correction["kind"])
    return raw + x @ _values(correction["coef"], (x.shape[1],))
