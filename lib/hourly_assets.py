"""Inspect a named ERA5-Land hourly temperature file before publishing its bytes."""

from __future__ import annotations

import calendar
import re
import warnings
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import xarray as xr


class HourlyAssetError(ValueError):
    """Portable diagnostic for an invalid hourly asset or request."""


def _requested_hours(payload):
    for key, limit in (("month", 12), ("day", 31), ("time", 24)):
        if not isinstance(payload[key], list) or not 1 <= len(payload[key]) <= limit:
            raise HourlyAssetError("invalid requested time grid")
    year = int(payload["year"])
    months = [int(value) for value in payload["month"]]
    days = [int(value) for value in payload["day"]]
    hours = [datetime.strptime(value, "%H:%M").time() for value in payload["time"]]
    if not all(1 <= day <= 31 for day in days) or any(clock.minute for clock in hours):
        raise HourlyAssetError("invalid requested day or hour")
    # Legacy semesters send day 01..31 for every month.
    stamps = [
        datetime(year, month, day, clock.hour)
        for month in months for day in days if day <= calendar.monthrange(year, month)[1]
        for clock in hours
    ]
    if not stamps or len(stamps) != len(set(stamps)):
        raise HourlyAssetError("empty or duplicated requested hours")
    return np.array(sorted(stamps), dtype="datetime64[h]")


def _axis(data, names, standard_name, axis):
    matches = [
        coord for name, coord in data.coords.items()
        if (name in names or coord.attrs.get("standard_name") == standard_name
            or coord.attrs.get("axis") == axis)
    ]
    if len(matches) != 1 or matches[0].ndim != 1:
        raise HourlyAssetError("missing or ambiguous temperature coordinate")
    coord = matches[0]
    if (coord.attrs.get("axis", axis) != axis
            or coord.attrs.get("standard_name", standard_name) != standard_name):
        raise HourlyAssetError("inconsistent coordinate metadata")
    return coord


def _spatial_axis(coord, low, high, *, longitude):
    units = str(coord.attrs.get("units", "degrees_east" if longitude else "degrees_north")).lower()
    direction = "e" if longitude else "n"
    full = "east" if longitude else "north"
    if units.replace("_", "") not in {f"{degree}{suffix}" for degree in ("degree", "degrees")
                                      for suffix in (direction, full)}:
        raise HourlyAssetError("spatial coordinates must be angular degrees")
    if coord.dtype.kind not in "iuf" or coord.size == 0:
        raise HourlyAssetError("invalid spatial axis")
    values = np.asarray(coord.values, dtype=float)
    if not np.all(np.isfinite(values)):
        raise HourlyAssetError("nonfinite spatial axis")
    if longitude:
        # CDS files can use either longitude convention. Unwrap near the query.
        if np.any((values < -180) | (values > 360)):
            raise HourlyAssetError("invalid longitude")
        center = (low + high) / 2
        values = center + (values - center + 180) % 360 - 180
    # ERA5-Land grid centers lie on tenths of a degree. Area edges may be
    # rounded by CDS; an exactly requested grid center must still be present.
    tolerance = 0.00002
    indices = np.rint(values * 10)
    if not np.allclose(values, indices / 10, atol=tolerance, rtol=0):
        raise HourlyAssetError("coordinates are off the ERA5-Land grid")
    # Compare grid indices after checking each center. Subtracting two raw
    # float32 coordinates compounds their individual rounding errors.
    increments = np.diff(indices)
    if not (np.all(increments == 1) or np.all(increments == -1)):
        raise HourlyAssetError("duplicate or discontinuous spatial coordinates")
    for boundary, observed in ((low, values.min()), (high, values.max())):
        if not (np.floor(boundary * 10 + tolerance) / 10 - tolerance <= observed
                <= np.ceil(boundary * 10 - tolerance) / 10 + tolerance):
            raise HourlyAssetError("spatial extent differs from the requested area")
    return indices


def _iso(hour):
    return np.datetime_as_string(hour, unit="s") + "Z"


def _hour_ranges(hours):
    if not hours.size:
        return []
    segments = np.split(hours, np.flatnonzero(np.diff(hours) != np.timedelta64(1, "h")) + 1)
    return [[_iso(segment[0]), _iso(segment[-1])] for segment in segments]


def _instantaneous(cell_methods, clock):
    time_names = {"time", "valid_time", clock.name, clock.dims[0]}
    # CF groups several dimensions before their common method, e.g.
    # "t: lon: mean". Parenthesized intervals and comments are annotations.
    clauses = re.sub(r"\([^)]*\)", " ", cell_methods)
    for axes, method in re.findall(r"((?:[^\s:]+\s*:\s*)+)([^\s:]+|$)", clauses):
        names = {name.strip() for name in axes.split(":")}
        if names & time_names and method != "point":
            return False
    return True


def _storage_bounds(var):
    """Return inclusive validity bounds in the stored numeric domain (NetCDF Appendix A)."""
    attrs = var.attrs
    dtype = var.dtype
    unsigned = str(attrs.get("_Unsigned", "")).lower()
    if unsigned == "true" and dtype.kind == "i":
        dtype = np.dtype(dtype.str.replace("i", "u"))
    elif unsigned == "false" and dtype.kind == "u":
        dtype = np.dtype(dtype.str.replace("u", "i"))

    def attribute(name, shape):
        value = np.asarray(attrs[name])
        if value.shape != shape or value.dtype.kind not in "iuf":
            raise HourlyAssetError("invalid numeric validity attribute")
        if dtype != var.dtype and value.dtype.kind == var.dtype.kind and value.itemsize == var.dtype.itemsize:
            value = value.astype(var.dtype, copy=False).view(dtype)
        return value

    lower = upper = None
    if "valid_range" in attrs:
        if "valid_min" in attrs or "valid_max" in attrs:
            raise HourlyAssetError("conflicting validity attributes")
        lower, upper = attribute("valid_range", (2,)).tolist()
    elif "valid_min" in attrs or "valid_max" in attrs:
        if "valid_min" in attrs:
            lower = attribute("valid_min", ()).item()
        if "valid_max" in attrs:
            upper = attribute("valid_max", ()).item()
    else:
        # Without explicit limits, NetCDF defines them from the fill value.
        # Signed byte with no declared fill reserves no missing code.
        if "_FillValue" in attrs:
            fill = attribute("_FillValue", ()).item()
        elif var.dtype.kind == "i" and var.dtype.itemsize == 1:
            return dtype, None, None
        elif var.dtype.kind == "f":
            fill = 9.969209968386869e36
        else:
            # Default integer fill codes from netcdf.h, indexed by external type.
            fill = {"i2": -32767, "i4": -2147483647, "i8": -9223372036854775806,
                    "u1": 255, "u2": 65535, "u4": 4294967295,
                    "u8": 18446744073709551614}[var.dtype.str[1:]]
            fill = np.asarray(fill, dtype=var.dtype).view(dtype).item()
        if np.isfinite(fill):
            if dtype.kind == "f":
                toward = -np.inf if fill > 0 else np.inf
                first = np.nextafter(dtype.type(fill), dtype.type(toward))
                bound = np.nextafter(first, dtype.type(toward)).item()
            else:
                bound = fill - 1 if fill > 0 else fill + 1
            if fill > 0:
                upper = bound
            else:
                lower = bound
    if (any(not np.isfinite(x) for x in (lower, upper) if x is not None)
            or lower is not None and upper is not None and lower > upper):
        raise HourlyAssetError("invalid numeric validity bounds")
    return dtype, lower, upper


def _outside_bounds(packed, bounds):
    dtype, lower, upper = bounds
    values = packed.view(dtype)
    outside = np.zeros(values.shape, dtype=bool)
    if lower is not None:
        outside |= values < lower
    if upper is not None:
        outside |= values > upper
    return outside


def _temperature_axes(ds):
    if "t2m" not in ds.data_vars:
        raise HourlyAssetError("missing t2m")
    data = ds["t2m"]
    if data.attrs.get("units") not in ("K", "kelvin", "Kelvin") or data.dtype.kind not in "iuf":
        raise HourlyAssetError("t2m must be numeric and in kelvin")
    clock = _axis(data, ("time", "valid_time"), "time", "T")
    standard_name = data.attrs.get("standard_name", "air_temperature")
    archive_temperature = (
        standard_name == "unknown"
        and data.attrs.get("GRIB_paramId") == 167
        and data.attrs.get("GRIB_shortName") == "2t"
        and data.attrs.get("GRIB_name") == "2 metre temperature"
        and data.attrs.get("GRIB_stepType") == "instant"
    )
    if ((standard_name != "air_temperature" and not archive_temperature)
            or data.attrs.get("GRIB_stepType", "instant") != "instant"
            or not _instantaneous(str(data.attrs.get("cell_methods", "")), clock)):
        raise HourlyAssetError("t2m must be instantaneous air temperature")
    lat = _axis(data, ("latitude", "lat"), "latitude", "Y")
    lon = _axis(data, ("longitude", "lon"), "longitude", "X")
    if data.ndim != 3 or {clock.dims[0], lat.dims[0], lon.dims[0]} != set(data.dims):
        raise HourlyAssetError("t2m must have independent time, latitude and longitude dimensions")
    return data.transpose(clock.dims[0], lat.dims[0], lon.dims[0]), clock, lat, lon


def _temperature_block(data, stored, bounds, selection):
    block = data[selection].values
    missing = np.isnan(block)
    if bounds[1:] != (None, None):
        # Compare before scale_factor/add_offset, including negative scales.
        missing |= _outside_bounds(stored[selection].values, bounds)
    if (np.isinf(block) & ~missing).any():
        raise HourlyAssetError("nonfinite unmasked t2m")
    return block, missing


def _inspect(ds, encoded, payload, expected, packaging):
    data, clock, lat, lon = _temperature_axes(ds)
    for axis in (clock, lat, lon):
        stored_axis = encoded[axis.name]
        if any(name in stored_axis.attrs for name in ("valid_range", "valid_min", "valid_max")):
            if _outside_bounds(stored_axis.values, _storage_bounds(stored_axis)).any():
                raise HourlyAssetError("coordinate outside its declared validity bounds")
    north, west, south, east = payload["area"]
    if not (-90 <= south <= north <= 90 and -180 <= west <= east <= 180):
        raise HourlyAssetError("invalid requested spatial extent")
    _spatial_axis(lat, south, north, longitude=False)
    _spatial_axis(lon, west, east, longitude=True)

    raw = clock.values
    if not raw.size or raw.dtype.kind != "M":
        raise HourlyAssetError("time must decode to UTC timestamps")
    hours = raw.astype("datetime64[h]")
    if (np.any(raw != hours) or np.any(hours[1:] <= hours[:-1])
            or not np.isin(hours, expected).all()):
        raise HourlyAssetError("duplicate, unordered or out-of-request UTC hours")

    # Decode packing and fill values in bounded time slabs. A missing coastal
    # cell does not make the entire hour unavailable.
    stored = encoded["t2m"].transpose(*data.dims)
    bounds = _storage_bounds(stored)
    slab = max(1, 1_000_000 // (lat.size * lon.size))
    available = np.zeros(hours.size, dtype=bool)
    missing_values = 0
    for start in range(0, hours.size, slab):
        _, missing = _temperature_block(data, stored, bounds, slice(start, start + slab))
        missing_values += int(missing.sum())
        available[start:start + slab] = ~missing.all(axis=(1, 2))
    missing_hours = int(expected.size - available.sum())
    return {
        "packaging": packaging,
        "coverage": "partial" if missing_hours else "complete",
        "first_utc": _iso(hours[0]),
        "last_utc": _iso(hours[-1]),
        "hour_ranges": _hour_ranges(hours),
        "available_hour_ranges": _hour_ranges(hours[available]),
        "expected_hours": int(expected.size),
        "observed_hours": int(hours.size),
        "missing_hours": missing_hours,
        "missing_values": missing_values,
        # A returned timestamp with only fill values is a data gap, not service lag.
        "service_lag_hours": int((expected[-1] - hours[-1]) / np.timedelta64(1, "h")),
    }


@contextmanager
def _open_temperature(path):
    try:
        with path.open("rb") as stream:
            signature = stream.read(8)
        # Decoder warnings can include private variable metadata and source paths.
        # Multiple missing codes are decoded together. Fail closed on other CF
        # serialization warnings, keeping backend diagnostics local to this read.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            warnings.simplefilter("error", xr.SerializationWarning)
            warnings.filterwarnings("ignore", r".*multiple fill values.*decoding all values to NaN",
                                    category=xr.SerializationWarning)
            if signature == b"\x89HDF\r\n\x1a\n":
                engine, packaging = "h5netcdf", "netcdf4"
                # The digest can qualify only data stored in the named raw file.
                import h5py
                with h5py.File(path, "r") as container:
                    for name in container:
                        if not isinstance(container.get(name, getlink=True), h5py.HardLink):
                            raise HourlyAssetError("expected self-contained NetCDF variables")
                        member = container[name]
                        if isinstance(member, h5py.Dataset) and (member.is_virtual or member.external):
                            raise HourlyAssetError("expected self-contained NetCDF variables")
            elif signature[:4] in (b"CDF\x01", b"CDF\x02"):
                engine, packaging = "scipy", "netcdf3"
            else:
                raise HourlyAssetError("expected an unarchived NetCDF file")
            with xr.open_dataset(path, engine=engine, decode_cf=False, cache=False) as encoded:
                with xr.decode_cf(encoded, mask_and_scale=True) as ds:
                    yield ds, encoded, packaging
    except HourlyAssetError:
        raise
    except Exception:
        # Backend and filesystem exceptions can contain private paths or metadata.
        raise HourlyAssetError("unable to decode requested temperature NetCDF") from None


def inspect_hourly_asset(path: Path, request: dict) -> dict:
    """Inspect raw content and report UTC availability without modifying the file."""
    with _open_temperature(path) as (ds, encoded, packaging):
        payload = request["payload"]
        if request["dataset"] != "reanalysis-era5-land" or payload["variable"] != ["2m_temperature"]:
            raise HourlyAssetError("expected an ERA5-Land 2m temperature request")
        return _inspect(ds, encoded, payload, _requested_hours(payload), packaging)


def _lag_grid(ds, encoded, area, hours):
    data, clock, lat, lon = _temperature_axes(ds)
    north, west, south, east = area
    y = _spatial_axis(lat, south, north, longitude=False)
    x = _spatial_axis(lon, west, east, longitude=True)
    start = int(np.searchsorted(clock.values, hours[0]))
    if not np.array_equal(clock.values[start:start + len(hours)], hours):
        raise HourlyAssetError("lag timestamps differ from the owning asset")
    # Align both files by physical cell even when their axes run in opposite directions.
    order = {axis.dims[0]: slice(None, None, -1) for axis, grid in ((lat, y), (lon, x))
             if grid[0] > grid[-1]}
    data = data.isel(order)
    stored = encoded["t2m"].transpose(*data.dims).isel(order)
    bounds = _storage_bounds(stored)
    samples = (_temperature_block(data, stored, bounds, i) for i in range(start, start + len(hours)))
    return (np.sort(y), np.sort(x)), samples


def verify_lag_samples(candidate: Path, owner: Path, area: list, first: str, last: str) -> None:
    """Compare the qualified raw files on the overlapping UTC hours, one plane at a time."""
    first_hour, last_hour = (np.datetime64(stamp[:-1], "h") for stamp in (first, last))
    hours = np.arange(first_hour, last_hour + np.timedelta64(1, "h"), dtype="datetime64[h]")
    with _open_temperature(candidate) as new, _open_temperature(owner) as old:
        grid, samples = _lag_grid(*new[:2], area, hours)
        old_grid, old_samples = _lag_grid(*old[:2], area, hours)
        if any(not np.array_equal(a, b) for a, b in zip(grid, old_grid)):
            raise HourlyAssetError("lag grid differs from the owning asset")
        for (values, missing), (prior, prior_missing) in zip(samples, old_samples, strict=True):
            if (not np.array_equal(missing, prior_missing)
                    or not np.array_equal(values[~missing], prior[~missing])):
                raise HourlyAssetError("lag temperature samples differ from the owning asset")
