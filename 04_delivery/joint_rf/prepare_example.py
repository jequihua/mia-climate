"""Prepare synthetic hourly weather and tower observations for an offline ecofill RF run."""

import argparse
import json
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import xarray as xr

from prepare_station import prepare_station


TARGET = "tower-temperature"
MAPPING = "tower-grid"
CALIBRATION = "tower-constant"


def write_json(path, value):
    path.write_bytes((json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def utc_text(stamp):
    return stamp.isoformat(timespec="seconds").replace("+00:00", "Z")


def write_weather(path, start, hours):
    # Instantaneous alignment reads the following hour for its final interval.
    elapsed = np.arange(hours + 1)
    raw_c = 17 + 3 * np.sin(2 * np.pi * elapsed / 24) + 0.02 * elapsed
    clock = np.datetime64(start.date(), "h") + elapsed.astype("timedelta64[h]")
    temperature = (("time", "latitude", "longitude"), (raw_c + 273.15)[:, None, None],
                   {"units": "K", "standard_name": "air_temperature"})
    weather = xr.Dataset({"t2m": temperature},
                         coords={"time": clock, "latitude": [10.0], "longitude": [-70.0]})
    weather.to_netcdf(path, engine="scipy")
    return raw_c[:hours]


def write_observations(root, stamps, raw_c, missing):
    # The two original offsets cancel in the full fit, but removing either in a
    # boundary-training block changes the correction and can be verified.
    values = raw_c + 2.0
    values[30] += 4
    values[173] -= 4
    # The biased original at 8 is explicitly excluded from the climate fit.
    # The finite, supplied non-original at 24 cannot become a training label.
    values[8] += 9
    values[24] -= 11
    for role, key in (("observations", "target_series_id"), ("references", "reference_series_id")):
        rows = []
        for i, stamp in enumerate(stamps):
            original = not missing[i] and i != 24
            rows.append({key: TARGET, "timestamp_utc": stamp, "value": None if missing[i] else float(values[i]),
                         "truth_mask": original, "source_present": True, "fit_support": original and i != 8})
        if role == "observations":
            rows.insert(81, {key: TARGET, "timestamp_utc": stamps[80] + timedelta(minutes=30), "value": None,
                             "truth_mask": False, "source_present": True, "fit_support": False})
        schema = pa.schema([(key, pa.string()), ("timestamp_utc", pa.timestamp("ns", tz="UTC")),
                            ("value", pa.float64()), ("truth_mask", pa.bool_()), ("source_present", pa.bool_()),
                            ("fit_support", pa.bool_())])
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), root / f"{role}.parquet")


def prepare_fixture(root, first_day, hours):
    if hours < 192:
        raise ValueError("the example needs at least 192 hourly observations")
    start = datetime.combine(first_day, time.min, tzinfo=UTC)
    stamps = [start + timedelta(hours=i) for i in range(hours)]
    root.mkdir(parents=True, exist_ok=False)
    midnight = utc_text(start)
    times = list(map(utc_text, stamps))
    missing = np.zeros(hours, dtype=bool)
    missing[60:72] = True
    missing[142:160] = True
    raw_c = write_weather(root / "hourly.nc", start, hours)
    write_observations(root, stamps, raw_c, missing)
    write_json(root / "exclusions.json", [{"reference_series_id": TARGET, "timestamp_utc": times[8]}])

    identity = dict(target_series_id=TARGET, dataset="biomet", physical_series_id=TARGET,
                    variable="air_temperature_c", reference_series_id=TARGET, cadence_minutes=60,
                    timestamp_convention="instant", mapping_id=MAPPING, calibration_id=CALIBRATION)
    correction = dict(selected_kind="constant", fit_action="refit", reference_mapping_id=MAPPING)
    recipe = dict(**identity, **correction, aliases=[], donors={"E": "era5-land"},
                  saved_correction={"selected_kind": "constant"}, native_grid={"start_utc": midnight},
                  panels={"C1": ["E"]}, durations_hours=[12, 18],
                  routes={"medium": {"order": ["RF|C1|M"], "origin": ["synthetic-medium-rf"]},
                          "large": {"order": ["RF-B|C1|M|orig"], "origin": ["synthetic-boundary-rf"]}})
    write_json(root / "recipes.json", {"schema": "ecofill.v6_recipes/1", "targets": {TARGET: recipe}})
    return prepare_station(root, latitude=10.0, longitude=-70.0, assets=["hourly.nc"],
                           context_id=f"joint-rf-{first_day.isoformat()}-{hours}h")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path, help="Fresh directory for inputs and product.")
    parser.add_argument("--start", default=date(2024, 1, 1), type=date.fromisoformat, help="UTC date YYYY-MM-DD.")
    parser.add_argument("--hours", default=240, type=int, help="Number of native hourly samples (minimum 192).")
    args = parser.parse_args()
    if args.hours < 192:
        parser.error("--hours must be at least 192")
    config = prepare_fixture(args.inputs, args.start, args.hours)
    print(json.dumps({"config": str(args.inputs / "config.json"), "manifest_sha256": config["climate"]["sha256"]}))


if __name__ == "__main__":
    main()
