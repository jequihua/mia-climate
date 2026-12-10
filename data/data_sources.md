# Data Sources

## Canonical Case Study Polygon

- Name: `rbmn`
- Location: `data/rbmn.geojson`
- Format: GeoJSON `FeatureCollection`
- Geometry type: single-feature `MultiPolygon`
- CRS: `urn:ogc:def:crs:OGC:1.3:CRS84` in file metadata; treat as longitude/latitude and normalize to `EPSG:4326` in pipeline manifests.
- Feature name: `Marismas Nacionales Nayarit`
- State: `Nayarit`
- Bounding box, west/south/east/north: `[-105.70053541497737, 21.741759030754736, -105.2937762317876, 22.573077683788142]`
- Bounding box, Copernicus area order north/west/south/east: `[22.573077683788142, -105.70053541497737, 21.741759030754736, -105.2937762317876]`
- Use: primary polygon for all local tests, fixtures, dry-run download manifests, and pipeline examples in this package.
- Validation entry point: `scripts/00_validate_region.py` derives the bbox above from this file at runtime and writes a deterministic `region_manifest.json` for the rest of the pipeline. The numbers above are what that script must produce; any drift is a regression.

## ERA5-Land Sources

### Daily Statistics

- Dataset: `derived-era5-land-daily-statistics`
- Variables: `2m_temperature`, `10m_u_component_of_wind`, `10m_v_component_of_wind`
- Derived project variables: `tmax`, `tmin`, `tmean`, `u10m`, `v10m`
- Access method: Copernicus CDS API
- The example defaults to dry-run planning.
- Daily statistics mapping (from `lib/download_plan.py`):
  - `tmax` <- `2m_temperature` `daily_maximum`
  - `tmin` <- `2m_temperature` `daily_minimum`
  - `tmean` <- `2m_temperature` `daily_mean`
  - `u10m` <- `10m_u_component_of_wind` `daily_mean`
  - `v10m` <- `10m_v_component_of_wind` `daily_mean`
- Planned chunking: one request per (project variable, year). For 2000-2024
  this is 5 * 25 = 125 daily-statistics requests. Legacy `time_zone` =
  `utc-07:00` and `frequency` = `6_hourly` are preserved as planned values
  in this example.

### Hourly Precipitation

- Dataset: `reanalysis-era5-land`
- Variable: `total_precipitation`
- Derived project variable: `pr`
- Access method: Copernicus CDS API
- The example defaults to dry-run planning.
- Planned chunking: two semester requests per year (`H1` = months 01-06,
  `H2` = months 07-12). For 2000-2024 this is 25 * 2 = 50 precipitation
  requests. `data_format` = `netcdf`, `download_format` = `unarchived`.

## Daily Standard Product Schema

`scripts/03_preprocess_daily.py` writes one daily NetCDF per
(`project_variable`, `year`) under
`runs/{run_id}/intermediate/daily/{project_variable}/{year}.nc`.

Coordinate normalization (applied in execute mode):

- `valid_time` (CDS naming) renamed to `time`.
- `latitude` / `longitude` renamed to `lat` / `lon`.

Variable normalization:

- The source CDS variable name (e.g. `t2m`, `u10`, `v10`) is renamed to
  the project variable (`tmax`, `tmin`, `tmean`, `u10m`, `v10m`).

Unit conversion:

- `tmax`, `tmin`, `tmean`: Kelvin -> Celsius (`value - 273.15`),
  `units = "degC"`, `preprocessing_offset_kelvin = 273.15` recorded as
  attributes.
- `u10m`, `v10m`: no unit conversion.

Spatial clipping:

- Each `(lat, lon)` cell whose center lies outside the region polygon
  (from `region_manifest.geometry_path`) is set to NaN via
  `shapely.contains_xy` against the polygon union.

## Daily Precipitation

`scripts/03_preprocess_daily.py --precipitation-policy
legacy_utc_minus_7` writes one daily NetCDF per year under
`runs/{run_id}/intermediate/daily/pr/{year}.nc`. H1 (months 01-06) and
H2 (months 07-12) acquisition chunks for the same year are merged into
a single daily product.

Coordinate normalization (applied in execute mode):

- `valid_time` (CDS naming) renamed to `time`.
- `latitude` / `longitude` renamed to `lat` / `lon`.

Variable normalization:

- The source CDS variable (`tp` or `total_precipitation`) is renamed
  to `pr`.

Temporal policy `legacy_utc_minus_7`:

- Time coordinate is shifted by `-7h` (fixed offset, no DST) before
  daily aggregation. This matches the documented intent of the
  legacy `Etc/GMT+7` workflow.

The producer differences consecutive hourly accumulations of `tp` in meters and clamps negative differences to zero at a reset.

Hourly increments in meters are summed per fixed UTC-7 day and multiplied by 1,000 to obtain mm/day. The first hourly increment is unavailable. The same polygon mask applies to both kinds of daily product. Omit the precipitation policy to defer precipitation processing.

## Annual Temperature Indices

`scripts/04_compute_indices.py` writes one annual NetCDF per index
under `runs/{run_id}/derived/indices/{index_id}.nc`. Each NetCDF
contains a single variable named after the index with a `time`
dimension carrying one timestamp per year (annual-end frequency,
xarray `resample(time="YE")`).

Index families implemented:

| Index | Required variable(s) | Formula | Units |
|---|---|---|---|
| `Tmx` | `tmean` | annual max of daily mean | degC |
| `Tmn` | `tmean` | annual min of daily mean | degC |
| `TXx` | `tmax` | annual max of daily max | degC |
| `TNn` | `tmin` | annual min of daily min | degC |
| `DTR` | `tmax`, `tmin` | annual mean of `(tmax - tmin)` | degC |
| `SU` | `tmax` | annual count of days with `tmax > 30 degC` | days |
| `TR` | `tmin` | annual count of days with `tmin > 20 degC` | days |

Each output NetCDF records `units`, `description`, and (for `SU` /
`TR`) `threshold_degc` as attributes.

## Annual Precipitation Indices

`scripts/04_compute_indices.py --index-family precipitation` writes
one annual NetCDF per index under
`runs/{run_id}/derived/indices/{index_id}.nc`. Each NetCDF carries a single variable named
after the index on a `time` dimension with one timestamp per year
(annual-end frequency, xarray `resample(time="YE")`).

Indices implemented:

| Index    | Required | Formula                                          | Units |
|----------|----------|--------------------------------------------------|-------|
| `PRCPTOT`| `pr`     | annual sum of wet-day precipitation (`pr >= 1 mm`) | mm  |
| `RX1day` | `pr`     | annual maximum daily precipitation               | mm    |
| `R95p`   | `pr`     | annual sum of `pr` on days where `pr > RRwn95`   | mm    |
| `CDD`    | `pr`     | annual max consecutive run of dry days (`pr < 1 mm`) | days |
| `CWD`    | `pr`     | annual max consecutive run of wet days (`pr >= 1 mm`) | days |
| `R10mm`  | `pr`     | annual count of days with `pr >= 10 mm`          | days  |
| `R20mm`  | `pr`     | annual count of days with `pr >= 20 mm`          | days  |

Each output NetCDF records `units`, `description`, and the
index-specific thresholds (`wet_day_threshold_mm`, `threshold_mm`)
as attributes. `R95p` additionally records `percentile = 0.95`
and `baseline_period_policy = "period_full_extent"` so the
reference period for `RRwn95` is auditable from the file alone.

<!-- This document follows common-doc-guidelines.md.
See github.com/jlevy/practical-prose and review guidelines before editing.
-->
