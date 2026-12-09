# MIA Climate

The numbered scripts plan regional ERA5-Land requests, prepare daily weather
fields, compute annual climate indices and validate the run. The supplied
Marismas Nacionales Nayarit example covers 2000–2024 and runs offline. Its
configuration names the polygon, date range and output files. [Daily configuration](configs/rbmn_local.json)

## Install and Test

From a clean copy of the product directory, activate a Python 3.12 virtual
environment and run the following commands on Windows or Linux.

```sh
python -m pip install ".[dev,preprocessing,acquisition,parquet]"
python -m pytest -p no:cacheprovider -q tests
```

The suite exercises the daily and hourly planners, acquisition using a fake
client, daily preprocessing, temperature and precipitation indices, and the
live-smoke preflight and audit. The file test writes and reads a synthetic
NetCDF grid and a UTC timestamped Parquet observation. [File regression](tests/test_file_toolchain.py)

## Run the Daily Example

Create an empty scratch directory. Copy `scripts/`, `lib/`,
`configs/rbmn_local.json` and `01_data/case_studies/rbmn.geojson` into it,
keeping their relative paths. From that directory, use the same environment
to run the eight stages and validate the resulting manifests.

```sh
python scripts/05_run_pipeline.py --config configs/rbmn_local.json --mode dry-run
python scripts/06_validate_outputs.py --pipeline-manifest runs/dev_region/pipeline_manifest.json --output runs/dev_region/validation_report.json --output-root runs/dev_region --mode dry-run
```

For this example the planner generates 175 requests. The validation report
records 15 passes and skips the two NetCDF product checks because dry-run
mode produces manifests only. Each pipeline step records the hash of its
output file. The annual SU and TR indices count days strictly above 30 °C
Tmax and 20 °C Tmin, respectively.

## Plan Hourly Temperature

In the same scratch directory, append both half-year temperature requests to
the default 2000 plan and select them by ID for an acquisition dry-run.

```sh
python scripts/01_plan_downloads.py --region-manifest runs/dev_region/region_manifest.json --output hourly/plan.json --start-year 2000 --end-year 2000 --include-hourly-temperature
python scripts/02_download_era5_land.py --download-manifest hourly/plan.json --output hourly/acquisition.json --output-root hourly --mode dry-run --request-id era5_hourly_t2m__2000_H1 --request-id era5_hourly_t2m__2000_H2
```

The plan contains nine requests. The acquisition receipt records two planned
requests and zero downloads.

## Prepare Hourly Ecofill Predictors

Copy `configs/ecofill_demo/` into the scratch copy alongside `scripts/` and
`lib/`, keeping the directory layout. The two configurations plan the same
temperature requests and read local NetCDF bytes pinned by request ID and
SHA-256. The application fits a constant correction on the supplied reference
observations. The evaluation excludes the thermometer reading at 02:00 UTC
on 2 January 2025 before fitting the correction, completing the reference,
or constructing lags. [Application configuration](configs/ecofill_demo/application.json)
and [evaluation configuration](configs/ecofill_demo/evaluation.json)

```sh
python scripts/10_prepare_ecofill_predictors.py run --config configs/ecofill_demo/application.json --output hourly/application
python scripts/10_prepare_ecofill_predictors.py validate --exchange hourly/application --scope application
python scripts/05_run_pipeline.py --mode ecofill --config configs/ecofill_demo/evaluation.json --output hourly/evaluation
python scripts/10_prepare_ecofill_predictors.py validate --exchange hourly/evaluation --scope evaluation
```

Choose a new output directory for each run. Both commands operate offline.
The synthetic file ends at 21:00 UTC, so the requested 22:00 and 23:00 raw
temperatures remain null. The command prints the version, scope and count of
unavailable query rows. The manifest records observed coverage and acquisition
limitations. Use `validate --version` with the recorded `version_id` to pin
a specific exchange. For an evaluation block, `--exclusions` accepts a JSON
object mapping each target ID to its expected `exclusions_id`.

To append an application period, supply the new dates, query times and
hash-bound raw inputs in the configuration. Place the config in a directory
that contains the prior exchange and the new inputs. Set `prior_exchange.path`
to the relative directory of that exchange and `prior_exchange.version_id`
to its recorded version. Replace each target's `fit` with `saved_calibration_id`
from its entry in the earlier manifest. Run into a fresh output directory.
The new version contains the new query rows and reuses the earlier raw assets,
frozen station map and fitted correction.
Omit an entry from `assets` when the pinned region's earlier requests cover
its dates. For example, a January 30–31 archive can supply January 31 lag
values for a February 1 append. The runner checks the archived file against
its original calendar and reports coverage on the new request's grid. Supply
a later response and its hash to add newly available hours. The runner checks
overlaps and retains each response used.

## Ecofill V2 Offline Example

Script 10 `run-v2` prepares the two-table exchange from an admitted request and
explicit local hourly assets. `validate-v2` reopens a completed folder against
caller-owned manifest, context and engine pins. The example includes the
application, replay and append products, the input configurations, and the
fresh-process readback. [M007 synthetic climate exchange](../../04_delivery/m007/README.md)

## Reference Files

The 8 December 2026 working-tree snapshot has manifest SHA-256
`376721733a0029b5fee26507ef10f52a1595cd841e4e0f24316e796ed10c5bb5`.
The imported baseline retains 316 climate behavior cases, including 13 hourly
cases. The original safety review is a prerequisite for the audit CLI.
[M010 safety review](05_governance/reviews/review_m010_live_smoke_safety_corrections.md)

The reference manifests under `runs/dev_region/` retain their supplied
bytes. The planner writes UTF-8 with CRLF on both platforms to reproduce
the 2000–2024 plan SHA-256
`7615b1db3115ff18ab3c6629caae7e9dd575073afffaa761f6042de0aabe1d78`.
Acquisition and preprocessing also accept existing LF plans and record
their actual byte hashes.

<!-- This document follows common-doc-guidelines.md.
See github.com/jlevy/practical-prose and review guidelines before editing.
-->
