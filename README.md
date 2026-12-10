# MIA Climate

MIA Climate turns ERA5-Land weather data into daily climate indices and hourly predictors for ecofill. The hourly producer writes two Parquet tables, a scientific manifest and supporting calibration files. It runs locally or as a Cloud Run Job.

## Install and Test

Activate a Python 3.12 environment at the checkout root and run:

```sh
python -m pip install ".[dev,preprocessing,acquisition,parquet]"
python -m pytest -q tests
```

The standalone NDVI tool runs locally. Its separate test command is `python -m pytest -q ndvi/tests`.

## Produce an Hourly Exchange

From the repository root, run the following PowerShell example with a fresh output directory. It uses synthetic NetCDF inputs and verifies the returned manifest in a separate process.

```powershell
$case = 'examples/climate'
$pins = Get-Content "$case/application.pins.json" -Raw | ConvertFrom-Json
$context = Get-Content "$case/application.context.json" -Raw | ConvertFrom-Json
$out = "local_state/application-$([guid]::NewGuid().ToString('N'))"
$result = python scripts/10_prepare_ecofill_predictors.py run-v2 --config "$case/application.request.json" --inputs "$case/application.inputs.json" --output $out --request-sha256 $pins.request_sha256 --context-id $context.id --kind $context.kind --recipe-sha256 $context.recipe_sha256
if ($LASTEXITCODE -ne 0) { throw 'Climate preparation failed' }
$manifest = ($result | ConvertFrom-Json).manifest_sha256
python scripts/10_prepare_ecofill_predictors.py validate-v2 --exchange $out --manifest-sha256 $manifest --context "$case/application.context.json" --engine-sha256 $pins.engine_sha256
```

`predictors.parquet` contains target predictors and `reference_era.parquet` contains aligned reference temperatures. Consumers verify both tables against the manifest. [Exchange contract](contracts/climate_predictors_v2.md) · [Ecofill example](examples/ecofill/README.md) · [Docker and Cloud Run](docs/cloud-run.md)

## Daily Climate Indices

The Marismas Nacionales Nayarit example covers 2000–2024. For a fresh dry run, copy `scripts/`, `lib/`, `configs/rbmn_local.json`, and `data/rbmn.geojson` into an empty working directory at the same relative paths. Then run:

```sh
python scripts/05_run_pipeline.py --config configs/rbmn_local.json --mode dry-run
python scripts/06_validate_outputs.py --pipeline-manifest runs/dev_region/pipeline_manifest.json --output runs/dev_region/validation_report.json --output-root runs/dev_region --mode dry-run
```

The example plans 175 requests and writes its validation report to `runs/dev_region/`. [Data sources and index definitions](data/data_sources.md) · [Storage layout](data/storage_layout.md) · [Live smoke safety record](docs/live-smoke-safety.md)

## Plan Hourly Temperature and Run the V1 Producer

In the daily example's scratch directory, plan hourly temperature and dry-run the two requests for 2000:

```sh
python scripts/01_plan_downloads.py --region-manifest runs/dev_region/region_manifest.json --output hourly/plan.json --start-year 2000 --end-year 2000 --include-hourly-temperature
python scripts/02_download_era5_land.py --download-manifest hourly/plan.json --output hourly/acquisition.json --output-root hourly --mode dry-run --request-id era5_hourly_t2m__2000_H1 --request-id era5_hourly_t2m__2000_H2
```

For a v1 application or evaluation, use the local NetCDF inputs in `configs/ecofill_demo/`. Each run needs a fresh output directory.

```sh
python scripts/10_prepare_ecofill_predictors.py run --config configs/ecofill_demo/application.json --output local_state/v1-application
python scripts/10_prepare_ecofill_predictors.py validate --exchange local_state/v1-application --scope application
python scripts/05_run_pipeline.py --mode ecofill --config configs/ecofill_demo/evaluation.json --output local_state/v1-evaluation
python scripts/10_prepare_ecofill_predictors.py validate --exchange local_state/v1-evaluation --scope evaluation
```

<!-- This document follows common-doc-guidelines.md.
See github.com/jlevy/practical-prose and review guidelines before editing.
-->
