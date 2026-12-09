# MIA Climate

MIA Climate turns regional ERA5-Land data into daily climate indices and hourly temperature predictors. The hourly producer writes `predictors.parquet`, `reference_era.parquet`, a manifest and supporting files in the `ecofill.climate_predictors/2` format. It can run locally or as a Google Cloud Run Job. Ecofill can read the validated exchange in a separate process.

## Install and test

Activate a Python 3.12 virtual environment at the repository root. Run the full climate suite from the product directory so relative paths resolve to its reference manifests.

```sh
python -m pip install ".[dev,preprocessing,acquisition,parquet]"
cd 07_app/climate
python -m pytest -p no:cacheprovider -q tests
cd ../..
```

The standalone NDVI tool has a separate local suite.

```sh
python -m pytest -p no:cacheprovider -q 07_app/climate/ndvi/tests
```

## Run the producer

The root `scripts/`, `lib/` and sample configuration paths support existing commands. The Docker build and cross-package tests use the same producer under `07_app/climate/`. The [climate guide](07_app/climate/README.md) includes the daily dry run and the hourly CLI.

This PowerShell example produces a fresh application exchange from the supplied synthetic data and reopens it using the caller's context and correction engine pins. Choose a new output directory for each run.

```powershell
$example = '04_delivery/m007'
$pins = Get-Content "$example/caller_pins.json" -Raw | ConvertFrom-Json
$job = $pins.products.application
$out = "local_state/application-$([guid]::NewGuid().ToString('N'))"
New-Item -ItemType Directory -Force local_state | Out-Null
$result = python scripts/10_prepare_ecofill_predictors.py run-v2 `
    --config "$example/application.request.json" --inputs "$example/application.inputs.json" `
    --output $out --request-sha256 $job.request_sha256 --context-id $job.context.id `
    --kind application --recipe-sha256 $job.context.recipe_sha256
if ($LASTEXITCODE -ne 0) { throw 'Climate preparation failed' }
$manifest = ($result | ConvertFrom-Json).manifest_sha256
python scripts/10_prepare_ecofill_predictors.py validate-v2 --exchange $out `
    --manifest-sha256 $manifest --context "$example/application.context.json" `
    --engine-sha256 $pins.engine.source_sha256
```

Each example has its own request and context. Follow the [v2 examples](04_delivery/m007/README.md) to generate a fresh exchange, or use the [ecofill integration guide](04_delivery/ecofill_compatibility.md) to prepare matching observations and recipes.

## Run on Google Cloud

Build the Linux/AMD64 producer and job images, select `JOB_MODE=staged-v2`, and supply the bucket, pinned input manifest, expected context and engine digests, and a fresh output prefix. The job publishes the two Parquet files and their scientific manifest under `exchange/`. It publishes the completion receipt at the output prefix after verifying the members. Consumers use the receipt's object generations and hashes to recover the completed exchange. [Docker build](09_ops/container.md) · [Cloud Run configuration and readback](09_ops/cloud_run.md)

<!-- This document follows common-doc-guidelines.md.
See github.com/jlevy/practical-prose and review guidelines before editing.
-->
