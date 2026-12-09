# Running mia-climate With Ecofill Offline

The climate writer reads local hourly ERA5-Land temperatures, a frozen ecofill recipe and station observations. It publishes a fresh two-table climate exchange and an ecofill application config. The installed ecofill CLI uses those exact files for its random-forest (RF) run. The two processes share files and hashes. The output includes the original observations, a filled-value column and a ledger identifying how each gap was filled.

## Run the Example

From the development repository root, use the project's Python 3.12 environment and Docker Desktop in Linux container mode. Load the supplied image once if it is absent.

```powershell
docker load --input 00_brief/ecofill-m035-33e8cf19fddd-linux-amd64.tar
.venv/Scripts/python.exe 04_delivery/joint_rf/run.py --example local_state/rf-example
```

Choose a new directory each time. The command generates station observations and hourly Kelvin input, runs the climate writer, and invokes `ecofill validate`, `plan` and `run` in separate Linux/amd64 containers with networking disabled. It mounts the inputs read-only and writes into a separate output directory. A fresh Python process reopens the example's Parquets, compares original values and UTC keys, and checks RF predictions against the fill ledger and climate features.

Open `output/joint-smoke/filled.parquet` for the values, `output/joint-smoke/ledger.parquet` for per-fill provenance and `output/joint_receipt.json` for the image, input, product and output identities. A partial application returns exit code 2 and preserves its results for inspection.

## Use New Data

For one hourly temperature station using itself as its reference and corrected ERA temperature (E) as its RF predictor, put the frozen recipe, target and reference Parquets, fit exclusions JSON, and hourly NetCDF in a fresh directory. Include the hourly samples needed to bracket the last requested UTC instant. The station command derives the UTC grids and input hashes from the supplied data. Use the actual station coordinates in place of the sample values below.

```powershell
.venv/Scripts/python.exe 04_delivery/joint_rf/prepare_station.py --inputs local_state/field-inputs --latitude 10.0 --longitude -70.0 --asset hourly.nc
.venv/Scripts/python.exe 04_delivery/joint_rf/run.py --inputs local_state/field-inputs --output local_state/field-results
```

The result is `local_state/field-results/application/filled.parquet`. Repeat `--asset` for additional hourly files. Use the frozen recipe with new observation files and a new output directory when data arrive. For multiple targets, other mappings or lagged predictors, supply the modeling history, UTC keys and asset bindings through an explicit v2 application request.

### Prepare an explicit request

Put the following files in a fresh input directory. Paths in the local asset bindings are relative to the bindings file.

| File | What to provide |
| --- | --- |
| `recipes.json` | Ecofill's frozen `ecofill.v6_recipes/1` file with the actual target identities, correction selection, RF panel and routes. |
| `observations.parquet` | Target series IDs, UTC Arrow timestamps, numeric station values and boolean `source_present`, `truth_mask` and `fit_support` columns. Use nulls for missing values. |
| Reference observations | The corresponding reference Parquet with `reference_series_id` or `target_series_id`, UTC, Celsius values and the same three masks. Name the file in `inputs.json` under `observations`. A self-reference can use the target observations when both roles share the native grid. |
| `request.json` | `ecofill.climate_request/2` with an application context, full recipe and reference file hashes, exclusions digest, target and reference profiles, and the UTC keys needed for modeling, queries and lags. For fitted self-reference E, include the original target Parquet SHA-256 in `source_identities` with role `target_observations`. |
| `inputs.json` and its files | Region, station, coordinates, hourly NetCDF paths and SHA-256 digests, reference snapshot path and fit exclusions. Each hourly source carries the raw temperature, times and spatial axes used to compute E. |

```powershell
.venv/Scripts/python.exe 04_delivery/joint_rf/prepare_application.py --inputs local_state/field-inputs
.venv/Scripts/python.exe 04_delivery/joint_rf/run.py --inputs local_state/field-inputs --output local_state/field-results
```

Preparation writes `climate/manifest.json` and `config.json` in the bundle. You can supply an independent request hash with `--request-sha256`. The new receipt identifies that run's inputs and model outputs.

For a temperature series fitted against itself or its alias, use the same sampling interval, UTC grid phase and timestamp convention for the target and its reference. For example, an instantaneous hourly measurement at 12:00 UTC must be paired with the instantaneous weather estimate at 12:00 UTC. An hour beginning at 12:00 has a different mean temperature. The explicit writer checks this before fitting.

## Reader and Scope

The verified ecofill build is `33e8cf19fdddb194c8066f8b2999f0726e46fdc2`. The runner checks its Linux/amd64 manifest, `sha256:1167cf1c4e06a8fea07f667bbc52be3445ab09ced42266ff72fea46679c5a897`, and runs the pinned image by digest. The reference correction engine is shared by the climate writer and reader. The ecofill maintainers separately reported seven reader tests and an RF component test with 217 rows. The joint example has its own inputs and readback.

The historical M007 delivery records the climate-only input format and its accepted producer revision. Its source-attested reproduction instructions apply at that revision. The offline joint workflow measures the actual producer and consumer used for each new application. [Historical M007 release](https://github.com/jequihua/mia-climate-dev/tree/7da2698b29d6e1198503342104baca6019266ddd/04_delivery/m007)

## Measured Joint Results

| Synthetic start (UTC) | Native hours | Ordinary RF fills | Boundary RF fills | Half-hour fills | Mean absolute error on 30 withheld hourly values |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2024-01-01 | 240 | 12 | 18 | 1 | 0.145 °C |
| 2024-01-01 with another day | 264 | 12 | 18 | 1 | 0.149 °C |
| 2025-03-01 | 192 | 12 | 18 | 1 | 0.214 °C |

All three runs completed with zero unfilled queries. The 264-hour run used the same frozen recipe as the 240-hour run. Its target and reference files preserved the earlier rows and added 24 each. It produced a new climate manifest, and the original manifest still matched its hash.

Independent readback matched the UTC keys, preserved every supplied observation and found the recorded RF prediction for each native fill. It checked the corrected temperature against raw Kelvin and the permitted reference observations and reproduced each boundary refit. The known synthetic temperatures at the gaps were used only to score the outputs. Field accuracy requires observations from the intended stations.

The reader also rejected self-temperature as a predictor, a direct derivative of the target as a predictor, an impermissible hidden training label, the wrong context and a changed manifest hash. The receipt includes the three climate manifest hashes, the producer source identity, the reader build, file hashes, CLI statuses and per-run readback. [Joint qualification receipt](joint_rf/qualification.json)

<!-- This document follows common-doc-guidelines.md.
See github.com/jlevy/practical-prose and review guidelines before editing.
-->
