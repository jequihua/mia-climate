# M007 Synthetic Climate Exchange

Script 10 emitted these three `ecofill.climate_predictors/2` products from three
synthetic NetCDF assets. Use the root Python 3.12 environment with the climate
`preprocessing` dependencies and the `parquet` extra pinned to PyArrow 26.0.1.

| Product | Target rows | Reference rows | Fit evidence |
| --- | ---: | ---: | --- |
| [Application](application/manifest.json) | 26 | 12 | Constant refit on two permissible pairs, raw application and pinned seasonal coefficients |
| [Replay](replay/manifest.json) | 26 | 12 | Reuses the application's final calibrations, fit-support bytes and frozen mapping |
| [Append](append/manifest.json) | 29 | 13 | Reuses the application's fits and mapping, adds a raw asset and one requested time |

Each product includes both Parquet tables, its mapping and calibration records,
fit-support members and a coverage report. The fixture exercises the five M034
correction vectors and runs the five alignment cases through both tables using
the prescribed hourly input. The final alignment row reports
`outside_raw_coverage`. A separate target shows finite raw Celsius with
unavailable E. The append preserves the earlier products and raw inputs.
[Caller pins and expected values](caller_pins.json),
[fresh-process validation receipt](validation_receipt.json)

## Verify the Delivered Products

Run the release verifier in the [M007 producer checkout](https://github.com/jequihua/mia-climate-dev/tree/7da2698b29d6e1198503342104baca6019266ddd). It checks the original producer source hashes. For a newer producer, use script 10 `validate-v2` with the archived manifest hash, context and engine pin for each example.

The verifier starts a separate `validate-v2`
process for each product with the recorded caller pins. It also checks the
requested keys and values in both Parquet tables, the archived inputs, and
the raw source digests of the producer, helper and four contract files.

```powershell
.venv/Scripts/python.exe -B 04_delivery/m007/verify_example.py --example 04_delivery/m007
```

## Reproduce the Products

Run from the M007 producer repository root in PowerShell. This copies the named inputs and
configs into a fresh scratch directory. Replay and append use the calibration,
support and mapping produced by the first invocation. Each invocation exits
before the next one opens its output.

```powershell
$source = '04_delivery/m007'
$work = Join-Path (Get-Location) (Join-Path 'local_state' ('m007-' + [guid]::NewGuid().ToString('N')))
New-Item -ItemType Directory -Path $work | Out-Null
Copy-Item -LiteralPath "$source/inputs" -Destination $work -Recurse
$pins = Get-Content -LiteralPath "$source/caller_pins.json" -Raw | ConvertFrom-Json
Copy-Item -LiteralPath "$source/caller_pins.json" -Destination $work
foreach ($name in 'application', 'replay', 'append') {
    foreach ($role in 'request', 'inputs', 'context') {
        Copy-Item -LiteralPath "$source/$name.$role.json" -Destination $work
    }
    $job = $pins.products.$name
    $ctx = $job.context
    & '.venv/Scripts/python.exe' -B '07_app/climate/scripts/10_prepare_ecofill_predictors.py' run-v2 `
        --config "$work/$name.request.json" --inputs "$work/$name.inputs.json" --output "$work/$name" `
        --request-sha256 $job.request_sha256 --context-id $ctx.id --kind $ctx.kind --recipe-sha256 $ctx.recipe_sha256
    if ($LASTEXITCODE -ne 0) { throw "Script 10 failed for $name" }
}
& '.venv/Scripts/python.exe' -B "$source/verify_example.py" --example $work
if ($LASTEXITCODE -ne 0) { throw 'Readback failed' }
```

The recorded producer digest hashes the compact, sorted JSON inventory of
producer source files and their raw SHA-256 values. The helper has its own
raw SHA-256 pin. The hand-back records the accepted Git revision.
[M007 run report](https://github.com/jequihua/mia-climate-dev/blob/5a2f3f270d73513de7c9179f8ec3d5c2b1d73e9f/05_governance/reviews/m007/M007_run_report.md)

<!-- This document follows common-doc-guidelines.md.
See github.com/jlevy/practical-prose and review guidelines before editing.
-->
