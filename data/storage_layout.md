# Storage Layout

The included Marismas Nacionales Nayarit polygon is [rbmn.geojson](rbmn.geojson). Each daily run names its polygon and output paths in its configuration. The included reference run is `runs/dev_region/`.

| Path below a run directory | Contents |
| --- | --- |
| `region_manifest.json`, `download_manifest.json` | Region bounds, geometry digest and planned requests. |
| `acquisition_manifest*.json`, `raw/` | Request results and downloaded NetCDF assets. |
| `preprocessing_manifest*.json`, `intermediate/daily/<variable>/<year>.nc` | Daily temperature, wind and precipitation products. |
| `index_manifest*.json`, `derived/indices/<index>.nc` | Annual indices and their provenance. |
| `pipeline_manifest.json`, `validation_report.json` | Stage outcomes, bound output hashes and validation results. |

Dry runs write manifests. Live smoke execution uses a separate scratch directory. The reference run includes small dry-run records for offline comparison. [Data and index definitions](data_sources.md) · [Live smoke safety record](../docs/live-smoke-safety.md)

An hourly ecofill exchange occupies its own output directory with two Parquet tables, calibration, mapping and a scientific manifest. On GCS, the job writes a separate completion receipt after checking the stored exchange. [Cloud Run publication and retrieval](../docs/cloud-run.md)

<!-- This document follows common-doc-guidelines.md.
See github.com/jlevy/practical-prose and review guidelines before editing.
-->
