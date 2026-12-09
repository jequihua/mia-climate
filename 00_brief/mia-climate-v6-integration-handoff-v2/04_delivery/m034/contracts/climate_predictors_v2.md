# Climate predictors exchange, version 2

Normative under D090. `contract_v2.json` owns names/types; this document owns
semantics; `conformance_v2.json` contains synthetic vectors;
`era5_math_api_v1.md` fixes the shared correction interface. Record their hashes.
This replaces version 1 for the new integration. Existing v1 records remain
historical. No silent producer/consumer forks.

## Product and coverage

A closed directory contains `manifest.json`, `predictors.parquet`,
`reference_era.parquet`, `station_mapping.json`, `calibration.json` and
`validation.json`. Additional listed support members are allowed. The manifest
binds relative paths, bytes and SHA-256 for every member except itself; the
caller binds its hash. Reject path escape, duplicate members and identity drift.
No directory discovery or mutable `latest` lookup is needed at runtime.

One product represents `application` or `replay`. Context binds reference snapshot,
recipe, requested profiles and permissible exclusions. A full held-out evaluation
service is outside this version. That does not remove artificial-block exclusions
inside boundary-aware application training.

Require the named core columns. Ignore harmless extra columns; never promote
them automatically to predictors. Accept UTC-aware Arrow timestamps in s/ms/us/ns
when they normalize to exact int64 nanoseconds without overflow or rounding.
Reject naive timestamps. Accept floating numeric encodings and normalize to
float64; null represents absence, not NaN/Inf. IDs are nonempty strings, hashes
lowercase SHA-256, byte/fit counts nonnegative integers. Extra metadata is allowed.

`predictors.parquet` keys are `(target_series_id, timestamp_utc)`.
`reference_era.parquet` keys are `(reference_series_id, mapping_id, timestamp_utc)`.
Both are unique. Reference rows contain aligned raw ERA, never fabricated station
truth. Target profiles bind dataset, physical series, variable, reference, cadence,
timestamp convention, mapping and calibration. Different targets at one station
can have different corrections. Never infer identity from column position/name
similarity or station identity alone.

Ecofill supplies requested timestamp grids covering **the complete modeling
history and prediction queries**, including 1h/24h lag lookups and boundary-training
support. Reference profiles declare their native grids and fit/support periods.
Coverage spans are inclusive UTC bounds; counts and actual table keys define
available rows. The producer pads hourly acquisition for these grids and for
the endpoint rule below. An output-gap-only interval is insufficient. Report
coverage and holes per target/reference; do not silently claim complete coverage.

An empty reference table is valid for a raw-only product with no reference.
Missing raw/mapping support is represented explicitly and handled by the frozen
application recipe per target. It does not reject unrelated valid targets.
Missing required fit evidence prevents claiming saved-fit replay for that target;
it does not authorize an invented refit.

Ecofill reads observations and climate separately and joins exact native UTC
keys. Preserve rows, keys, supplied values and masks. Reject many-to-many joins;
never resample or align by row position. Do not convert or correct supplied E twice.

## Alignment and correction

Source is hourly instantaneous ERA5-Land `t2m`, Kelvin. Convert once by subtracting
273.15. Preserve geographic mapping and source hashes; no correlation-selected grid.
Align raw temperature first, then correct at the query timestamp:

- `instant`: exact hourly value or interpolation inside surrounding raw hours.
- `left_mean`: mean of the piecewise-linear curve over `[t,t+cadence)`.
- Preserve v6's support rule `t + native cadence <= last_raw_timestamp`, including
  instant profiles. The producer can satisfy it by downloading endpoint padding.
- Davis temperature is owner-confirmed instantaneous. `left_mean` is v6's recorded
  tower working convention, not a claim that all channel semantics were resolved.

```text
days = elapsed UTC seconds since 2024-01-01T00:00:00Z / 86400
phase = 2*pi*((days modulo 365.2425)/365.2425)
raw:      E = aligned_era_c
constant: E = aligned_era_c + b0
seasonal: E = aligned_era_c + b0 + b1*sin(phase) + b2*cos(phase)
```

Use the shared `ecofill.era5_math/1` source, not a second fitter. Fit only the
caller-selected kind on authenticated permissible reference pairs. Keep selected
and effective kinds separate. Application fallback is constant then raw when
unidentifiable; accepted inner-block downdate fallback is directly raw. No invented
minimum years/days or correction selection belongs in the producer.

Replay applies authenticated saved final application coefficients. New-data
application declares reuse versus refit of the frozen kind and produces a new
version with actual fit period/support. This software slice tests refitting only
on synthetic data; no field refit or accuracy evaluation is admitted.

## Reference support and inner training views

Mia-climate aligns raw ERA on the supplied reference native grids and writes
`reference_era.parquet`. Ecofill pairs those values with authenticated original
reference observations and the exact saved support mask. It builds T from
permissible supplied values, eligible <=3h LIN, then E when the selected panel
permits it. T lags use timestamp lookup, not row shift. Keep origins and LIN parents.

When a boundary-training block hides calibration-reference labels or aliases,
ecofill excludes those rows from correction sufficient statistics before building
that training view, using the same shared helper. Match M029's actual affected
reference rule. This is a local in-memory view; do not launch the producer per
block or change the supplied application product. Compare direct masked refit
and downdate, and perturb withheld values through the complete feature path.

E is an external fitted estimate with a training relationship. It is not observed
target truth or a pointwise target copy. Preserve self-T/alias/pointwise-descendant
protections. Never relabel E observed or delete ancestry to bypass validation.
Other donors, calendar/boundary features, original-only labels, frozen routes,
model execution and delivery half-hours remain ecofill's responsibility.

## Provenance and availability

Manifest file roles occur once and all references resolve to the product or its
hash-bound inputs. Mapping records contain actual grid indices/coordinates,
coordinate-source identity, raw sources, policy and mapped/unavailable reason.
Private coordinates remain in the private product.

Calibration records contain target/reference identities, selected/effective kinds,
coefficients, epoch/period, mode, reference snapshot, support count/period/row digest,
exclusions, fallback reason and saved selection attribution. Raw/unavailable uses
empty coefficients. Nullable reference/support fields are permitted where no fit
exists. `fit_support.member` names a listed support member or is null when the
bound saved evidence fully identifies the support. Do not fabricate metadata.

`correction_engine` binds helper ID and exact source SHA-256. A changed helper
requires compatibility checks and a new product identity; never overwrite v6.

For predictors, `available` requires finite raw and E. Other codes require null E;
raw may be finite for `correction_unavailable`. For reference ERA, `available`
requires finite raw; other codes require null raw. Missing mapping/coverage/raw
must be explicit. `validation.json` has `{id,status,detail}` checks (passed,
warning, failed), target/reference coverage, unavailable counts and limitations.
These are preparation/software checks, not model accuracy metrics.

## Parallel development and joint qualification

Mia-climate develops acquisition/alignment/writing against this contract and the
helper interface. Ecofill develops the helper and consumer against independent
synthetic fixtures. The helper artifact is supplied before joint qualification;
its later availability does not prevent producer I/O development now.

M033 later runs the actual producer, lets it exit, then runs the installed ecofill
image and reads outputs independently. Both components can finish before that
joint test. Fixture agreement alone is not end-to-end qualification or deployment.
