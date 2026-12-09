# Shared ERA5 correction helper, API 1

One canonical source module: `ecofill.era5_math`, engine ID
`ecofill.era5_math/1`. Ecofill supplies the implemented source and its SHA-256.
Mia-climate may import a compatible installed copy or vendor the identical file
as `lib/ecofill_era5_math.py`. Both record the exact engine source hash. No second
implementation of the fitter is required. Development may use these signatures
and the shared vectors before the source artifact is ready.

The module is pure NumPy, Python >=3.10, without package-relative imports, I/O,
pandas or model dependencies. UTC timestamps are one-dimensional int64 Unix
nanoseconds. Values are float64-compatible arrays of equal length. Masks are
explicit boolean arrays of that length; true exclusion means unavailable.

```python
design(times, kind)                         # ndarray: rows x 1 or 3
stats(times, residual, kind)                 # (xtx, xty, n)
solve(xtx, xty, n, kind)                     # coefficient ndarray or None
downdate(full, times, residual, kind)        # coefficient ndarray or None
fit_correction(times, era, truth_values, kind, *, truth_mask, exclusion_mask)
apply_correction(times, era, correction)    # new float64 array
```

`design`, `stats`, `solve`, `downdate` and `apply_correction` preserve the
numerical behavior of the accepted M029 `logic29.py` functions. `fit_correction`
selects `truth_mask & ~exclusion_mask & finite(era) & finite(truth_values)` before
forming sufficient statistics. It returns `{kind, coef, n}` or `None` when the
requested fitted kind is unidentifiable. `raw` returns empty coefficients and
the eligible count. It does not choose a correction kind or silently fallback.
Callers report the selected/effective kind and apply the declared fallback:
application seasonal -> constant -> raw; accepted inner-block downdate -> raw.
Raw application and the historical `None` application case copy raw values.

`stats` and `downdate` are numerical primitives over already permissible rows;
they do not infer truth. The owning caller must exclude labels before calling
them. The production boundary-training test must perturb hidden labels and
exercise that caller, not only test the arithmetic helper.

Epoch: 2024-01-01 UTC. Annual period: 365.2425 days. Coefficient order:
intercept, annual sine, annual cosine. Use float64 and the accepted rank
tolerance `1e-9 * max(1, max(abs(xtx)))`, with condition ceiling `1e10`.
These are numerical identifiability checks, not a minimum-days rule.

The consumer may cache sufficient statistics and downdate exact eligible rows;
no fit state needs a separate wire format. The supplied reference ERA, authenticated
reference observations, truth/exclusion masks and saved fit support provide the
inputs. Compare downdates with direct masked fits, including rank failure.
Additional private helpers and caching are coder choices; these public signatures
and numerical semantics let the producer and consumer develop independently.
