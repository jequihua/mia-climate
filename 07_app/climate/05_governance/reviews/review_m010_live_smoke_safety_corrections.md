# Repo Review -- M010 Live Smoke Safety Corrections

## 1. Current State Summary

The corrective pass fixes both P0 execute-safety findings from
`05_governance/reviews/review_milestone_010.md`.

Direct library execution now requires the exact live confirmation
token before any runner can be selected or invoked. The guard is in
`lib/live_smoke.py:622`, before `runner = step_runner or
_default_step_runner` at `lib/live_smoke.py:633`. This closes the
library-bypass path that existed when only the CLI enforced
`--confirm-live`.

Canonical `runs/dev_region` is now rejected by resolved-path
comparison, not just string equality. The helper
`_resolves_to_canonical_dev_root()` is defined at
`lib/live_smoke.py:308`, used by the preflight scratch-root check at
`lib/live_smoke.py:336`, used again by library execute at
`lib/live_smoke.py:627`, and called by the CLI execute guard at
`scripts/07_run_live_smoke.py:153`.

Verification reproduced cleanly:

- `python -m pytest` collected 279 tests and passed all 279, with
  two existing NumPy all-NaN warnings from precipitation-index tests.
- Canonical preflight exited 0 and rewrote
  `runs/dev_region/live_smoke_plan.json` byte-identically.
- Before/after SHA-256 snapshots for every
  `runs/dev_region/*.json` file matched exactly.
- `import lib.live_smoke` did not eagerly import `cdsapi`, `xarray`,
  `numpy`, or `dask`.
- No `.nc` / `.nc4` files and no `raw/`, `intermediate/`, or
  `derived/` directories were present under `runs/dev_region/`.

This corrective pass is closeable.

## 2. What Was Done Well

The most important fix is correctly placed. In `lib/live_smoke.py`,
the confirmation token check at lines 622-626 happens before runner
selection at line 633. That means both a real default runner and an
injected fake runner are unreachable without explicit confirmation.

The canonical-root fix is centralized enough for this slice. The
resolved-path helper at `lib/live_smoke.py:308-325` is shared by
preflight, library execute, and CLI execute. The CLI keeps a simple
relative string check at `scripts/07_run_live_smoke.py:149-153` as
defense in depth, but the actual absolute-path bypass is closed by
the shared helper.

The regression tests prove side-effect refusal, not only exception
raising. `tests/test_live_smoke.py:334-349` checks missing
confirmation and asserts the fake runner was never called. The wrong
token case does the same at `tests/test_live_smoke.py:352-365`.
Absolute canonical output-root rejection is tested at the library
execute layer in `tests/test_live_smoke.py:368-384`, at preflight in
`tests/test_live_smoke.py:387-399`, and at the CLI in
`tests/test_live_smoke.py:503-521`.

The existing execute fake-runner tests were updated rather than
weakened. `tests/test_live_smoke.py:286-294` and
`tests/test_live_smoke.py:316-323` now pass
`confirm_live=CONFIRMATION_TOKEN`, preserving the old fake-runner
contract behind the new live-safety gate.

The config-vs-code safety pin is useful. `tests/test_live_smoke.py:407-418`
asserts that `configs/rbmn_local.json:77-84` agrees with the code
constants for confirmation token, allowed request IDs, allowed
indices, and default request ID.

Governance is honest. `05_governance/review_log.md:3-100` records
the corrective pass as submitted for independent review and explicitly
says no project-owner closure is claimed.

## 3. Problems / Risks

### Confirmed issues

None found.

The two P0s are fixed, tests pass, direct behavior probes pass, import
safety passes, no live execution was run, and all committed reference
JSON manifests under `runs/dev_region/` stayed byte-identical.

### Design risks

The execute boundary now has three visible refusal layers: CLI
confirmation, CLI scratch-root check, and library checks. That is
intentional defense in depth for a live-CDS boundary. The important
canonical-root logic is shared through
`_resolves_to_canonical_dev_root()`, so this does not create a P1
drift risk.

The confirmation token remains duplicated in config and code, but the
new test at `tests/test_live_smoke.py:407-418` pins exact agreement.
That is sufficient for this corrective pass.

### Technical debt

The broader project still carries the digit-prefixed script pattern
and the script-loading/testing complexity that comes with it. This
corrective pass did not need to address that.

## 4. Alignment with Framework

Scope discipline was respected. The pass targets M010 live-smoke
safety only: no live CDS call, no NetCDF output, no Docker or cloud
work, no science changes, and no changes to the M001-M009 manifest
schemas.

Safe-by-default behavior is now stronger than the original M010 pass:
the library boundary itself refuses execute mode without the exact
confirmation token and refuses resolved canonical dev roots.

Prompt rules are respected. The paired prompts exist at
`prompts/for_coding_agent/015_m010_live_smoke_safety_corrections.md`
and
`prompts/for_review_agent/015_review_m010_live_smoke_safety_corrections.md`;
their line counts are 112 and 146, respectively, both under the
400-line ceiling.

## 5. What Should Change Now

- **P0**: None.
- **P1**: None before closing this corrective pass.
- **P2**: Consider consolidating the config/code safety constants in a
  later cleanup if the live-smoke surface grows beyond one request.
  The current exact-match test is enough for M010.
- **P3**: Keep the digit-prefixed script naming debt on the general
  backlog; it is not blocking the live smoke gate.

## 6. Recommended Next Step

Close the M010 safety corrective pass.

The exact human live-smoke preconditions remain:

- CDS credentials are available outside the repo, either in
  `~/.cdsapirc` or through `CDSAPI_URL` / `CDSAPI_KEY`.
- Use only the default request id:
  `era5_daily_stats__tmax__2000`.
- Use scratch output root `runs/live_smoke_tmax_2000`, not
  `runs/dev_region` in relative or absolute form.
- Pass exact confirmation token `I_UNDERSTAND_THIS_USES_CDS`.
- Inspect the live report, raw target, preprocessing manifest, index
  manifest, and product validation records before scaling up.

Suggested owner-run command after credentials are ready:

```powershell
.\.venv\Scripts\python.exe scripts\07_run_live_smoke.py `
    --config configs/rbmn_local.json `
    --mode execute `
    --output runs/live_smoke_tmax_2000/live_smoke_report.json `
    --output-root runs/live_smoke_tmax_2000 `
    --confirm-live I_UNDERSTAND_THIS_USES_CDS
```

## 7. Optional Code Changes

None for this corrective pass. No live run, Docker, cloud, or new
science should be added here.
