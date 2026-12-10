# Docker and Cloud Run

## Build the Linux Images

From the checkout root, use Docker in Linux container mode. The producer uses the base pinned in the [Dockerfile](../docker/Dockerfile) and the Linux/amd64 CPython 3.12 wheels named in [requirements.lock](../docker/requirements.lock). If you already have the base and wheel collection, skip their download and pass the wheel directory to the builder.

```powershell
$base = 'python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016'
docker pull --platform=linux/amd64 $base
New-Item -ItemType Directory -Force docker/wheels | Out-Null
$wheels = (Resolve-Path docker/wheels).Path
$lock = (Resolve-Path docker/requirements.lock).Path
docker run --rm --platform=linux/amd64 --mount "type=bind,src=$wheels,dst=/wheels" --mount "type=bind,src=$lock,dst=/requirements.lock,readonly" $base python -m pip download --only-binary=:all: --require-hashes -r /requirements.lock --dest /wheels
python docker/build.py --v2 --wheelhouse $wheels --tag mia-climate:hourly
if ($LASTEXITCODE -ne 0) { throw 'Hourly image build failed' }
$env:DOCKER_BUILDKIT = '0'
docker build --platform=linux/amd64 --network=none --pull=false --build-arg HOURLY_IMAGE=mia-climate:hourly -t mia-climate:job docker/cloudrun
```

The builder verifies each wheel against its lock entry before installation. To exercise the completed job image with a synthetic transfer above 64 MiB, run:

```powershell
$cloud = (Resolve-Path docker/cloudrun).Path
$case = (Resolve-Path examples/climate).Path
docker run --rm --platform=linux/amd64 --pull=never --network=none --cpus=1 --memory=1g --read-only --tmpfs /tmp:size=650m --mount "type=bind,src=$cloud/offline_large_transfer.py,dst=/app/offline_large_transfer.py,readonly" --mount "type=bind,src=$cloud/offline_pilot.py,dst=/app/offline_pilot.py,readonly" --mount "type=bind,src=$case,dst=/case,readonly" --entrypoint python mia-climate:job /app/offline_large_transfer.py /case
```

## Configure a Job

Push the job image to your registry and pin its digest in the [job definition](../docker/cloudrun/hourly-job.example.yaml). Use a runtime identity with permission to read the input objects and create and read outputs under a fresh version prefix. Use one task and zero automatic retries for a single execution.

| Setting | Value for a staged ecofill v2 job |
| --- | --- |
| `JOB_MODE` | `staged-v2` |
| `BUCKET`, `INPUT_PREFIX` | Private bucket and prefix containing the input manifest. |
| `INPUT_GENERATION`, `INPUT_SHA256` | Decimal object generation and raw-byte digest of `INPUT_PREFIX/manifest.json`, including the `sha256:` prefix on the digest. |
| `OUTPUT_VERSION_PREFIX` | Fresh, disjoint prefix for an immutable exchange. |
| `EXPECTED_CONTEXT_SHA256` | Caller-pinned context digest with the `sha256:` prefix. |
| `EXPECTED_ENGINE_SHA256` | Admitted correction engine digest as 64 lowercase hex characters. |
| `INPUT_LIMIT_MIB`, `OUTPUT_LIMIT_MIB` | Independent positive whole numbers, each defaulting to 64 MiB. Input includes its manifest and archive. Output includes all exchange members and the completion receipt. Readback uses the output limit. |

The input manifest's `files` binds `request.json`, `inputs.json`, `context.json`, and every additional document the request uses. Each entry supplies a prefix-relative `object`, a generation string and a `sha256:` digest. Optional `recipe` and `target_observations` name declared files. `archive` binds the hourly NetCDF by its bucket-relative object name, generation and digest outside both prefixes. The job stages it as `hourly.nc`.

The other job modes are `staged` for preacquired v1 inputs and `pilot` for one authorized CDS retrieval. These use `EXPECTED_SCOPE`. For pilot mode, add the approved CDS endpoint as `CDSAPI_URL` and bind `CDSAPI_KEY` to a numeric Secret Manager version. Size job memory for the inputs, the producer's working memory, the output and its fresh readback.

## Retrieve the Completed Exchange

Read `OUTPUT_VERSION_PREFIX/manifest.json` at the reported generation and check its digest. For each receipt entry, fetch `OUTPUT_VERSION_PREFIX/exchange/<path>` at the specified generation, preserve its relative path and verify its raw SHA-256. Run script 10 `validate-v2` on the reconstructed directory with the scientific manifest digest, context file and engine digest. Repeating the same inputs and output prefix reuses byte-identical objects. A conflict preserves the existing publication.

<!-- This document follows common-doc-guidelines.md.
See github.com/jlevy/practical-prose and review guidelines before editing.
-->
