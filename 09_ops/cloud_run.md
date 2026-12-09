# Run One Hourly Climate Job

The [job example](../06_infra/cloudrun/hourly-job.example.yaml) consumes a pinned input manifest and publishes one immutable exchange in a private bucket. Its [transfer driver](../06_infra/cloudrun/transfer.py) stages files, invokes the accepted hourly CLI, validates the exchange, publishes its members and validates a fresh download. Select the hourly input with `JOB_MODE`.

- **`staged` (default)** uses the config's pinned hourly files.
- **`staged-v2`** uses a caller-pinned ecofill v2 request and one generation-pinned NetCDF archive object. It publishes the two-table exchange and its completion receipt.
- **`pilot`** retrieves one ERA5-Land temperature response. Supply one region, its manifest and geometry, and an empty `assets` object in the region config. Omit the response from the input manifest. Choose an already available UTC day and plan all query, fit and lag support within that day. For example, use hourly instant alignment, zero lag, no exterior hour and a panel that needs no lag. The driver checks the scope, region count and planned calendar before opening the CDS client. It binds the qualified response to the exchange config by raw SHA-256. A partial response or retrieval failure stops publication.

## Reproduce the Offline Checks

From the checkout root, rebuild the [hourly image](container.md) with the cached Linux/AMD64 base and 23 retained, hash-locked wheels. Build the job layer from that local image ID.

```powershell
.\.venv\Scripts\python.exe -B 06_infra/container/build.py
$hourlyImage = docker image inspect mia-climate-hourly:m006 --format '{{.Id}}'
$env:DOCKER_BUILDKIT = '0'
docker build --platform=linux/amd64 --network=none --pull=false --build-arg "HOURLY_IMAGE=$hourlyImage" -t mia-climate-hourly-job:m006 06_infra/cloudrun
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q 07_app/climate/tests/test_cloud_transfer.py
$jobImage = docker image inspect mia-climate-hourly-job:m006 --format '{{.Id}}'
$check = (Resolve-Path 06_infra/cloudrun/offline_pilot.py).Path
$demo = (Resolve-Path 07_app/climate/configs/ecofill_demo).Path
docker run --rm --platform=linux/amd64 --pull=never --network=none --read-only --tmpfs /tmp:size=256m --mount "type=bind,src=$check,dst=/app/offline_pilot.py,readonly" --mount "type=bind,src=$demo,dst=/demo,readonly" --entrypoint python $jobImage /app/offline_pilot.py /demo
```

The offline pilot check calls the job entry point with a fake CDS client and store. It checks the request payload, the published raw bytes and their SHA-256, and the 24 hours from 00:00 through 23:00 UTC on 2 January 2025 in a fresh pinned read. The focused tests also reject a second region, a second monthly request and a second day before retrieval. They exercise acquisition failure, interrupted publication, incomplete reads, retry, duplicate submission and preservation of conflicting objects.

### Test larger transfers in the v2 image

From the development checkout, point `$jobImage` at the rebuilt v2 job image. This check uses local synthetic inputs and substitutes an in-memory endpoint for GCS. It tests the two default rejections and a successful run with 256 MiB input and 128 MiB output. It verifies the returned saved-fit CSV bytes and reads both Parquet tables. The command uses the pilot's one CPU and 1 GiB memory. Larger transfers need room for input staging, local output, readback and the producer's working memory.

```powershell
$check = (Resolve-Path 06_infra/cloudrun/offline_large_transfer.py).Path
$store = (Resolve-Path 06_infra/cloudrun/offline_pilot.py).Path
$case = (Resolve-Path 04_delivery/m007).Path
docker run --rm --platform=linux/amd64 --pull=never --network=none --cpus=1 --memory=1g --read-only --tmpfs /tmp:size=650m --mount "type=bind,src=$check,dst=/app/offline_large_transfer.py,readonly" --mount "type=bind,src=$store,dst=/app/offline_pilot.py,readonly" --mount "type=bind,src=$case,dst=/case,readonly" --entrypoint python $jobImage /app/offline_large_transfer.py /case
```

## Prepare One Execution

1. Select the authorized project, region, private bucket, Artifact Registry repository and retention date. Record the approved budget and the previous completed manifest for rollback. Supply the image's **registry manifest digest** in the job example when a separately authorized operator publishes the job image.
2. Set the execution service account in `serviceAccountName`. Grant it `storage.objects.get` on the named input prefix and `storage.objects.create` and `storage.objects.get` on the version prefix. Use managed folders or prefix-scoped IAM conditions. Keep output keys immutable for their retention period. For an authorized acquisition, select `JOB_MODE=pilot`, set `CDSAPI_URL` to the approved CDS endpoint and bind `CDSAPI_KEY` to the numeric version of the named secret. The packaged CDS client has a 900-second retrieval deadline. Keep deployment, service-account impersonation, registry publication and job invocation permissions with their respective operators.
3. Place each approved input under `INPUT_PREFIX`. Write `INPUT_PREFIX/manifest.json` with a `config` field naming a staged file and a `files` object keyed by scratch-relative filename. Each binding names a source object **relative to the prefix**, its decimal generation as a string and its raw-byte SHA-256 with the `sha256:` prefix. Include all files the config references. For the [synthetic example](../07_app/climate/configs/ecofill_demo/application.json) these are the application config, region manifest, geometry and hourly NetCDF. For example, the entry for one config has this form:

   ```json
   {"object":"sources/application.json","generation":"123456789","sha256":"sha256:REPLACE_WITH_64_HEX_DIGITS"}
   ```

4. Pin the input manifest itself with `INPUT_GENERATION` and `INPUT_SHA256`. Select the expected scope and a disjoint `OUTPUT_VERSION_PREFIX`, such as `versions/operator-selected-v1`. Record these pins with the image digest. Set `INPUT_LIMIT_MIB` and `OUTPUT_LIMIT_MIB` independently to positive whole numbers of MiB (1,048,576 bytes). Each defaults to 64. The input total includes the pinned manifest and all staged objects. The output total includes the exchange and its completion receipt. Readback uses the output limit. The job requests one task, parallelism one, one vCPU, 2 GiB memory, a 1,800-second timeout and zero automatic retries.
5. For a separately authorized live run, replace the example's placeholders in a private operator copy. Install the definition with `gcloud run jobs replace JOB.yaml --project PROJECT --region REGION`. Start it once with `gcloud run jobs execute hourly-climate --project PROJECT --region REGION --wait`. Retain the execution name and exit status. These commands were outside the offline qualification.

## Inspect, Resume or Roll Back

Use the execution's logs in Cloud Run or filter Cloud Logging on `resource.type="cloud_run_job"`, the job name and execution name. A successful driver log records the execution, exchange version, scope, requested and available rows, unavailable query rows, member bytes, elapsed seconds, and the final manifest's generation and digest. Pair the receipt with the exact bucket and version prefix. Failure exits nonzero and logs the exception class. Private inputs, service tokens and CLI diagnostics stay out of these logs.

The publication point is `OUTPUT_VERSION_PREFIX/manifest.json`. All files under `exchange/`, including the CLI's own manifest, are staged members. The final publication pins each member by generation and byte hash. A consumer reads that final object by its retained generation and digest, downloads the pinned members into a new directory and validates the expected scope and exchange version. The driver's `read_version(store, prefix, binding, directory, scope)` implements this operation and runs after each publication.

After a staged-input interruption, repeat the same image, input pins, scope and output prefix. A new pilot invocation retrieves again, so a second attempt requires its own CDS allowance. The driver uses generation-match zero for each create. On a precondition failure it fetches the existing generation and compares all bytes. A match resumes the upload. A `PublicationConflict` leaves the existing version intact. Investigate the conflicting input or output identity before selecting a fresh prefix. To roll back, hand the consumer the previously retained prefix, final manifest generation, digest and scope and reopen that version.

## Stage and Read Back a V2 Exchange

Build the [v2 hourly image](container.md#two-table-exchange), then build the job layer with its local image ID as `HOURLY_IMAGE`. The job uses the same `BUCKET`, `INPUT_PREFIX`, `INPUT_GENERATION`, `INPUT_SHA256` and `OUTPUT_VERSION_PREFIX` as the v1 job. Set `JOB_MODE=staged-v2`, `EXPECTED_CONTEXT_SHA256` to the independently pinned context document digest with a `sha256:` prefix, and `EXPECTED_ENGINE_SHA256` to the admitted helper's 64 lowercase hex characters. The context supplies the v2 scope. For M008, use one task, parallelism one, zero retries, one vCPU, 1 GiB and a 1,800-second timeout. See the [run authorization](https://github.com/jequihua/mia-climate-dev/blob/5a2f3f270d73513de7c9179f8ec3d5c2b1d73e9f/05_governance/human_owner_notes/M008_run.md).

Stage the declared documents create-only under `INPUT_PREFIX`. Bind each source by its prefix-relative object name, decimal generation string and `sha256:` digest in the input manifest. The `files` map uses scratch-relative file names and must bind `request.json`, `inputs.json` and `context.json`. Optional `recipe` and `target_observations` fields name files already in `files`. Use the separate `archive` binding to give the bucket-relative NetCDF object name, generation and `sha256:` digest. The driver stages that object as `hourly.nc`, which the local asset bindings can reference. The archive object must be outside the input and output prefixes. The input budget includes the manifest and archive bytes. Supply the input manifest's generation and digest through `INPUT_GENERATION` and `INPUT_SHA256`.

The job validates the scientific exchange against the caller's context and engine pins, creates its members under `OUTPUT_VERSION_PREFIX/exchange/`, and checks their stored bytes and generations. It writes the `mia-climate.publication/2` receipt at `OUTPUT_VERSION_PREFIX/manifest.json` last. The job log supplies the receipt generation and digest. The output budget includes the scientific manifest and the receipt.

To stage the closed folder for ecofill, read the completion receipt by its supplied generation and verify its raw SHA-256. Fetch each entry in `files` from `OUTPUT_VERSION_PREFIX/exchange/<path>` by its recorded generation. Save the members at the same relative paths in a fresh directory, verify each raw SHA-256, and confirm the scientific manifest names the same members and byte counts. Run script 10 `validate-v2` on that directory with the scientific manifest SHA-256 (without `sha256:`), the independently pinned context file and the admitted engine SHA-256. The driver's `read_v2` performs these checks against named generations without bucket listing.

<!-- This document follows common-doc-guidelines.md.
See github.com/jlevy/practical-prose and review guidelines before editing.
-->
