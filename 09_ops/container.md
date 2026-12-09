# Offline Hourly Container

From the repository root, use the root Python 3.12 environment and the local Linux/AMD64 Docker engine. The [build script](../06_infra/container/build.py) needs the digest-pinned base already present in Docker and the retained wheels named in the [dependency resolution](https://github.com/jequihua/mia-climate-dev/blob/5a2f3f270d73513de7c9179f8ec3d5c2b1d73e9f/questions/answered/m006_offline_linux_dependencies.md).

```powershell
.\.venv\Scripts\python.exe -B 06_infra/container/build.py
.\.venv\Scripts\python.exe -B 06_infra/container/smoke.py
```

The script sends Docker a temporary context containing the hourly CLI, its Python modules, the recipe, the [lock](../05_governance/reviews/m006/M006_linux_wheels.lock) and its 23 hash-checked wheels. The classic local builder uses the cached base with pulls disabled and runs installation with networking disabled. The final image contains the installed environment and the CLI. Its default entry point accepts `run --config PATH --output NEW_DIRECTORY` or `validate --exchange DIRECTORY --scope SCOPE --version VERSION_ID`.

The [smoke test](../06_infra/container/smoke.py) copies four named files from the [synthetic example](../07_app/climate/configs/ecofill_demo/application.json) into disposable scratch and runs the CLI natively. It invokes the image entry point by image ID in two fresh, network-disabled containers. The writer reads the fixture from a read-only mount. After measuring the writer, the harness copies its exchange out. The validator receives only that exchange, mounted read-only, and checks its pinned version. The harness removes its temporary inputs and exchanges on exit.

## Two-Table Exchange

Build the v2 producer with `.\.venv\Scripts\python.exe -B 06_infra/container/build.py --v2`. The build tags the image `mia-climate-hourly:m008` and includes the v2 producer's source identity files and the admitted correction engine. Use the same image ID in the writer and validator containers.

- Run `run-v2` with the request, local asset bindings and independent request SHA-256, context ID, kind and recipe SHA-256. Mount the inputs read-only and use a distinct writable mount for a fresh output directory. Supply the recipe and target observation files when the request binds them.
- Run `validate-v2` in a fresh container with the exchange and caller context mounted read-only. Supply the expected manifest SHA-256 and correction engine SHA-256 with `--manifest-sha256` and `--engine-sha256`.
- Use `--platform=linux/amd64 --pull=never --network=none` for both containers. The CLI uses the code and dependencies in the image. See the [M008 pilot packet](https://github.com/jequihua/mia-climate-dev/blob/5a2f3f270d73513de7c9179f8ec3d5c2b1d73e9f/05_governance/human_owner_notes/M008_pilot.json) for the real-day input pins.

## Synthetic Qualification

Docker 29.10.1 built image `sha256:10dc21afecaabc733dc9fbf63e10c497715e5ee612e64ba4d50a666e859beb35` from base `python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016`. Build, dependency check, native execution and parity comparison each exited 0.

| Container | CLI exit | Peak allocated scratch (bytes) | Peak cgroup memory (bytes) |
| --- | ---: | ---: | ---: |
| Writer | 0 | 45,056 | 103,505,920 |
| Validator | 0 | 0 | 100,442,112 |

Scratch is the peak observed allocation on a fresh 256 MiB `/tmp` tmpfs, sampled every 5 ms and at process exit. Memory comes from the kernel's cgroup v2 `memory.peak` immediately after the CLI exits. Both measurements include the measurement process and exclude the subsequent export copy. They size this four-row fixture only.

Both platforms produced identical predictor and lineage tables, including the UTC instants, null causes and Celsius values. Two of four requested rows had available hourly inputs. The config, code, regional source identities and manifest binding for the 2,256-byte raw input matched. Its SHA-256 was `5e80bb4ee137833bcf877c7efc7235804c2096d5e661de6c48ba0902efeb49ba`. Four generated text members had different byte hashes across platforms (README, calibration, station mapping and validation), giving each exchange its own version ID.

<!-- This document follows common-doc-guidelines.md.
See github.com/jlevy/practical-prose and review guidelines before editing.
-->
