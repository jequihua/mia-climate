"""Stage a pinned input set, run the hourly CLI and publish an immutable version."""

import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import subprocess
import sys
import tempfile
import time
from urllib.parse import quote

import requests

from lib.acquisition import STATUS_DOWNLOADED, execute_results, load_cdsapi_client
from lib.pipeline_runner import plan_hourly_region

CLI = Path(__file__).with_name("scripts") / "10_prepare_ecofill_predictors.py"
MIB = 1024 * 1024
DEFAULT_LIMIT = 64 * MIB
V2_PUBLICATION = "mia-climate.publication/2"


class PublicationConflict(ValueError):
    """A create-only key already holds different bytes."""


class TransferLimitExceeded(ValueError):
    """A transfer exceeded the remaining byte allowance."""


def configured_limit(name):
    value = os.getenv(name)
    if value is None:
        return DEFAULT_LIMIT
    if not re.fullmatch(r"[1-9][0-9]*", value):
        raise ValueError(f"{name} must be a positive whole number of MiB")
    return int(value) * MIB


def portable(name):
    """Use the same unambiguous object and file names on Windows and Linux."""
    if not isinstance(name, str):
        raise ValueError("invalid relative transfer path")
    for part in name.split("/"):
        if (not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", part)
                or part.endswith(".") or PureWindowsPath(part).is_reserved()):
            raise ValueError("invalid relative transfer path")
    return name


def digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def generation(value):
    if not isinstance(value, str) or not re.fullmatch(r"[1-9][0-9]*", value):
        raise ValueError("expected a pinned object generation")
    return value


class Bucket:
    """GCS JSON API, authenticated as the Cloud Run execution service account."""

    def __init__(self, bucket):
        self.bucket = quote(bucket, safe="")
        self.http = requests.Session()
        token = self.http.get("http://metadata.google.internal/computeMetadata/v1/instance/"
                              "service-accounts/default/token", headers={"Metadata-Flavor": "Google"},
                              timeout=10)
        token.raise_for_status()
        self.http.headers["Authorization"] = "Bearer " + token.json()["access_token"]

    def url(self, key):
        return f"https://storage.googleapis.com/storage/v1/b/{self.bucket}/o/{quote(key, safe='')}"

    def read(self, key, gen, max_bytes):
        response = self.http.get(self.url(key), params={"alt": "media", "generation": generation(gen)},
                                 stream=True, timeout=60)
        with response:
            response.raise_for_status()
            data = bytearray()
            for block in response.iter_content(64 * 1024):
                if len(data) + len(block) > max_bytes:
                    raise TransferLimitExceeded("object exceeds transfer budget")
                data.extend(block)
            return bytes(data)

    def current(self, key):
        response = self.http.get(self.url(key), params={"fields": "generation"}, timeout=60)
        response.raise_for_status()
        return generation(response.json()["generation"])

    def create(self, key, data):
        response = self.http.post(f"https://storage.googleapis.com/upload/storage/v1/b/{self.bucket}/o",
                                  params={"uploadType": "media", "name": key, "ifGenerationMatch": 0},
                                  data=data, headers={"Content-Type": "application/octet-stream"},
                                  timeout=60)
        if response.status_code == 412:
            raise FileExistsError("immutable object exists")
        response.raise_for_status()
        return generation(response.json()["generation"])


def checked_read(store, key, binding, max_bytes):
    data = store.read(key, generation(binding["generation"]), max_bytes)
    if digest(data) != binding["sha256"]:
        raise ValueError("object digest mismatch")
    return data


def put(store, key, data):
    try:
        gen = store.create(key, data)
    except FileExistsError:
        gen = store.current(key)
        try:
            existing = store.read(key, generation(gen), len(data))
        except TransferLimitExceeded as error:
            raise PublicationConflict("existing immutable object digest mismatch") from error
        if existing != data:
            raise PublicationConflict("existing immutable object digest mismatch")
        return {"generation": gen, "sha256": digest(data)}
    binding = {"generation": generation(gen), "sha256": digest(data)}
    checked_read(store, key, binding, len(data))
    return binding


def stage(store, prefix, manifest, directory, remaining):
    for name, binding in manifest["files"].items():
        target = directory / portable(name)
        data = checked_read(store, prefix + "/" + portable(binding["object"]), binding, remaining)
        remaining -= len(data)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(data)
    config = portable(manifest["config"])
    if config not in manifest["files"]:
        raise ValueError("input set must name its config")
    return directory / config


def distinct_paths(names):
    """Validate file names and directory spelling before any staging or publication."""
    files = set()
    directories = {}
    for name in names:
        path = Path(portable(name))
        canonical = name.casefold()
        if canonical in files or canonical in directories:
            raise ValueError("aliased transfer file")
        files.add(canonical)
        for parent in path.parents:
            spelling = parent.as_posix()
            canonical_parent = spelling.casefold()
            if canonical_parent in files or directories.setdefault(canonical_parent, spelling) != spelling:
                raise ValueError("aliased transfer directory")


def stage_v2(store, inputs, output, data, root, context_sha256, input_limit):
    from lib.ecofill_v2.profiles import read_json

    manifest = read_json(data)
    files = manifest["files"]
    required = {"request.json", "inputs.json", "context.json"}
    if not isinstance(files, dict) or not required <= files.keys():
        raise ValueError("v2 input set must bind the request, inputs and context")
    distinct_paths(["hourly.nc", *files])
    if files["context.json"]["sha256"] != context_sha256:
        raise ValueError("context digest differs from caller")
    extra = []
    for role, flag in (("recipe", "--ecofill-recipes"), ("target_observations", "--ecofill-target-observations")):
        if role in manifest:
            name = portable(manifest[role])
            if name not in files:
                raise ValueError("optional v2 input must be declared in files")
            extra.extend((flag, root / name))
    archive = manifest["archive"]
    source = portable(archive["object"])
    if any(source == prefix or source.startswith(prefix + "/") for prefix in (inputs, output)):
        raise ValueError("archive source must be outside the input and output prefixes")
    objects = [(name, inputs + "/" + portable(binding["object"]), binding) for name, binding in files.items()]
    if any(key == inputs + "/manifest.json" for _, key, _ in objects):
        raise ValueError("input document must not alias its manifest")
    total = len(data)
    for name, key, binding in [*objects, ("hourly.nc", source, archive)]:
        content = checked_read(store, key, binding, input_limit - total)
        total += len(content)
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(content)
    return files["request.json"]["sha256"].removeprefix("sha256:"), extra, total


def cli(*args):
    # Driver logs expose counts and identities only. Private CLI diagnostics stay local.
    result = subprocess.run([sys.executable, "-B", CLI, *args], capture_output=True)
    if result.returncode:
        raise ValueError(f"hourly {args[0]} failed with exit {result.returncode}")
    return json.loads(result.stdout)


def publish(store, prefix, folder, scope, version, output_limit):
    cli("validate", "--exchange", folder, "--scope", scope, "--version", version)
    manifest_data = (folder / "manifest.json").read_bytes()
    members = json.loads(manifest_data)["members"]
    total = sum(b["size_bytes"] for b in members.values()) + len(manifest_data)
    if total > output_limit:
        raise ValueError("exchange exceeds transfer budget")
    pins = {}
    for name, binding in sorted(members.items()):
        data = (folder / portable(name)).read_bytes()
        if digest(data) != binding["sha256"] or len(data) != binding["size_bytes"]:
            raise ValueError("local member binding mismatch")
        pins[name] = put(store, f"{prefix}/exchange/{name}", data)
    pins["manifest.json"] = put(store, prefix + "/exchange/manifest.json", manifest_data)
    publication = {"version_id": version, "scope": scope, "files": pins}
    encoded = json.dumps(publication, sort_keys=True, separators=(",", ":")).encode()
    if total + len(encoded) > output_limit:
        raise ValueError("publication exceeds transfer budget")
    return put(store, prefix + "/manifest.json", encoded)


def read_version(store, prefix, binding, directory, scope, output_limit=DEFAULT_LIMIT):
    """Reconstruct the exchange only from a named, completed publication."""
    receipt = checked_read(store, prefix + "/manifest.json", binding, output_limit)
    publication = json.loads(receipt)
    pins = publication["files"]
    remaining = output_limit - len(receipt)
    manifest_data = checked_read(store, prefix + "/exchange/manifest.json", pins["manifest.json"], remaining)
    manifest = json.loads(manifest_data)
    if (scope != publication["scope"] or scope != manifest["scope"]
            or publication["version_id"] != manifest["version_id"]
            or set(pins) != set(manifest["members"]) | {"manifest.json"}):
        raise ValueError("publication does not bind the requested exchange")
    directory.mkdir()
    remaining -= len(manifest_data)
    for name, member in manifest["members"].items():
        dest = directory / portable(name)
        data = checked_read(store, f"{prefix}/exchange/{name}", pins[name], remaining)
        remaining -= len(data)
        if digest(data) != member["sha256"] or len(data) != member["size_bytes"]:
            raise ValueError("published member binding or budget mismatch")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as output:
            output.write(data)
    (directory / "manifest.json").write_bytes(manifest_data)
    return cli("validate", "--exchange", directory, "--scope", scope, "--version", manifest["version_id"])


def v2_members(manifest):
    if manifest["schema"] != "ecofill.climate_predictors/2":
        raise ValueError("expected a v2 scientific manifest")
    records = manifest["files"]
    names = [record["path"] for record in records]
    distinct_paths(["manifest.json", *names])
    if any(type(record["bytes"]) is not int or record["bytes"] < 0 for record in records):
        raise ValueError("invalid v2 member byte count")
    return dict(zip(names, records, strict=True))


def validate_v2(folder, context, engine_sha256, manifest_sha256):
    return cli("validate-v2", "--exchange", folder, "--context", context,
               "--engine-sha256", engine_sha256, "--manifest-sha256", manifest_sha256)


def publish_v2(store, prefix, folder, context, engine_sha256, product, output_limit):
    from lib.ecofill_v2.profiles import read_json

    manifest_path = folder / "manifest.json"
    if manifest_path.stat().st_size > output_limit:
        raise ValueError("exchange exceeds transfer budget")
    data = manifest_path.read_bytes()
    manifest = read_json(data)
    members = v2_members(manifest)
    total = sum(member["bytes"] for member in members.values()) + len(data)
    if total > output_limit:
        raise ValueError("exchange exceeds transfer budget")
    if validate_v2(folder, context, engine_sha256, product["manifest_sha256"]) != product:
        raise ValueError("v2 writer and validator disagree")
    pins = {}
    for name, member in sorted(members.items()):
        content = (folder / name).read_bytes()
        if len(content) != member["bytes"] or digest(content) != "sha256:" + member["sha256"]:
            raise ValueError("local member binding mismatch")
        pins[name] = put(store, f"{prefix}/exchange/{name}", content)
    pins["manifest.json"] = put(store, f"{prefix}/exchange/manifest.json", data)
    encoded = json.dumps({"schema": V2_PUBLICATION, "product_id": product["product_id"], "files": pins},
                         sort_keys=True, separators=(",", ":")).encode()
    if total + len(encoded) > output_limit:
        raise ValueError("publication exceeds transfer budget")
    return put(store, f"{prefix}/manifest.json", encoded), total + len(encoded)


def read_v2(store, prefix, binding, folder, context, engine_sha256, output_limit=DEFAULT_LIMIT):
    """Read a v2 receipt and its closed exchange, using only named generations."""
    from lib.ecofill_v2.profiles import read_json

    prefix = portable(prefix)
    receipt = checked_read(store, f"{prefix}/manifest.json", binding, output_limit)
    publication = read_json(receipt)
    if publication["schema"] != V2_PUBLICATION:
        raise ValueError("expected a v2 completion receipt")
    pins = publication["files"]
    manifest_pin = pins["manifest.json"]
    data = checked_read(store, f"{prefix}/exchange/manifest.json", manifest_pin, output_limit - len(receipt))
    manifest = read_json(data)
    members = v2_members(manifest)
    if set(pins) != set(members) | {"manifest.json"} or publication["product_id"] != manifest["product_id"]:
        raise ValueError("receipt does not bind the requested exchange")
    total = len(receipt) + len(data) + sum(member["bytes"] for member in members.values())
    if total > output_limit:
        raise ValueError("publication exceeds transfer budget")
    folder.mkdir()
    for name, member in members.items():
        pin = pins[name]
        if pin["sha256"] != "sha256:" + member["sha256"]:
            raise ValueError("published member binding mismatch")
        content = checked_read(store, f"{prefix}/exchange/{name}", pin, member["bytes"])
        if len(content) != member["bytes"]:
            raise ValueError("published member byte count mismatch")
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    (folder / "manifest.json").write_bytes(data)
    return validate_v2(folder, context, engine_sha256, manifest_pin["sha256"].removeprefix("sha256:"))


def acquire_pilot(config_path, scope):
    """Bind the one permitted CDS response to a task-local exchange config."""
    config = json.loads(config_path.read_bytes())
    if config["profile"] != "ecofill-t2m" or scope not in ("application", "evaluation") or config["scope"] != scope:
        raise ValueError("pilot profile or scope mismatch")
    if len(config["regions"]) != 1:
        raise ValueError("pilot requires exactly one region across the job")
    (region_id, region), = config["regions"].items()
    plan = plan_hourly_region(config_path.parent, region_id, region)
    if len(plan["requests"]) != 1 or len(plan["requests"][0]["payload"]["day"]) != 1:
        raise ValueError("pilot requires exactly one request for one UTC day")
    if region.get("assets"):
        raise ValueError("pilot requires an unstaged response")
    raw_root = config_path.parent / ".pilot-acquisition"
    raw_root.mkdir()
    result, = execute_results(plan["requests"], client=load_cdsapi_client(),
                              output_root=raw_root, region=plan)
    if result.status != STATUS_DOWNLOADED:
        raise ValueError("pilot retrieval did not produce a complete hourly response")
    region["assets"] = {result.request_id: {
        "path": (Path(raw_root.name) / result.target_path).as_posix(), "sha256": result.asset["sha256"],
    }}
    derived = config_path.with_name(".pilot-config.json")
    with derived.open("x", encoding="utf-8") as stream:
        json.dump(config, stream)
    return derived


def execute(store, inputs, input_pin, output, scope, mode="staged", *, context_sha256=None, engine_sha256=None,
            input_limit=DEFAULT_LIMIT, output_limit=DEFAULT_LIMIT):
    if mode not in ("staged", "pilot", "staged-v2"):
        raise ValueError("unknown job mode")
    inputs, output = portable(inputs), portable(output)
    if inputs == output or inputs.startswith(output + "/") or output.startswith(inputs + "/"):
        raise ValueError("input and version prefixes must be disjoint")
    manifest_data = checked_read(store, inputs + "/manifest.json", input_pin, input_limit)
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        if mode == "staged-v2":
            return execute_v2(store, inputs, output, manifest_data, root, context_sha256, engine_sha256,
                              input_limit, output_limit)
        manifest = json.loads(manifest_data)
        config = stage(store, inputs, manifest, root / "inputs", input_limit - len(manifest_data))
        if mode == "pilot":
            config = acquire_pilot(config, scope)
        folder = root / "exchange"
        result = cli("run", "--config", config, "--output", folder)
        binding = publish(store, output, folder, scope, result["version_id"], output_limit)
        verified = read_version(store, output, binding, root / "readback", scope, output_limit)
        manifest = json.loads((folder / "manifest.json").read_bytes())
        coverage = manifest["coverage"].values()
        return {**verified, "manifest": binding,
                "requested_rows": sum(c["requested_count"] for c in coverage),
                "available_rows": sum(c["actual_count"] for c in coverage),
                "member_bytes": sum(b["size_bytes"] for b in manifest["members"].values())}


def execute_v2(store, inputs, output, data, root, context_sha256, engine_sha256, input_limit, output_limit):
    from lib.ecofill_v2.profiles import digest as raw_digest, read_json

    raw_digest(engine_sha256, "expected engine SHA-256")
    staged = root / "inputs"
    request_sha, extra, input_bytes = stage_v2(store, inputs, output, data, staged, context_sha256, input_limit)
    context = staged / "context.json"
    caller = read_json(context.read_bytes())
    folder = root / "exchange"
    product = cli("run-v2", "--config", staged / "request.json", "--inputs", staged / "inputs.json",
                  "--request-sha256", request_sha, "--context-id", caller["id"], "--kind", caller["kind"],
                  "--recipe-sha256", caller["recipe_sha256"], "--output", folder, *extra)
    receipt, output_bytes = publish_v2(store, output, folder, context, engine_sha256, product, output_limit)
    verified = read_v2(store, output, receipt, root / "readback", context, engine_sha256, output_limit)
    return {**verified, "receipt": receipt, "input_bytes": input_bytes, "output_bytes": output_bytes}


def main():
    started = time.monotonic()
    try:
        input_limit = configured_limit("INPUT_LIMIT_MIB")
        output_limit = configured_limit("OUTPUT_LIMIT_MIB")
        mode = os.getenv("JOB_MODE", "staged")
        pins = ({"context_sha256": os.environ["EXPECTED_CONTEXT_SHA256"],
                 "engine_sha256": os.environ["EXPECTED_ENGINE_SHA256"]} if mode == "staged-v2" else {})
        scope = None if mode == "staged-v2" else os.environ["EXPECTED_SCOPE"]
        result = execute(Bucket(os.environ["BUCKET"]), os.environ["INPUT_PREFIX"],
                         {"generation": os.environ["INPUT_GENERATION"], "sha256": os.environ["INPUT_SHA256"]},
                         os.environ["OUTPUT_VERSION_PREFIX"], scope, mode,
                         input_limit=input_limit, output_limit=output_limit, **pins)
    except (OSError, ValueError, TypeError, KeyError, ImportError) as error:
        # HTTP exceptions can include private object names and query parameters.
        print(json.dumps({"execution": os.getenv("CLOUD_RUN_EXECUTION"), "error": type(error).__name__}),
              file=sys.stderr)
        return 1
    print(json.dumps({"execution": os.getenv("CLOUD_RUN_EXECUTION"),
                      "elapsed_seconds": round(time.monotonic() - started, 3), **result}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
