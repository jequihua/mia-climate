"""Write a closed v2 exchange from prepared rows and reopen it against caller pins."""

import hashlib
import json
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ..acquisition import resolve_target_path
from .profiles import CONTRACT_SHA256, digest, identifier, read_json
from .records import validate_records
from .tables import as_table, coverage, read_rows


MEMBERS = {
    "predictors": "predictors.parquet",
    "reference_era": "reference_era.parquet",
    "mappings": "station_mapping.json",
    "calibrations": "calibration.json",
    "validation": "validation.json",
}
CONTEXT_FIELDS = {"id", "kind", "reference_snapshot_sha256", "recipe_sha256", "exclusions_sha256"}


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _member_path(root, name):
    if (not isinstance(name, str) or "\\" in name or any(part in ("", ".", "..") for part in name.split("/"))
            or any(ord(char) < 32 or char in '<>:"|?*' for char in name)):
        raise ValueError(f"invalid relative member path {name!r}")
    return resolve_target_path(root, name)


def _members(root, files):
    if not isinstance(files, list):
        raise ValueError("files must be a list")
    names = {(root / "manifest.json").resolve().as_posix().casefold()}
    directories = {}
    roles = set()
    members = {}
    for record in files:
        role = identifier(record["role"], "member role")
        name = record["path"]
        path = _member_path(root, name)
        canonical = path.resolve().as_posix().casefold()
        if role.casefold() in roles or canonical in names or canonical in directories:
            raise ValueError("duplicate or aliased member role or path")
        if role in MEMBERS and MEMBERS[role] != name:
            raise ValueError(f"incorrect member path for {role}")
        for parent in path.relative_to(root).parents:
            directory = (root / parent).resolve().as_posix().casefold()
            if directory in names or directories.setdefault(directory, parent.as_posix()) != parent.as_posix():
                raise ValueError("aliased member directory")
        roles.add(role.casefold())
        names.add(canonical)
        members[role] = path
    if not MEMBERS.keys() <= members.keys():
        raise ValueError("missing required file role")
    return members


def _regular(path):
    if not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError(f"missing, linked or nonregular member {path.name}")


def _read_bound(path, binding):
    _regular(path)
    size = binding["bytes"]
    if type(size) is not int or size < 0 or path.stat().st_size != size:
        raise ValueError(f"member byte count mismatch for {path.name}")
    expected = digest(binding["sha256"], "member sha256")
    data = path.read_bytes()
    if len(data) != size or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"member SHA-256 mismatch for {path.name}")
    return data


def _check_coverage(report, computed):
    # The published lists describe sets. Readers may see different row orders
    # and additional metadata in each coverage record.
    for section in ("raw_coverage", "query_coverage", "reference_coverage"):
        key = "reference_series_id" if section == "reference_coverage" else "target_series_id"
        records = report[section]
        if not isinstance(records, list) or len(records) != len(computed[section]):
            raise ValueError(f"invalid number of {section} records")
        index = {(r[key], r["mapping_id"]): r for r in records}
        for expected in computed[section]:
            record = index[(expected[key], expected["mapping_id"])]
            for field, value in expected.items():
                actual = record[field]
                if isinstance(value, list):
                    if not isinstance(actual, list) or any(type(ns) is not int for ns in actual):
                        raise ValueError(f"invalid UTC keys in {section}")
                    actual = sorted(actual)
                if type(actual) is not type(value) or actual != value:
                    raise ValueError(f"{section} differs from table at {field}")
    if _json_bytes(report["unavailable_counts"]) != _json_bytes(computed["unavailable_counts"]):
        raise ValueError("unavailable_counts differs from the tables")


def validate_product(folder, *, manifest_sha256, context, engine_sha256):
    """Reopen only named members, checking the same bytes used for decoding."""
    root = Path(folder)
    manifest_path = _member_path(root, "manifest.json")
    _regular(manifest_path)
    data = manifest_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest_sha256:
        raise ValueError("manifest differs from caller SHA-256")
    manifest = read_json(data)
    if manifest["schema"] != "ecofill.climate_predictors/2" or manifest["contract_sha256"] != CONTRACT_SHA256:
        raise ValueError("v2 exchange schema or contract hashes differ")
    if not isinstance(context, dict) or not CONTEXT_FIELDS <= context.keys():
        raise ValueError("caller must pin the full context")
    if any(field not in manifest["context"] or manifest["context"][field] != value for field, value in context.items()):
        raise ValueError("context differs from caller")
    engine = manifest["correction_engine"]
    if engine["id"] != "ecofill.era5_math/1" or engine["source_sha256"] != digest(engine_sha256, "engine_sha256"):
        raise ValueError("correction engine differs from caller")

    files = manifest["files"]
    members = _members(root, files)
    documents, rows = {}, {}
    for binding in files:
        role = binding["role"]
        data = _read_bound(members[role], binding)
        if role in ("predictors", "reference_era"):
            kind = "target" if role == "predictors" else "reference"
            table = pq.ParquetFile(pa.BufferReader(data)).read()
            rows[kind] = read_rows(table, kind)
        elif role in ("mappings", "calibrations", "validation"):
            documents[role] = read_json(data)
    validate_records(manifest, documents["mappings"], documents["calibrations"], documents["validation"],
                     {r["path"] for r in files if r["role"] not in MEMBERS}, rows)
    _check_coverage(documents["validation"], coverage(manifest, rows["target"], rows["reference"]))
    return manifest


def write_product(folder, *, manifest, predictors, reference_era, mappings, calibrations, validation, support=None):
    """Write prepared rows into a new directory. Return the SHA-256 of manifest.json.

    The producer supplies engine provenance and the calibration evidence. This
    function serializes those records without running the correction engine.
    """
    folder = Path(folder)
    if folder.exists():
        raise FileExistsError(folder)
    support = {} if support is None else support
    files = [dict(role=role, path=name) for role, name in MEMBERS.items()]
    files.extend(dict(role="support/" + name, path=name) for name in support)
    manifest = dict(manifest, files=files)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".ecofill-v2-") as scratch:
        stage = Path(scratch)
        paths = _members(stage, files)
        rows = {}
        for kind, role, prepared in (("target", "predictors", predictors), ("reference", "reference_era", reference_era)):
            table = as_table(prepared, kind)
            rows[kind] = read_rows(table, kind)
            pq.write_table(table, paths[role], version="2.6")
        computed = coverage(manifest, rows["target"], rows["reference"])
        report = {**computed, **validation}
        _check_coverage(report, computed)
        for role, doc in (("mappings", mappings), ("calibrations", calibrations), ("validation", report)):
            paths[role].write_bytes(_json_bytes(doc))
        for name, data in support.items():
            path = paths["support/" + name]
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as handle:
                handle.write(data)
        for record in files:
            path = paths[record["role"]]
            with path.open("rb") as handle:
                record.update(bytes=path.stat().st_size, sha256=hashlib.file_digest(handle, "sha256").hexdigest())
        data = _json_bytes(manifest)
        (stage / "manifest.json").write_bytes(data)
        pin = hashlib.sha256(data).hexdigest()
        validate_product(stage, manifest_sha256=pin, context=manifest["context"],
                         engine_sha256=manifest["correction_engine"]["source_sha256"])
        # Reserve the destination exclusively. Publish its completion marker last.
        folder.mkdir()
        for name in sorted({record["path"].split("/")[0] for record in files}):
            (stage / name).rename(folder / name)
        (stage / "manifest.json").rename(folder / "manifest.json")
    return pin
