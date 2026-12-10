"""Exercise both transfer limits in the installed staged-v2 job without cloud access."""

from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, datetime, timedelta
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
from urllib.parse import unquote

import numpy as np
import pyarrow.parquet as pq
import requests
import xarray as xr

import transfer
from offline_pilot import Store


def encoded(value):
    return json.dumps(value, separators=(",", ":")).encode()


def prepare(case, store):
    def bind(key, data, name):
        return dict(object=name, generation=store.create(key, data), sha256=transfer.digest(data))

    # 12 real time slices on the native 0.1-degree grid, written uncompressed.
    with xr.open_dataset(case / "inputs/base.nc") as template:
        times = template.time.values
    lat = np.arange(-240, 560) / 10
    lon = np.arange(-1100, -180) / 10
    kelvin = 282 + np.arange(len(times))[:, None, None] + lat[None, :, None] / 30 + lon[None, None, :] / 100
    grid = xr.Dataset({"t2m": (("time", "latitude", "longitude"), kelvin, {"units": "K"})},
                      coords=dict(time=times, latitude=lat, longitude=lon))
    archive = bytes(grid.to_netcdf(engine="scipy"))
    archive_pin = bind("archive/hourly.nc", archive, "archive/hourly.nc")

    count = 1_150_000
    end = datetime(2024, 7, 1, 14, tzinfo=UTC)
    start = end - timedelta(hours=count - 1)
    start_ns = int(start.timestamp()) * 10**9
    stream = io.BytesIO()
    stream.write(b"utc_ns,era_c,reference_c,reference_series,permitted\n")
    offset = stream.tell()
    for index in range(count):
        stamp = start_ns + index * 3_600_000_000_000
        temp = 15 + index % 24 / 8
        stream.write(f"{stamp},{temp:.6f},{temp+1:.6f},synthetic-seasonal-reference,true\n".encode())
    csv = stream.getvalue()
    member = "support/hourly-fit.csv"
    saved = json.loads((case / "inputs/seasonal_calibration.json").read_bytes())
    for record in saved["records"]:
        record["fit_support"] = dict(member=member, n=count, start_utc=start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                     end_utc=end.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                     rows_sha256=hashlib.sha256(memoryview(csv)[offset:]).hexdigest())
    inputs = json.loads((case / "application.inputs.json").read_bytes())
    inputs["regions"]["synthetic"]["assets"] = [dict(path="hourly.nc", sha256=archive_pin["sha256"][7:])]
    inputs["saved_support"] = {member: member}
    request = json.loads((case / "application.request.json").read_bytes())
    saved_pin, = (s for s in request["source_identities"] if s["role"] == "saved_application")
    saved_pin["sha256"] = hashlib.sha256(encoded(saved)).hexdigest()
    request["source_identities"].append(dict(id=member, role="saved_support", sha256=hashlib.sha256(csv).hexdigest()))
    context = (case / "application.context.json").read_bytes()
    docs = {"request.json": encoded(request), "context.json": context, "inputs.json": encoded(inputs),
            inputs["saved_application"]: encoded(saved), member: csv}
    for name in ("inputs/alignment.nc", inputs["observations"], inputs["exclusions"]):
        docs[name] = (case / name).read_bytes()
    files = {name: bind("inputs/" + name, data, name) for name, data in docs.items()}
    manifest = bind("inputs/manifest.json", encoded(dict(files=files, archive=archive_pin)), "manifest.json")
    assert min(len(archive), len(csv)) > 64 * 1024**2
    env = dict(JOB_MODE="staged-v2", BUCKET="synthetic", INPUT_PREFIX="inputs",
               INPUT_GENERATION=manifest["generation"], INPUT_SHA256=manifest["sha256"],
               EXPECTED_ENGINE_SHA256=saved["correction_engine"]["source_sha256"],
               EXPECTED_CONTEXT_SHA256=transfer.digest(context))
    return env, member, csv, len(archive)


class LocalSession:
    """Replace only the remote endpoints. Bucket still streams, hashes and pins objects."""

    def __init__(self, store):
        self.store = store
        self.headers = {}

    @staticmethod
    def response(data, status=200):
        result = requests.Response()
        result.status_code = status
        result.raw = io.BytesIO(data)
        return result

    def get(self, url, *, params=None, **options):
        if params is None:
            assert url.startswith("http://metadata.google.internal/")
            return self.response(encoded({"access_token": "fixture"}))
        key = unquote(url.split("/o/", 1)[1])
        if params.get("alt") == "media":
            assert options["stream"]
            return self.response(self.store.read(key, params["generation"], sys.maxsize))
        return self.response(encoded({"generation": self.store.current(key)}))

    def post(self, url, *, params, data, **options):
        assert params["ifGenerationMatch"] == 0
        try:
            gen = self.store.create(params["name"], data)
        except FileExistsError:
            return self.response(b"", 412)
        return self.response(encoded({"generation": gen}))


def check(case):
    store = Store()
    env, member, csv, nc_bytes = prepare(case, store)
    for prefix, input_mib, output_mib in (("default-input", None, "128"),
                                          ("default-output", "256", None),
                                          ("success", "256", "128")):
        settings = dict(env, OUTPUT_VERSION_PREFIX=prefix)
        if input_mib:
            settings["INPUT_LIMIT_MIB"] = input_mib
        if output_mib:
            settings["OUTPUT_LIMIT_MIB"] = output_mib
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, settings), patch.object(requests, "Session", lambda: LocalSession(store)):
            with redirect_stdout(out), redirect_stderr(err):
                status = transfer.main()
        if prefix != "success":
            assert status == 1 and not any(k.startswith(prefix + "/") for k in store.objects), err.getvalue()
            continue
        assert status == 0, err.getvalue()
    result = json.loads(out.getvalue())
    receipt = store.read("success/manifest.json", result["receipt"]["generation"])
    assert transfer.digest(receipt) == result["receipt"]["sha256"]
    pins = json.loads(receipt)["files"]
    pin = pins[member]
    restored = store.read("success/exchange/" + member, pin["generation"], len(csv))
    assert pin["sha256"] == transfer.digest(csv) and restored == csv
    rows = {}
    for name in ("predictors.parquet", "reference_era.parquet"):
        pin = pins[name]
        data = store.read("success/exchange/" + name, pin["generation"])
        assert transfer.digest(data) == pin["sha256"]
        rows[name] = pq.read_table(io.BytesIO(data)).num_rows
        assert rows[name] > 0
    print(json.dumps(dict(**result, archive_bytes=nc_bytes, saved_support_bytes=len(csv),
                          parquet_rows=rows, default_input="rejected", default_output="rejected")))


if __name__ == "__main__":
    for name in ("INPUT_LIMIT_MIB", "OUTPUT_LIMIT_MIB"):
        os.environ.pop(name, None)
    check(Path(sys.argv[1]))
