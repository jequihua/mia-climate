"""Exercise the installed job entry point with synthetic CDS and bucket data."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import Mock, patch

import numpy as np
import xarray as xr

import transfer


class Store:
    def __init__(self):
        self.objects = {}
        self.stop_at = None

    def create(self, key, data):
        if key == self.stop_at:
            raise InterruptedError("synthetic transfer interruption")
        if key in self.objects:
            raise FileExistsError(key)
        gen = str(1 + len(self.objects))
        self.objects[key] = (gen, data)
        return gen

    def current(self, key):
        return self.objects[key][0]

    def read(self, key, gen, max_bytes=transfer.DEFAULT_LIMIT):
        current, data = self.objects[key]
        if current != gen:
            raise KeyError("generation not available")
        if len(data) > max_bytes:
            raise transfer.TransferLimitExceeded("object exceeds transfer budget")
        return data


def input_set(store, prefix, documents):
    files = {}
    for name, data in documents.items():
        key = "sources/" + name
        files[name] = dict(object=key, generation=store.create(prefix + "/" + key, data),
                           sha256=transfer.digest(data))
    data = json.dumps(dict(config="application.json", files=files)).encode()
    return dict(sha256=transfer.digest(data), generation=store.create(prefix + "/manifest.json", data))


def pilot_config(demo):
    config = json.loads((demo / "application.json").read_bytes())
    config["regions"]["west"].update(assets={})
    config["regions"]["west"]["plan"]["lag_hours"] = 0
    config["targets"][0]["panel"] = "C1"
    config["availability"]["limitation"] = "Synthetic one-day response."
    return config


def check_pilot(demo, reader):
    store = Store()
    pin = input_set(store, "inputs/demo", {
        "application.json": json.dumps(pilot_config(demo)).encode(),
        "region.json": (demo / "region.json").read_bytes(),
        "region.geojson": (demo / "region.geojson").read_bytes(),
    })
    env = dict(JOB_MODE="pilot", BUCKET="synthetic", INPUT_PREFIX="inputs/demo",
               INPUT_GENERATION=pin["generation"], INPUT_SHA256=pin["sha256"],
               OUTPUT_VERSION_PREFIX="versions/demo", EXPECTED_SCOPE="application")
    response = xr.Dataset(
        {"t2m": (("time", "lat", "lon"), 280.0 + np.arange(96).reshape(24, 2, 2),
                 {"units": "K", "cell_methods": "time: point"})},
        coords={"time": np.datetime64("2025-01-02T00", "h") + np.arange(24),
                "lat": [1.0, 0.9], "lon": [2.0, 2.1]},
    )
    raw = bytes(response.to_netcdf(engine="scipy"))
    expected_hash = "sha256:" + sha256(raw).hexdigest()

    def retrieve(dataset, payload, target):
        assert dataset == "reanalysis-era5-land"
        assert payload["variable"] == ["2m_temperature"]
        assert (payload["year"], payload["month"], payload["day"]) == ("2025", ["01"], ["02"])
        assert payload["time"] == [f"{hour:02d}:00" for hour in range(24)]
        assert payload["area"] == [1.0, 2.0, 0.9, 2.1]
        Path(target).write_bytes(raw)

    client = Mock()
    client.retrieve.side_effect = retrieve
    output = StringIO()
    with patch.dict(os.environ, env), patch.object(transfer, "Bucket", return_value=store), \
            patch.object(transfer, "load_cdsapi_client", return_value=client), redirect_stdout(output):
        exit_code = transfer.main()
    assert exit_code == 0
    client.retrieve.assert_called_once()
    receipt = json.loads(output.getvalue())
    assert list(store.objects)[-1] == "versions/demo/manifest.json"
    verified = transfer.read_version(store, "versions/demo", receipt["manifest"], reader, "application")
    assert verified["version_id"] == receipt["version_id"]
    manifest = json.loads((reader / "manifest.json").read_bytes())
    summary, = manifest["availability"]["requests"]["west"].values()
    limits = [["2025-01-02T00:00:00Z", "2025-01-02T23:00:00Z"]]
    assert summary["sha256"] == expected_hash
    assert summary["available_hour_ranges"] == limits
    assert summary["available_hours"] == 24
    assert manifest["regions"]["west"]["raw_hour_ranges_utc"] == limits
    member = "raw/" + expected_hash[7:] + ".nc"
    assert manifest["members"][member]["sha256"] == expected_hash
    assert (reader / member).read_bytes() == raw
    return dict(version_id=verified["version_id"], sha256=expected_hash, utc=limits)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as scratch:
        print(json.dumps(check_pilot(Path(sys.argv[1]), Path(scratch) / "reader")))
