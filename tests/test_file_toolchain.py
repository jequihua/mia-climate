"""Round-trip a synthetic grid and one UTC observation using the product extras."""

from datetime import datetime, timezone
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import xarray as xr
from scipy.spatial import KDTree
from shapely.geometry import Point


def test_offline_netcdf_to_utc_parquet(tmp_path):
    subprocess.run([sys.executable, "-I", "-B", "-c", "import cdsapi; assert callable(cdsapi.Client)"], check=True)
    points = np.array([[0.0, 0.0], [1.0, 0.0]])
    grid = xr.Dataset(
        {"temperature": ("cell", [280.0, 281.0], {"units": "K"})},
        coords={"x": ("cell", points[:, 0]), "y": ("cell", points[:, 1])},
    )
    netcdf = tmp_path / "grid.nc"
    grid.to_netcdf(netcdf, engine="h5netcdf")
    with xr.open_dataset(netcdf, engine="h5netcdf") as loaded:
        xr.testing.assert_identical(loaded, grid)
        cells = KDTree(np.column_stack((loaded.x.values, loaded.y.values)))
        _, cell = cells.query(Point(0.75, 0.0).coords[0])
        temperature = loaded.temperature.isel(cell=cell).item()

    timestamp = datetime(2000, 1, 1, tzinfo=timezone.utc)
    table = pa.table({
        "timestamp_utc": pa.array([timestamp], type=pa.timestamp("us", tz="UTC")),
        "temperature_k": [temperature],
    })
    parquet = tmp_path / "observation.parquet"
    pq.write_table(table, parquet)
    restored = pq.read_table(parquet)
    assert restored.schema.field("timestamp_utc").type == pa.timestamp("us", tz="UTC")
    assert restored.to_pylist() == [{"timestamp_utc": timestamp, "temperature_k": 281.0}]
