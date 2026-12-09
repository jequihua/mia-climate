"""Geographic mapping and hourly Celsius for a v2 region's explicit raw assets."""

from ..ecofill_temperature import extract_hourly_temperature
from .profiles import identifier


def extract_region(paths, stations=None, *, frozen_mapping=None):
    """Freeze caller mapping IDs on first use, or reopen a previous result's mapping.

    Station descriptors carry physical_series_id, nullable reference_series_id,
    coordinate_source and latitude/longitude (or unresolved_cause). Raw source
    IDs are their file SHA-256 values. grid_index is the native [latitude,
    longitude] index pair in grid_index_source_id, fixed at first extraction.
    source_grid_indices preserves the ordering of every current raw asset.
    """
    if stations is not None:
        for key, station in stations.items():
            identifier(key, "mapping_id")
            identifier(station["physical_series_id"], "physical_series_id")
            if station["reference_series_id"] is not None:
                identifier(station["reference_series_id"], "reference_series_id")
    extracted = extract_hourly_temperature(paths, stations, frozen_mapping=frozen_mapping, include_provenance=True)
    mapping = extracted["mapping"]
    source_indices = extracted.pop("source_indices")
    base_source = mapping["raw_hashes"][0].removeprefix("sha256:")
    raw_ids = [digest.removeprefix("sha256:") for digest in extracted["raw_hashes"]]
    records = {}
    for key, station in mapping["stations"].items():
        mapped = station["status"] == "mapped"
        lat, lon = station["cell"] if mapped else (None, None)
        indices = {digest.removeprefix("sha256:"): pair for digest, pair in source_indices[key].items()}
        records[key] = dict(
            mapping_id=key, physical_series_id=station["physical_series_id"],
            reference_series_id=station["reference_series_id"], status="mapped" if mapped else "unavailable",
            reason=station["cause"], grid_latitude=lat, grid_longitude=lon,
            grid_index=indices[base_source] if mapped else None,
            grid_index_source_id=base_source if mapped else None, source_grid_indices=indices,
            coordinate_source_id=station["coordinate_source"], selection_policy=mapping["policy"],
            raw_source_ids=raw_ids,
        )
    extracted["mapping_records"] = records
    return extracted
