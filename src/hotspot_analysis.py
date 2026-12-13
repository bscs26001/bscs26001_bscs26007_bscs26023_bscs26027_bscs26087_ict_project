"""Find high-count crash zones from local crash records."""
import math

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree


EARTH_RADIUS_M = 6_371_008.8


def strongest_hotspot(records, radius_m=150):
    """Return the densest circular zone and its records without sending data away."""
    if records is None or records.empty or not {"latitude", "longitude"}.issubset(records.columns):
        return None

    work = records.copy()
    if "_source_index" not in work:
        work["_source_index"] = work.index
    work["latitude"] = pd.to_numeric(work["latitude"], errors="coerce")
    work["longitude"] = pd.to_numeric(work["longitude"], errors="coerce")
    valid = work["latitude"].between(-90, 90) & work["longitude"].between(-180, 180)
    work = work.loc[valid].copy()
    if work.empty:
        return None

    # Compress large files to small spatial cells before querying neighborhoods.
    # This keeps hotspot detection tractable for city-scale public datasets.
    reference_latitude = float(work["latitude"].median())
    longitude_scale = max(0.01, math.cos(math.radians(reference_latitude)))
    x_m = np.radians(work["longitude"].to_numpy()) * EARTH_RADIUS_M * longitude_scale
    y_m = np.radians(work["latitude"].to_numpy()) * EARTH_RADIUS_M
    cell_size_m = max(25.0, min(100.0, float(radius_m) / 3.0))
    work["_grid_x"] = np.floor(x_m / cell_size_m).astype("int64")
    work["_grid_y"] = np.floor(y_m / cell_size_m).astype("int64")
    cells = (work.groupby(["_grid_x", "_grid_y"], as_index=False)
             .agg(latitude=("latitude", "mean"), longitude=("longitude", "mean"), records=("latitude", "size")))

    radians = np.radians(cells[["latitude", "longitude"]].to_numpy())
    tree = BallTree(radians, metric="haversine")
    weights = cells["records"].to_numpy()
    best_cell = 0
    best_count = -1
    query_radius = float(radius_m) / EARTH_RADIUS_M
    for start in range(0, len(radians), 2_000):
        stop = min(start + 2_000, len(radians))
        neighbors = tree.query_radius(radians[start:stop], r=query_radius)
        counts = np.fromiter(
            (weights[indexes].sum() for indexes in neighbors),
            dtype=np.int64,
            count=len(neighbors),
        )
        local_best = int(np.argmax(counts))
        local_count = int(counts[local_best])
        if local_count > best_count:
            best_cell = start + local_best
            best_count = local_count
    center_latitude = float(cells.iloc[best_cell]["latitude"])
    center_longitude = float(cells.iloc[best_cell]["longitude"])

    # Recheck original points against the selected center to avoid including a
    # whole grid cell's edge outside the requested search radius.
    center = np.radians([[center_latitude, center_longitude]])
    point_radians = np.radians(work[["latitude", "longitude"]].to_numpy())
    distances = tree_metric_haversine(center, point_radians) * EARTH_RADIUS_M
    selected = distances <= float(radius_m)
    hotspot_records = work.loc[selected].drop(columns=["_grid_x", "_grid_y"]).copy()
    if hotspot_records.empty:
        return None
    return {
        "latitude": center_latitude,
        "longitude": center_longitude,
        "radius_m": int(radius_m),
        "crashes": int(len(hotspot_records)),
        "valid_records": int(len(work)),
        "records": hotspot_records,
    }


def tree_metric_haversine(center_radians, point_radians):
    """Vectorized haversine distances in radians, avoiding extra tree queries."""
    lat1, lon1 = center_radians[0]
    lat2, lon2 = point_radians[:, 0], point_radians[:, 1]
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    value = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * np.arcsin(np.sqrt(np.clip(value, 0, 1)))


