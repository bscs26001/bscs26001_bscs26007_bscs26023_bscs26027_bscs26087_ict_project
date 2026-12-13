import tracemalloc
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.hotspot_analysis import strongest_hotspot
from src.road_view import prepare_geolocated_crashes, read_crash_file


ROOT = Path(__file__).resolve().parents[1]
TORONTO_FILE = ROOT / "data" / "Motor Vehicle Collisions with KSI Data - 4326.csv"


class HotspotAnalysisTests(unittest.TestCase):
    def test_toronto_hotspot_matches_previous_result(self):
        with TORONTO_FILE.open("rb") as source:
            frame = read_crash_file(source, str(TORONTO_FILE))
        points, _ = prepare_geolocated_crashes(frame, "Toronto, Canada")

        hotspot = strongest_hotspot(points, radius_m=150)

        self.assertEqual(hotspot["crashes"], 22)
        self.assertEqual(hotspot["valid_records"], 7_699)
        self.assertAlmostEqual(hotspot["latitude"], 43.650544189268864, places=10)
        self.assertAlmostEqual(hotspot["longitude"], -79.38799088584722, places=10)

    def test_50k_dense_points_use_bounded_query_batches(self):
        rng = np.random.default_rng(26001)
        records = pd.DataFrame({
            "latitude": 43.65 + rng.uniform(-0.012, 0.012, 50_000),
            "longitude": -79.38 + rng.uniform(-0.018, 0.018, 50_000),
        })

        tracemalloc.start()
        try:
            hotspot = strongest_hotspot(records, radius_m=150)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        print(f"50,000-point tracemalloc peak: {peak_bytes / (1024 * 1024):.1f} MiB")
        self.assertEqual(hotspot["valid_records"], 50_000)
        self.assertEqual(hotspot["crashes"], len(hotspot["records"]))
        self.assertLess(peak_bytes, 256 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
