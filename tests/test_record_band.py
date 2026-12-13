import unittest

import pandas as pd

from src.road_view import record_band


class RecordBandTests(unittest.TestCase):
    def test_tied_low_counts_get_the_fewer_records_band(self):
        counts = pd.Series([1] * 10 + [2] * 4 + [9, 10])

        self.assertEqual(record_band(1, counts), ("Fewer records", "safe"))
        self.assertEqual(record_band(2, counts), ("Moderate", "caution"))
        self.assertEqual(record_band(9, counts), ("Most records", "risky"))


if __name__ == "__main__":
    unittest.main()
