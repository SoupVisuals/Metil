"""Regression checks for the offline search, independent of the music collection."""
import unittest
from optimize import split, summary


class SearchTests(unittest.TestCase):
    def test_split_is_stable_and_disjoint(self):
        keys = [f"{n:08x}" for n in range(16)]
        train, test = split(keys)
        self.assertEqual([train, test], split(reversed(keys)))
        self.assertEqual(test, keys[::4])
        self.assertFalse(set(train) & set(test))
        self.assertEqual(set(keys), set(train + test))

    def test_metrics_only_include_requested_tracks(self):
        rows = {i: dict(f70=i / 10, f30=i / 20, median_us=i, p99_us=i * 2)
                for i in (1, 2, 3, 9)}
        stats = summary(rows, [1, 2, 3])
        self.assertAlmostEqual(stats["f70"], 0.2)
        self.assertEqual(stats["median_us"], 2)
        self.assertEqual(stats["p99_us"], 4)
