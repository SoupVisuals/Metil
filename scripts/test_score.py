import unittest

from score import metrics


class ScoreTests(unittest.TestCase):
    def test_inclusive_windows_and_signed_error(self):
        ref = [1, 2, 3]
        times = [.97, 2.03, 3.07]
        wide = metrics(ref, times, 70)
        self.assertEqual(wide["f1"], 1)
        self.assertEqual(wide["median_ms"], 30)
        self.assertEqual(wide["p95_abs_ms"], 70)
        tight = metrics(ref, times, 30)
        self.assertEqual(tight["median_ms"], 0)
        self.assertEqual(tight["median_abs_ms"], 30)
        self.assertEqual(tight["f1"], .667)

    def test_one_to_one(self):
        result = metrics([1, 2], [.99, 1.01], 30)
        self.assertEqual(result["matches"], 1)
        self.assertEqual(result["missed"], 1)
        self.assertEqual(result["extra"], 1)
        self.assertEqual(result["median_ms"], -10)

    def test_capture_requires_unbroken_run(self):
        ref = list(range(7))
        self.assertEqual(metrics(ref, ref, 30)["capture_s"], 0)
        for times in ([0, 1, 3, 4, 5, 6], [0, 1, 2, 2.5, 3, 4, 5, 6]):
            self.assertEqual(metrics(ref, times, 30)["capture_s"], 3)
            self.assertIsNone(metrics(ref, times[:-1], 30)["capture_s"])

    def test_no_match(self):
        result = metrics([1], [], 70)
        self.assertEqual(result["f1"], 0)
        self.assertEqual(result["p95_abs_ms"], "")
        self.assertIsNone(result["capture_s"])
