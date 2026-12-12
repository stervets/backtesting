import unittest

import numpy as np

from common import signals
from compare import check_protection
from grid import GRID, PER_TF, PROTECTIONS, parameters


class BenchmarkTest(unittest.TestCase):
    def test_grid_id_boundaries(self):
        self.assertEqual(PER_TF // PROTECTIONS, 10_050)
        self.assertEqual(PER_TF * len(GRID['timeframes']), 21_105_000)
        self.assertEqual(parameters(0), (1, 5, 6, 5, 10))
        self.assertEqual(parameters(419), (1, 5, 6, 24, 30))
        self.assertEqual(parameters(420), (1, 5, 7, 5, 10))
        self.assertEqual(parameters(PER_TF), (5, 5, 6, 5, 10))
        self.assertEqual(parameters(21_104_999), (60, 104, 155, 24, 30))

    def test_assignment_on_confirmed_close(self):
        # Aligned bars close at offsets 0, 2, 4, ... when the snapshot starts one minute in.
        # Offset 0 is an incomplete aggregate and must be omitted.
        ticks = np.array([500, 800, 100, 800, 200, 800, 150, 800, 300, 800])
        np.testing.assert_array_equal(signals(ticks, 60, 2, 1, 2), [0, 0, 0, 0, 0, 0, -1, 0, 1, 0])

    def test_protection_and_final_equity(self):
        check_protection()


if __name__ == '__main__':
    unittest.main()
