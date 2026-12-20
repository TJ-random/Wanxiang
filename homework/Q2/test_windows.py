"""Run from homework/Q2 with python -m unittest."""
import unittest

import numpy as np
import pandas as pd

from windows_q2 import H, TRAIN, VALID, as_forecast_data, change_index, scenario_plan, station


class TestWindows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = station()

    def test_distance(self):
        zeros, ones = np.zeros(H), np.ones(H)
        self.assertEqual(change_index(zeros, zeros), 0)
        self.assertEqual(change_index(ones, zeros), 1)
        self.assertAlmostEqual(change_index(ones, 2 * ones), 1 / 3)
        with self.assertRaises(ValueError):
            change_index(ones, zeros[:-1])

    def test_complete_windows(self):
        cuts, plan = scenario_plan(self.frame)
        n = len(self.frame)
        start = int(n * TRAIN) + int(n * VALID)
        self.assertEqual(len(plan), (n - start) // H)
        self.assertEqual(plan.start.iloc[0], self.frame.ds.iloc[start])
        self.assertTrue((plan.end - plan.origin == pd.Timedelta(days=1)).all())
        self.assertTrue((plan.origin.diff().dropna() == pd.Timedelta(days=1)).all())
        self.assertLess(cuts["median"], cuts["q75"])

    def test_no_observations_in_labels(self):
        base, expected = scenario_plan(self.frame)
        altered = self.frame[["ds", "nwp_globalirrad"]].copy()
        self.assertTrue(expected.equals(scenario_plan(altered)[1]))
        altered.loc[int(len(altered) * TRAIN):, "nwp_globalirrad"] = 0.0
        self.assertEqual(base, scenario_plan(altered)[0])

    def test_future_columns(self):
        _, plan = scenario_plan(self.frame)
        sample = as_forecast_data(self.frame).window(plan.origin.iloc[0], H).model_input()
        future = sample.future_covariates
        self.assertTrue(sample.actuals.empty)
        self.assertEqual(len(future), H)
        self.assertFalse(any(c == "y" or c.startswith("lmd_") for c in future))
        self.assertLess(sample.history.ds.max(), future.ds.min())
