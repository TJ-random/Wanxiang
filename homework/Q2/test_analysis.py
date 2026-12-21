import unittest

import numpy as np
import pandas as pd

from analyze import METHODS, SEGMENT, aligned_points, compare, lead_scores, worst_case
from windows_q2 import H, scenario_plan, station


class TestAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = station()
        _, plan = scenario_plan(cls.frame)
        x = plan.loc[plan.index.repeat(H), ["origin"]].reset_index(drop=True)
        x["lead"] = np.tile(np.arange(1, H + 1), len(plan))
        x["ds"] = x.origin + pd.to_timedelta(x.lead * 15, unit="min")
        truth = x.ds.map(cls.frame.set_index("ds").y)
        for i, method in enumerate(METHODS):
            x[method] = truth + (i + 1) * (x.lead % 2)
        cls.x = x

    def test_reject_bad_points(self):
        for bad in (self.x.iloc[1:], pd.concat([self.x, self.x.iloc[:1]]),
                    self.x.assign(AutoRidge=np.nan)):
            with self.assertRaises(ValueError):
                aligned_points(self.frame, bad)

    def test_metrics_and_scale(self):
        data = aligned_points(self.frame, self.x)
        scores, windows = compare(data)
        self.assertEqual(len(data), H * len(windows))
        part = scores[scores.model == METHODS[0]]
        np.testing.assert_allclose(part.mae, .5)
        np.testing.assert_allclose(part.rmse, np.sqrt(.5))
        self.assertEqual(part.points.iloc[0], part.points.iloc[1:].sum())
        for _, win in data.groupby("origin"):
            past = self.frame.loc[self.frame.ds <= win.origin.iloc[0], "y"].to_numpy()
            self.assertAlmostEqual(win.scale.iloc[0], np.abs(past[H:] - past[:-H]).mean())

    def test_case_cannot_cross_windows(self):
        x = self.x.copy()
        x.loc[H-SEGMENT:H-1, METHODS] += 10
        x.loc[H, METHODS] += 12
        data = aligned_points(self.frame, x)
        _, windows = compare(data)
        case = worst_case(data, windows)
        self.assertEqual(case.origin.nunique(), 1)
        self.assertEqual(case.focus.sum(), SEGMENT)
        self.assertEqual(case.loc[case.focus, "lead"].tolist(), list(range(H-SEGMENT+1, H+1)))

    def test_lead_bands_cover_the_same_data(self):
        data = aligned_points(self.frame, self.x)
        bands = lead_scores(data)
        for name in METHODS:
            part = bands[bands.model == name]
            self.assertEqual(part.points.sum(), len(data))
            self.assertEqual(part.first_lead.tolist(), list(range(1, H, 16)))
            self.assertAlmostEqual(part.mae.mean(), (data[name] - data.y).abs().mean())
