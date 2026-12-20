"""Label Route B test windows using only archived irradiance forecasts."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parents[1] / "packages" / "energy-expert"
STATION = ENGINE / "dataset" / "PVOD" / "station00.csv"
sys.path.insert(0, str(ENGINE))

from examples.pvod_split_pipeline import load_station
from eneygyexpert.data import ForecastData

H = 96
TRAIN, VALID = 0.6, 0.2
SCENES = ("low", "middle", "high")


def station():
    """Use exactly the same de-duplication and gap handling as the PVOD example."""
    frame = load_station(str(STATION))
    frame["unique_id"] = "PVOD"
    return frame


def as_forecast_data(frame):
    measured = tuple(c for c in frame if c.startswith("lmd_"))
    forecast = tuple(c for c in frame if c.startswith("nwp_"))
    return ForecastData(
        frame, "15min",
        historical_covariate_cols=measured + forecast,
        future_covariate_cols=forecast,
        future_covariates=frame[["unique_id", "ds", *forecast]],
    )


def change_index(previous, current):
    """Symmetric L1 distance between two consecutive nonnegative NWP curves."""
    x, y = np.asarray(previous, dtype=float), np.asarray(current, dtype=float)
    if x.shape != (H,) or y.shape != (H,):
        raise ValueError("Expected two complete 96-point horizons")
    if not np.isfinite([x, y]).all() or min(x.min(), y.min()) < 0:
        raise ValueError("Irradiance forecasts must be finite and nonnegative")
    total = x.sum() + y.sum()
    return float(np.abs(x - y).sum() / total) if total else 0.0


def scenario_plan(frame):
    """Return training-only quantiles and one label per complete test origin."""
    train_n = int(len(frame) * TRAIN)
    test_start = train_n + int(len(frame) * VALID)
    ghi = frame["nwp_globalirrad"].to_numpy()
    times = pd.DatetimeIndex(frame["ds"])
    if not times.equals(pd.date_range(times[0], periods=len(times), freq="15min")):
        raise ValueError("Expected an ordered, gap-free PVOD grid")

    def change_at(start):
        return change_index(ghi[start-H:start], ghi[start:start+H])

    # Match the test clock time, even when a horizon straddles midnight.
    train_starts = range(test_start % H + H, train_n - H + 1, H)
    changes = np.array([change_at(s) for s in train_starts])
    if not len(changes):
        raise ValueError("No complete training pairs")
    cuts = np.quantile(changes, [0.50, 0.75])
    starts = np.arange(test_start, len(times) - H + 1, H)
    values = np.array([change_at(s) for s in starts])
    plan = pd.DataFrame({
        "origin": times[starts - 1], "start": times[starts], "end": times[starts + H - 1],
        "change": values, "scene": np.array(SCENES)[np.searchsorted(cuts, values, side="left")],
    })
    return {"train_pairs": len(changes), "median": cuts[0], "q75": cuts[1]}, plan


if __name__ == "__main__":
    df = station()
    thresholds, windows = scenario_plan(df)
    print("PVOD:", len(df), df.ds.min(), df.ds.max())
    print(thresholds)
    print(windows.groupby("scene").change.agg(["size", "min", "max"]).reindex(SCENES))
