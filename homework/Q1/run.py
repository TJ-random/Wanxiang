"""Run Wanxiang's PVOD example and extract the two individual models."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parents[1] / "packages" / "energy-expert"
RAW = HERE / "outputs"
RESULTS = HERE / "results"
MODELS = ["SeasonalNaive", "AutoRidge"]


def evaluate():
    subprocess.run(
        [sys.executable, "examples/pvod_models_pipeline.py", "dataset/PVOD/station00.csv",
         "--models", *MODELS, "--h", "96", "--step", "96", "--season-length", "96",
         "--context", "672", "--num-samples", "3", "--top-k", "2", "--output", str(RAW)],
        cwd=ENGINE, env=dict(os.environ, PYTHONPATH=str(ENGINE), LOKY_MAX_CPU_COUNT="1"),
        check=True,
    )


def export():
    RESULTS.mkdir(exist_ok=True)
    meta = json.loads((RAW / "selection.json").read_text(encoding="utf-8"))
    valid = pd.read_csv(RAW / "validation_scores.csv").sort_values(["mae", "model"])
    assert valid.model.tolist() == meta["selected_models"]
    valid.insert(0, "rank", [1, 2])
    valid.to_csv(RESULTS / "validation.csv", index=False)

    scores = pd.read_csv(RAW / "test_comparison_scores.csv").set_index("model").loc[MODELS]
    raw = pd.read_csv(RAW / "test_comparison_forecasts.csv", parse_dates=["origin", "ds"])
    keys = ["origin", "lead", "ds", "y"]
    points = raw[raw.model.isin(MODELS)].pivot(index=keys, columns="model", values="y_pred")
    points = points[MODELS].reset_index()
    assert len(points) == 32 * 96 and points.ds.is_unique
    assert (points.ds == points.origin + pd.to_timedelta(15 * points.lead, unit="min")).all()
    for model in MODELS:
        error = points[model] - points.y
        assert np.isfinite(error).all()
        np.testing.assert_allclose(
            [error.abs().mean(), np.sqrt((error ** 2).mean())],
            scores.loc[model, ["mae", "rmse"]].astype(float),
        )
    scores.to_csv(RESULTS / "test.csv")
    points.to_csv(RESULTS / "predictions.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    evaluate()
    export()
    from plot import plot
    plot()
