"""Fit the four Q2 candidates on the original Wanxiang rolling pipeline."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[key] = "1"

import json
import random
from hashlib import sha256
from importlib.metadata import version

import numpy as np
import pandas as pd

from windows_q2 import HERE, H, STATION, TRAIN, VALID, station, as_forecast_data, scenario_plan
from eneygyexpert.backtesting import SeasonalNaiveWindowModel
from eneygyexpert.pipeline import train_validation_test
from eneygyexpert.rolling_models import create_model
from eneygyexpert.rolling_models.report import save_pipeline_result
from eneygyexpert.tuning import GridTunedWindowModel, direct_ridge_grid

OUT = HERE / "results"


def candidates(frame):
    measured = tuple(c for c in frame if c.startswith("lmd_"))
    forecasts = tuple(c for c in frame if c.startswith("nwp_"))
    opts = dict(h=H, season_length=H, context_length=7 * H, num_samples=3)
    return [
        SeasonalNaiveWindowModel(H),
        create_model("AutoRidge", **opts),
        create_model("AutoLGBM", **opts),
        GridTunedWindowModel(
            direct_ridge_grid(
                historical_covariate_cols=measured,
                future_covariate_cols=forecasts,
                lags=(2, 4), context_lengths=(7 * H,), alphas=(0.1, 1.0),
                lower_bound=0,
            ),
            alias="DirectRidgeTuned", inner_h=H, inner_step_size=H, seasonality=H,
        ),
    ]


def describe_transform(transform):
    """The engine's repr includes process-specific addresses. Keep the actual parameters."""
    info = {"type": type(transform).__name__}
    if hasattr(transform, "differences"):
        info["differences"] = list(transform.differences)
    if hasattr(transform, "transformer"):
        info["function"] = transform.transformer.func.__name__
        info["inverse"] = transform.transformer.inverse_func.__name__
    return info


def main():
    random.seed(0)
    np.random.seed(0)
    frame = station()
    thresholds, plan = scenario_plan(frame)
    models = candidates(frame)
    names = [m.alias for m in models]
    print(f"Train / validation / test: {len(frame)} points, {len(plan)} test windows", flush=True)
    # Keep all four on test. Validation ranking never changes the comparison set.
    res = train_validation_test(
        as_forecast_data(frame), models, train_fraction=TRAIN, validation_fraction=VALID,
        h=H, step_size=H, seasonality=H, metric="mae", top_k=len(models),
    )
    raw = HERE / "outputs"
    save_pipeline_result(res, raw)
    meta = json.loads((raw / "selection.json").read_text(encoding="utf-8"))
    for name in ("AutoRidge", "AutoLGBM"):
        params = res.fixed_models[name].get_params()["mlf_init_params"]
        transforms = [describe_transform(t) for t in params.get("target_transforms") or []]
        meta["models"][name]["params"]["mlf_init_params"]["target_transforms"] = transforms
        meta["tuning_logs"][name][0]["best_config"]["mlf_init_params"]["target_transforms"] = transforms
    meta["station_sha256_lf"] = sha256(STATION.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    meta["scenarios"] = thresholds
    meta["versions"] = {pkg: version(pkg) for pkg in (
        "numpy", "scipy", "pandas", "scikit-learn", "mlforecast", "lightgbm", "optuna",
        "coreforecast", "utilsforecast", "matplotlib"
    )}
    meta["settings"] = dict(h=H, step=H, seasonality=H, train=TRAIN, validation=VALID,
                            metric="mae", top_k=len(models), seed=0, num_samples=3)
    # The engine also creates two ensembles. Only compare the four declared candidates.
    preds = pd.concat([res.test_results[name].forecasts for name in names])
    wide = preds.pivot(index=["origin", "lead", "ds"], columns="model", values="y_pred")
    wide = wide[names].reset_index()
    if (len(wide) != H * len(plan) or not np.isfinite(wide[names].to_numpy()).all()
            or not wide.origin.drop_duplicates().reset_index(drop=True).equals(plan.origin)):
        raise ValueError("Test origins or candidate predictions do not align")
    np.testing.assert_allclose(
        wide.SeasonalNaive, frame.set_index("ds").y.reindex(wide.ds - pd.Timedelta(days=1))
    )
    OUT.mkdir(exist_ok=True)
    scores = pd.concat([res.test_results[m].summary for m in names])
    validation = res.leaderboard.sort_values(["mae", "model"])
    for filename, data in (("validation", validation), ("test", scores), ("predictions", wide)):
        data.to_csv(OUT / f"{filename}.csv", index=False, float_format="%.12g", lineterminator="\n")
    (OUT / "experiment.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8", newline="\n",
    )
    print("Validation ranking:\n", validation.to_string(index=False))
    print("Test:\n", scores.to_string(index=False))


if __name__ == "__main__":
    main()
