"""Rebuild scenario scores and choose the common high-error interval without refitting."""
import numpy as np
import pandas as pd

from windows_q2 import HERE, H, SCENES, scenario_plan, station

OUT = HERE / "results"
METHODS = ["SeasonalNaive", "AutoRidge", "AutoLGBM", "DirectRidgeTuned"]
SEGMENT = 8  # two hours of 15-minute observations


def aligned_points(frame, predictions):
    """Never silently drop a failed model, timestamp or partial window."""
    _, plan = scenario_plan(frame)
    expected = plan.loc[plan.index.repeat(H)].reset_index(drop=True)
    expected["lead"] = np.tile(np.arange(1, H + 1), len(plan))
    expected["ds"] = expected.origin + pd.to_timedelta(15 * expected.lead, "min")
    keys = ["origin", "lead", "ds"]
    joined = expected.merge(predictions, on=keys, how="left", validate="one_to_one")
    if len(predictions) != len(expected) or not np.isfinite(joined[METHODS]).all().all():
        raise ValueError("Predictions differ from the planned test grid")
    source = frame.set_index("ds")
    data = joined.join(source[["y", "nwp_globalirrad", "lmd_totalirrad"]], on="ds")
    data["previous_ghi"] = source.lmd_totalirrad.reindex(data.ds - pd.Timedelta(days=1)).values
    # Same expanding seasonal scale used in eneygyexpert.test_rolling.
    scale = source.y.diff(H).abs().expanding().mean()
    data["scale"] = data.origin.map(scale)
    if data.isna().any().any() or (data.scale <= 0).any():
        raise ValueError("Missing observations or invalid MASE scale")
    return data


def metrics(points):
    errors = points[METHODS].sub(points.y, axis=0)
    abs_err = errors.abs()
    by_window = abs_err.groupby(points.origin).mean()
    rows = pd.DataFrame({
        "mae": abs_err.mean(),
        "rmse": (errors ** 2).mean() ** 0.5,
        "mean_mase": abs_err.div(points.scale, axis=0).mean(),
        "bias": errors.mean(),
        "wins": by_window.eq(by_window.min(axis=1), axis=0).sum(),
    }).rename_axis("model").reset_index()
    return rows.assign(windows=len(by_window), points=len(points))


def compare(data):
    groups = [("all", data)] + [(s, data.loc[data.scene == s]) for s in SCENES]
    scores = pd.concat([metrics(g).assign(scene=s) for s, g in groups], ignore_index=True)
    if not np.isfinite(scores.mae).all():
        raise ValueError("A scenario has no data")
    abs_err = data[METHODS].sub(data.y, axis=0).abs()
    windows = data.groupby("origin")[["start", "end", "scene", "change"]].first()
    windows["ghi_mae"] = (data.nwp_globalirrad - data.lmd_totalirrad).abs().groupby(data.origin).mean()
    windows[METHODS] = abs_err.groupby(data.origin).mean()
    windows["mean_mae"] = windows[METHODS].mean(axis=1)
    return scores, windows.reset_index()


def worst_case(data, windows):
    # Highest 4-model average window MAE, then highest rolling 8-point mean.
    origin = windows.loc[windows.mean_mae.idxmax(), "origin"]
    case = data[data.origin == origin].reset_index(drop=True).copy()
    score = case[METHODS].sub(case.y, axis=0).abs().mean(axis=1)
    right = score.rolling(SEGMENT).mean().idxmax()
    case["focus"] = (case.index > right - SEGMENT) & (case.index <= right)
    return case


def diagnostics(data, windows, focus):
    """Quantify underprediction, clipping sensitivity and the role of NWP error."""
    forecasts = data[METHODS]
    clipped = data.copy()
    clipped[METHODS] = forecasts.clip(lower=0)
    adjusted, _ = compare(clipped)
    checks = adjusted[["scene", "model", "mae", "rmse"]].rename(
        columns={"mae": "clipped_mae", "rmse": "clipped_rmse"}
    )
    diagnostic = pd.DataFrame({
        "negative_points": (forecasts < -1e-8).sum(),
        "predicted_max": forecasts.max(),
        "ghi_error_spearman": windows[METHODS].rank().corrwith(windows.ghi_mae.rank()),
        "focus_pred_mean": focus[METHODS].mean(),
        "focus_mae": focus[METHODS].sub(focus.y, axis=0).abs().mean(),
    }).rename_axis("model").reset_index()
    return checks, diagnostic


def lead_scores(data):
    """Six four-hour bands. Each lead also has a fixed clock time at this station."""
    rows = []
    for band, group in data.groupby((data.lead - 1) // 16):
        error = group[METHODS].sub(group.y, axis=0)
        for name in METHODS:
            rows.append(dict(
                model=name, first_lead=16 * band + 1, last_lead=16 * (band + 1),
                points=len(group), mae=error[name].abs().mean(), bias=error[name].mean(),
                observed_mean=group.y.mean(), predicted_mean=group[name].mean(),
            ))
    return pd.DataFrame(rows)


def main():
    predictions = pd.read_csv(OUT / "predictions.csv", parse_dates=["origin", "ds"])
    data = aligned_points(station(), predictions)
    scores, windows = compare(data)
    official = pd.read_csv(OUT / "test.csv").set_index("model").loc[METHODS]
    actual = scores[scores.scene == "all"].set_index("model").loc[METHODS]
    cols = ["mae", "rmse", "mean_mase"]
    np.testing.assert_allclose(actual[cols], official[cols], rtol=1e-9)
    case = worst_case(data, windows)
    focus = case[case.focus]
    checks, diagnostic = diagnostics(data, windows, focus)
    for name, table in (("scenarios", scores), ("windows", windows), ("leads", lead_scores(data)),
                        ("clipping", checks), ("diagnostics", diagnostic),
                        ("case", case[["ds", "lead", "focus", "lmd_totalirrad", "nwp_globalirrad",
                                       "previous_ghi", "y", *METHODS]])):
        table.to_csv(OUT / f"{name}.csv", index=False, float_format="%.12g", lineterminator="\n")
    print(scores.round(5).to_string(index=False))
    print(diagnostic.round(5).to_string(index=False))
    print("Largest shared errors:\n", windows.nlargest(3, "mean_mae").round(4).to_string(index=False))
    print("Peak interval:\n", focus[["ds", "y", *METHODS, "lmd_totalirrad", "nwp_globalirrad",
                                    "previous_ghi"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
