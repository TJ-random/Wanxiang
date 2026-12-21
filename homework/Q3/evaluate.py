"""按时间回放学生包基线、消融实验和完整模型，误差单位为百分比。"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import baseline
import solution
from run import load


DAY = 96
FORECAST = ["site", "time", "capacity_mw", "nwp_ghi", "nwp_temp"]
METHODS = ["SeasonalNaive", "OriginalRidge", "NoHistory", "History1d",
           "NoVolatility", "NoTempAnomaly", "NoIntraday", "History7d"]


def ablations(model):
    """依次去掉天气判别中的波动率、温度异常或辐照度的日内校正。"""
    def without_evidence(column):
        # 令三类天气在该列的似然相同，归一化时该项抵消。
        mu, sd = (values.copy() for values in model["weather"])
        mu[:, column], sd[:, column] = 0.0, 1.0
        return {**model, "weather": (mu, sd)}

    # 保留日均水平和日照轮廓，去掉各时点相对日均值的校正。
    coef, scale = model["light"]
    no_intraday = {**model, "light": (coef * [1, 1, 0], scale)}
    return without_evidence(1), without_evidence(2), no_intraday


def score(train, block, step):
    model = solution.fit(train)
    ridge = baseline.fit(train)
    no_volatility, no_temp_anomaly, no_intraday = ablations(model)
    for site, frame in block.groupby("site"):
        for start in range(7 * DAY, len(frame), step * DAY):
            history = frame.iloc[start - 7 * DAY:start]
            target = frame.iloc[start:start + DAY]
            forecast = target[FORECAST]
            predictions = [
                history["power_mw"].to_numpy()[-DAY:],
                baseline.predict(ridge, history, forecast),
                solution.predict(model, history.iloc[:0], forecast),
                solution.predict(model, history.iloc[-DAY:], forecast),
                solution.predict(no_volatility, history, forecast),
                solution.predict(no_temp_anomaly, history, forecast),
                solution.predict(no_intraday, history, forecast),
                solution.predict(model, history, forecast),
            ]
            pred = np.stack(predictions)
            if pred.shape != (len(METHODS), DAY) or not np.isfinite(pred).all():
                raise ValueError("预测结果的形状或数值不符合评测要求")
            actual = target["power_mw"].to_numpy()
            capacity = target["capacity_mw"].to_numpy()
            errors = (np.abs(pred - actual) / capacity).mean(axis=1) * 100
            yield {"site": site, "date": forecast["time"].iloc[0].date(),
                   **dict(zip(METHODS, errors))}


def evaluate(data, mode="blocks"):
    """默认每 32 天重拟合一次，块内每 8 天构造一个互不重叠的样本。"""
    data = data.sort_values(["site", "time"])
    gaps = data.groupby("site")["time"].diff().dropna()
    if not gaps.eq(pd.Timedelta(minutes=15)).all():
        raise ValueError("各站记录应按 15 分钟连续排列")
    end = data["time"].max().normalize() + pd.Timedelta(days=1)
    rows = []
    if mode == "replay":
        # 留出最后 96 天，每站连续回放 12 个样本，整个期间只拟合一次。
        plan = [("replay", end - pd.Timedelta(days=96), end, 8)]
    else:
        plan = []
        for i in range(10, 0, -1):
            start = end - pd.Timedelta(days=32 * i)
            phase = "development" if i > 3 else ("check" if i > 1 else "default")
            step = 1 if mode == "daily" and i > 1 else 8
            plan.append((phase, start, start + pd.Timedelta(days=32), step))

    for phase, start, stop, step in plan:
        train = data[data.time < start]
        train_end = train.time.max().date()
        block = data[(data.time >= start) & (data.time < stop)]
        for result in score(train, block, step):
            rows.append({"phase": phase, "train_end": train_end, **result})
    return pd.DataFrame(rows)


def report(results):
    groups = list(results.groupby("phase", sort=False))
    earlier = results[results["phase"].isin(["development", "check"])]
    if earlier["phase"].nunique() == 2:
        groups.append(("development + check", earlier))

    for phase, part in groups:
        table = part.groupby("site")[METHODS].mean()
        table.loc["Mean"] = table.mean(axis=0)
        print(f"\n{phase}  |  n = {len(part)}  |  nMAE (%)")
        print(table.to_string(float_format=lambda v: f"{v:.6f}"))
        avg = table.loc["Mean"]
        gain = (1 - avg["History7d"] / avg["OriginalRidge"]) * 100
        wins = (part["History7d"] < part["OriginalRidge"]).sum()
        print(f"相对原始岭回归误差下降 {gain:.2f}%，改善 {wins}/{len(part)} 个样本")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["blocks", "daily", "replay"], default="blocks",
                        help="blocks 为分块验证，daily 为逐日验证，replay 为连续 96 天回放")
    parser.add_argument("--csv", type=Path, help="保存各场站、各预测日的 nMAE 百分数")
    args = parser.parse_args()
    results = evaluate(load(Path(__file__).with_name("train.csv")), args.mode)
    report(results)
    if args.csv:
        results.to_csv(args.csv, index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
