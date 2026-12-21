"""Plot the first complete test window from the exported predictions."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent


def plot():
    points = pd.read_csv(HERE / "results/predictions.csv", parse_dates=["ds"])
    day = points[points.origin == points.origin.iloc[0]]
    fonts = font_manager.get_font_names()
    font = next(f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC",
                            "Source Han Sans SC", "SimHei") if f in fonts)
    plt.rcParams.update({"font.family": font, "axes.unicode_minus": False, "font.size": 11})
    fig, (ax, err) = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                                  gridspec_kw={"height_ratios": [2.6, 1]})
    fig.subplots_adjust(left=.09, right=.97, bottom=.13, top=.82, hspace=.18)
    fig.text(.09, .925, "光伏功率滚动预测  |  首个测试窗口", fontsize=18, weight="bold")
    fig.text(.09, .865, f"PVOD station00    {day.ds.iloc[0]:%Y-%m-%d %H:%M}  —  "
             f"{day.ds.iloc[-1]:%Y-%m-%d %H:%M}    ·    96 个采样点", color="#475569")
    ax.plot(day.ds, day.y, color="#162e46", lw=2.6, label="实测功率")
    for name, color, style in [("SeasonalNaive", "#c35218", "--"), ("AutoRidge", "#008477", "-")]:
        ax.plot(day.ds, day[name], color=color, lw=1.9, ls=style, label=name)
        error = (day[name] - day.y).abs()
        err.plot(day.ds, error, color=color, lw=1.7, ls=style)
        print(name, "window MAE", error.mean(), "max error", error.max(), day.ds[error.idxmax()])
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 1.27), ncol=3)
    ax.set_ylabel("功率（原始单位）")
    err.set_ylabel("绝对误差")
    err.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 3)))
    err.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    for panel in (ax, err):
        panel.spines[:].set_visible(False)
        panel.grid(color="#dce4ea", linewidth=.7)
        panel.set_axisbelow(True)
        panel.tick_params(length=0, pad=7)
        panel.set_xlim(day.ds.iloc[0], day.ds.iloc[-1])
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures/window.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    plot()
