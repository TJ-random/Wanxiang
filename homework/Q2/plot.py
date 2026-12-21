"""Render report plots from the published Q2 result tables only."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from analyze import HERE, OUT, METHODS, SCENES

INK = "#152F43"
MUTED = "#496175"
PALETTE = ["#64758C", "#0072B2", "#B05388", "#008566"]
NAMES = ["小变化", "中变化", "大变化"]


def style():
    available = {f.name for f in font_manager.fontManager.ttflist}
    fonts = ["Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC",
             "WenQuanYi Zen Hei", "SimHei", "Arial Unicode MS"]
    font = next((f for f in fonts if f in available), None)
    if not font:
        raise RuntimeError("Install a Chinese font such as Noto Sans CJK SC, then retry.")
    plt.rcParams.update({
        "font.family": font, "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#CBD6DF",
        "axes.spines.right": False, "axes.spines.top": False, "axes.spines.left": False,
        "axes.unicode_minus": False, "axes.axisbelow": True, "grid.color": "#E1E8ED",
        "grid.linewidth": .6, "xtick.major.size": 0, "ytick.major.size": 0,
        "pdf.fonttype": 42, "svg.fonttype": "none", "legend.frameon": False,
    })


def header(fig, title, note):
    h = fig.get_figheight()
    fig.text(.032, 1 - .09 / h, title, va="top", weight="bold", size=13)
    fig.text(.032, 1 - .36 / h, note, va="top", color=MUTED, size=8.5)


def scenarios():
    df = pd.read_csv(OUT / "windows.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.18), sharey=True)
    fig.subplots_adjust(left=.195, bottom=.2, top=.70, right=.968, wspace=.15)
    header(fig, "按相邻两天的辐照度预报变化比较预测误差",
           "圆点代表单个窗口的 MAE，菱形和数字给出组均值。每列底色标出均值最低的方法。")
    limit = df[METHODS].max().max() * 1.06
    for ax, scene, label in zip(axes, SCENES, NAMES):
        sub = df[df.scene == scene]
        winner = np.argmin(sub[METHODS].mean().to_numpy())
        ax.axhspan(winner - .47, winner + .47, color="#E3F3ED", zorder=-2)
        ax.set_title(f"{label}  ·  {len(sub)} 窗", size=9.5, pad=7, weight="bold")
        for i, (name, color) in enumerate(zip(METHODS, PALETTE)):
            values = sub[name].to_numpy()
            ax.scatter(values, i + np.linspace(-.15, .15, len(values)), color=color,
                       s=13, alpha=.52, edgecolor="none")
            ax.scatter(values.mean(), i, color=color, marker="D", s=38,
                       edgecolor="white", linewidth=.7, zorder=4)
            ax.text(values.mean(), i + .24, f"{values.mean():.3f}", size=8,
                    color=INK, weight="bold", ha="center", va="top")
        ax.set(xlim=(-.09, limit), ylim=(3.57, -.45), yticks=range(4), yticklabels=METHODS,
               xticks=np.arange(0, limit, .5))
        ax.tick_params(labelsize=8)
        ax.grid(axis="x")
    fig.text(.58, .032, "平均绝对误差 MAE（功率原值，越低越好）", ha="center", size=8.5, color=MUTED)
    return fig


def leads():
    df = pd.read_csv(OUT / "leads.csv")
    matrix = df.pivot(index="model", columns="first_lead", values="mae").loc[METHODS]
    fig, ax = plt.subplots(figsize=(7.2, 2.97))
    fig.subplots_adjust(left=.20, right=.869, top=.765, bottom=.21)
    header(fig, "各预测时段的功率误差", "每格包含 32 个窗口 × 16 个采样点。绿框标出该列 MAE 最小值，按未舍入值比较。")
    im = ax.imshow(matrix, aspect="auto", cmap="Blues", vmin=0, vmax=matrix.values.max())
    for j, col in enumerate(matrix.columns):
        winners = np.isclose(matrix[col], matrix[col].min(), atol=1e-8, rtol=0)
        for idx in np.flatnonzero(winners):
            ax.add_patch(Rectangle((j-.47, idx-.47), .94, .94, fill=False, lw=1.4, edgecolor="#008566"))
        for i, value in enumerate(matrix[col]):
            ax.text(j, i, f"{value:.3f}", ha="center", va="center", size=9,
                    color="white" if value > .57 * im.norm.vmax else INK)
    ax.set(xticks=range(len(matrix.columns)), xticklabels=[f"{x}–{x+15}" for x in matrix.columns],
           yticks=range(4), yticklabels=METHODS, xlabel="预测步数（每步 15 分钟）")
    ax.tick_params(labelsize=8)
    ax.spines["bottom"].set_visible(False)
    cax = fig.add_axes([.893, .21, .015, .555])
    bar = fig.colorbar(im, cax=cax)
    bar.ax.set_title("MAE", fontsize=8, pad=6)
    bar.ax.tick_params(labelsize=8)
    return fig


def example():
    df = pd.read_csv(OUT / "case.csv", parse_dates=["ds"])
    left, right = df.index[df.focus][[0, -1]]
    start, stop = df.ds.iloc[left], df.ds.iloc[right]
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(7.2, 4.88))
    fig.subplots_adjust(left=.102, right=.958, top=.772, bottom=.134, hspace=.52)
    header(fig, "高误差窗口中的辐照度与功率",
           f"阴影为 {start:%Y-%m-%d %H:%M}–{stop:%H:%M} 的 8 个采样点，时间沿用 PVOD 原始记录。")
    for ax in (top, bottom):
        ax.axvspan(left-.5, right+.5, color="#FDE8BC", alpha=.85, lw=0, zorder=-2)
        ax.grid(axis="y")
        ax.tick_params(labelsize=8)
        ax.set_xlim(0, len(df)-1)
    top.plot(df.lmd_totalirrad, color=INK, lw=1.65, label="辐照度实测")
    top.plot(df.nwp_globalirrad, color="#C75500", lw=1.25, ls="--", label="当日预报")
    top.plot(df.previous_ghi, color=PALETTE[0], lw=1.15, ls=":", label="前一天实测")
    top.set_ylabel("辐照度原值", fontsize=8.5)
    bottom.plot(df.y, color=INK, lw=1.75, label="实测功率", zorder=4)
    for method, color, line in zip(METHODS, PALETTE, ("--", "-.", ":", "-")):
        bottom.plot(df[method], color=color, lw=1.3, ls=line, label=method)
    bottom.set_ylabel("功率原值", fontsize=8.5)
    for ax, n in ((top, 3), (bottom, 5)):
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.026), ncol=n, fontsize=7.7,
                  borderaxespad=0, columnspacing=1.1, handlelength=2.1, handletextpad=.4)
    ticks = [0, 12, 25, 37, 49, 61, 73, 85, 95]
    bottom.set_xticks(ticks, [df.ds.iloc[i].strftime("%m-%d\n%H:%M" if i in (0, 25) else "%H:%M")
                              for i in ticks])
    return fig


def main():
    style()
    figures = HERE / "figures"
    vectors = HERE / "outputs" / "vectors"
    for directory in (figures, vectors):
        directory.mkdir(exist_ok=True, parents=True)
    for name, make in (("scenarios", scenarios), ("leads", leads), ("case", example)):
        fig = make()
        fig.savefig(figures / f"{name}.png", dpi=320)
        for fmt in ("pdf", "svg"):
            fig.savefig(vectors / f"{name}.{fmt}")
        plt.close(fig)


if __name__ == "__main__":
    main()
