# 第二题 · 比较预测方法并分析误差

杨至浩 ｜ [实验报告与图表](report.md) ｜ [English](README.en.md)

四种方法在同一批 32 个 PVOD 测试窗口上滚动预测。以 MAE 衡量，小变化组由 SeasonalNaive 领先，中变化组由 AutoRidge 领先，大变化组由 DirectRidgeTuned 领先。变化程度由相邻两天的总辐照度预报曲线计算。

![各模型的逐窗误差与组均值](figures/scenarios.png)

## 复现

在完整仓库的 `homework/Q2` 目录执行下列命令。数据来自 [station00.csv](../../packages/energy-expert/dataset/PVOD/station00.csv)，引擎位于 [packages/energy-expert](../../packages/energy-expert)。无需第三题的训练文件、GPU 或 API 密钥。

测试环境为 Windows、Python 3.13.5、CPU。建议使用独立虚拟环境，在激活后运行以下命令。绘图需系统安装微软雅黑、思源黑体或 Noto Sans CJK SC 等中文字体。

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python run.py
python analyze.py
python plot.py
```

若只核验表格和复绘，安装依赖后可跳过 `run.py`，直接使用已提交的 [逐点预测](results/predictions.csv)。从零运行会重新生成对应结果。

| 步骤 | 主要产物 |
|---|---|
| `python windows_q2.py`（可选） | 核对训练期分位数及三组窗口数量 |
| `python run.py` | [参数和划分](results/experiment.json)、[验证排名](results/validation.csv)、[测试指标](results/test.csv)、逐点预测 |
| `python analyze.py` | [场景表](results/scenarios.csv)、[逐窗误差](results/windows.csv)、[分步统计](results/leads.csv)、[案例数据](results/case.csv)、[负值处理](results/clipping.csv)、[误差诊断](results/diagnostics.csv) |
| `python plot.py` | `figures/` 中的三张 PNG 及本地 `outputs/vectors/` 中的 PDF 和 SVG |

## 复核要点

- 基于小组仓库起始版本 `735601e`，复用 [路线 B 多模型示例](../../packages/energy-expert/examples/pvod_models_pipeline.py) 的滚动流程。为保留四个单模型，设置 `top_k=4`。引擎另存的完整文件位于本地 `outputs/`。
- Python 与 NumPy 种子均为 0，MLForecast 1.0.2 内置 Optuna 采样器使用种子 0。AutoRidge 的一组搜索配置未生成特征，MLForecast 将该候选计为无穷大并排除，最终模型的全部预测均为有限值。
- 每个模型需覆盖相同的 3,072 点。分析脚本按起点、步数和目标时间对齐预测，复算 MAE、RMSE、平均 MASE 并与引擎结果核对。时间与数值单位沿用 PVOD 源文件。
