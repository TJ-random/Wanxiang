# 第一题 · 复现 Agentic Workflow

**AutoRidge 在验证集排名第一，测试 MAE 比 SeasonalNaive 低 6.00%，RMSE 低 10.13%。** 两种模型在同一批 32 个测试窗口上各预测 3,072 点。按单窗 MAE 比较，AutoRidge 在 18 窗领先。RMSE 的相对降幅更大，说明对较大偏差加重惩罚时，AutoRidge 的整体优势更明显。

| 验证排名 | 方法 | 验证 MAE | 验证 RMSE | 验证平均 MASE | 测试 MAE | 测试 RMSE | 测试平均 MASE |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | AutoRidge | 0.499290 | 0.961381 | 1.972805 | 0.350358 | 0.697265 | 1.178954 |
| 2 | SeasonalNaive | 0.508167 | 1.031854 | 2.000066 | 0.372719 | 0.775818 | 1.257609 |

[验证排名](results/validation.csv) · [测试指标](results/test.csv) · [实测与逐点预测](results/predictions.csv)

## 首个测试窗口

![首个测试窗口的实测功率、两种预测及绝对误差](figures/window.png)

以 2019-05-11 17:30 为预测起点。两条预测曲线都抓住了功率升降的大致时段，却没有跟上实测功率的多次骤降。5 月 12 日 05:30，实测值仅为 0.2461，SeasonalNaive 和 AutoRidge 分别预测为 3.7758 和 3.9211，两者均在此时出现本窗最大绝对误差。AutoRidge 在这一点偏差更大，但全窗 MAE 为 0.6989，略低于 SeasonalNaive 的 0.7032。两种模型均依赖过去的功率周期，缺少直接反映本窗辐照变化的输入。

## 复现方法

小组账号 [TJ-random](https://github.com/TJ-random) · [小组 Fork](https://github.com/TJ-random/Wanxiang) · [实验版本 2914b26](https://github.com/TJ-random/Wanxiang/tree/2914b26ec9e0e2cae1bd8174e06bf30cabe42cd8) · 第一题复现与评测 SamTur-Mas

在完整仓库的 `homework/Q1` 目录中用 Windows 11、CPython 3.12.10、CPU 运行。绘图使用微软雅黑，也可使用 Noto Sans CJK SC。主要依赖版本见 [requirements.txt](requirements.txt)。

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python run.py
```

[run.py](run.py) 调用路线 B 的 [官方脚本](../../packages/energy-expert/examples/pvod_models_pipeline.py)，从仓库读取 [station00.csv](../../packages/energy-expert/dataset/PVOD/station00.csv)。脚本保留工作流原始输出到本地 `outputs/`，从中提取两个单模型，核对验证排名、预测时间和测试误差，再绘制首窗。若只需复绘，使用同一环境执行 `.\.venv\Scripts\python plot.py`。引擎在 `packages/energy-expert` 下执行的等价命令为（将该目录加入 PYTHONPATH）：

```powershell
$env:PYTHONPATH = $PWD.Path
python examples/pvod_models_pipeline.py dataset/PVOD/station00.csv --models SeasonalNaive AutoRidge --h 96 --step 96 --season-length 96 --context 672 --num-samples 3 --top-k 2 --output ../../homework/Q1/outputs
```

## 从观测到预测

[数据读取函数](../../packages/energy-expert/examples/pvod_split_pipeline.py) 将 date_time、power 分别映射为时间 ds 和目标 y。原始 28,896 行按时间排序，同一时间戳保留第一条。两处缺口共缺 97 点，取最后一个缺口后的连续区间，共 15,802 点，无插值。按 60%、20%、剩余部分顺序划分。

| 区间 | 起止时间（原始时间戳） | 点数 | 完整评测窗口 |
|---|---|---:|---:|
| 训练 | 2018-12-31 01:30 至 2019-04-08 19:30 | 9,481 | 91 个内层窗口 |
| 验证 | 2019-04-08 19:45 至 2019-05-11 17:30 | 3,160 | 32 |
| 测试 | 2019-05-11 17:45 至 2019-06-13 15:45 | 3,161 | 32 |

每 15 分钟记录一次功率。以最后可见时刻 t 为起点，一次预测 t 后 96 点，再前移 96 点。每个窗口覆盖 24 小时，可跨自然日。验证和测试尾部分别剩余 88、89 点，均不足一窗，不进入该阶段评分。测试最后一个计分点为 2019-06-12 17:30。

预测时可见截至 t 的功率和历史气象观测（`lmd_*`）。工作流将 `nwp_*` 作为可提前获得的气象预报。未来实测功率和实测气象不进入预测。两种模型实际都只从历史功率提取预测信息。

- **SeasonalNaive** 固定周期为 96，直接复制前一天相同时刻的功率，即第 h 步预测为 y(t+h−96)，h 从 1 到 96。无需调参。
- **AutoRidge** 用带 L2 惩罚的线性回归预测变换后的功率，再逆变换回原尺度。滚动预测使用最近 672 点（7 天）作为上下文，拟合时使用该阶段开始前的全部历史。

### 训练、选择与测试

[工作流](../../packages/energy-expert/eneygyexpert/pipeline.py) 只在训练段内搜索 AutoRidge 配置。MLForecast 1.0.2 使用 Optuna 的 TPE 采样器，种子为 0。抽取 3 组配置，按 96 步滚动交叉验证，首轮拟合前缀为 745 点（9,481 − 91 × 96），逐窗扩展并重新拟合，以内层 MAE 最小为准。三次得分依次为 0.223875、正无穷、0.213670。第二组未生成特征，按 MLForecast 规则排除。最终选择滞后 96 步、先做 1 步和 96 步差分再标准化、无截距、正则化系数 4.562047 的配置。

验证开始前按选定配置在训练集上拟合，按验证 MAE 由低到高排名。保留前两名（top_k=2）以便在同一测试集上比较。测试开始前固定超参数，用训练和验证的全部 12,641 点重新拟合一次。[滚动评测](../../packages/energy-expert/eneygyexpert/test_rolling.py) 在每个阶段内冻结权重，前一窗口已经观测到的功率可用于下一窗口，不用测试误差重新选模。

MAE 为全部计分点的平均绝对误差，RMSE 为均方误差的平方根，对大偏差更敏感。逐窗 MASE 将该窗 MAE 除以预测起点前全部可见历史中相隔 96 点的平均绝对差，再对各窗取算术平均。MASE 大于 1 表示按历史尺度归一化后平均误差超过 1，比较同一测试期的两种方法时直接看表中同列指标。

## 局限

[数据说明](../../packages/energy-expert/dataset/PVOD/README.md) 未指定时区、功率单位和装机容量。图表沿用文件时间和功率原值，MAE、RMSE 与功率同单位，MASE 无量纲。结果限于 station00 的连续样本段，无法据此推断其他场站的表现或气象预报带来的增益。
