# Q2 · Comparing PV forecasting methods

杨至浩 ｜ [中文](README.md) ｜ [Report with charts, in Chinese](report.md)

Four methods share 32 rolling PVOD test windows. SeasonalNaive, AutoRidge and DirectRidgeTuned achieved the lowest MAE for small, medium and large changes in the forecast irradiance curves respectively.

## Reproduce

Run from `homework/Q2` in a complete checkout. The scripts use [station00.csv](../../packages/energy-expert/dataset/PVOD/station00.csv) and the local [Route B engine](../../packages/energy-expert). No Q3 data, GPU or API keys are required. The tested setup used Windows, CPython 3.13.5 and CPU. Use a separate virtual environment and install a Chinese font such as Microsoft YaHei or Noto Sans CJK SC for plotting.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python run.py
python analyze.py
python plot.py
```

Skip `run.py` to use the [saved predictions](results/predictions.csv). Running the workflow again replaces the corresponding results. Optionally run `python windows_q2.py` to check training quantiles and group sizes.

- The experiment uses the group's base revision `735601e`, 96 steps per window, and `top_k=4` to evaluate all four candidates. Python, NumPy and the MLForecast 1.0.2 Optuna sampler use seed 0. One featureless AutoRidge trial received an infinite loss. All selected forecasts are finite.
- See [settings](results/experiment.json), [validation](results/validation.csv), [test](results/test.csv) and [scenario scores](results/scenarios.csv). The analysis checks all 3,072 paired forecasts per method against the engine's MAE, RMSE and mean MASE and exports window, lead, case, clipping and error diagnostics in `results/`. Source timestamps and units are preserved.
- Charts go to `figures/`. Detailed engine exports and PDF/SVG copies stay in the local `outputs/` directory.
