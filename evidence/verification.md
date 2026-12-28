# 导出复核

Python 3.11.15，Apple Silicon。标定使用 NumPy 2.3.5、PyTorch 2.15.0，正向接触回放使用 NumPy 2.2.6、MuJoCo 3.17.0。

- `python -B programs/calibrate.py --force-rate 120` 和 `--force-rate 1440` 完整复跑，各执行 900 步 Adam 与 300 次无梯度搜索。自动微分的留出总压溃 RMSE 分别为 35.676280 和 47.973145 毫米。
- `python -B programs/capture-substeps.py` 成功复算 5,760 个接触子步，冻结父版摘要一致。
- `python -B programs/check.py --reproduced outputs` 通过 **3/3**，复算的两组候选状态、三种优化对照指标及完整子步载荷与历史归档一致。
- 此处复核物理记录、自动微分和优化。四秒片使用主仓的历史证据。
