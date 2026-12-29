# 四支点车顶接触可微标定

用原始碰撞解记录的四根顶柱法向载荷，标定一组共享的刚度、屈服力、硬化和流动率。**1,440 Hz 子步方案的留出总压溃误差为 47.97 毫米，高于 120 Hz 平均载荷方案的 35.68 毫米**。候选曲线用于诊断，原四秒片继续使用父版硬接触解。

## 离线复核

Python 3.11。标定和快速复核使用 NumPy 与 PyTorch，复跑父版接触另需 MuJoCo 3.17.0。依赖安装完成后，全部命令仅使用仓内数据和 CPU。

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python programs/check.py
python programs/calibrate.py --force-rate 120
python programs/calibrate.py --force-rate 1440
deactivate

python3.11 -m venv .venv-replay
. .venv-replay/bin/activate
python -m pip install -r requirements-replay.txt
python programs/capture-substeps.py
deactivate

. .venv/bin/activate
python programs/check.py --reproduced outputs
```

第一条检查命令重算中心差分、两种载荷下的误差和 480 行输出，并对照历史归档。标定使用 900 步 Adam 和 300 次确定性无梯度搜索，可从头重建候选。接触回放在原正向求解器已有的法向力查询处采集 5,760 个子步，先核对冻结父版摘要，再写出轨迹。若要直接用新回放的载荷重跑标定，给 1,440 Hz 命令加上 `--substeps outputs/roof-loads-1440.csv`。

## 输入、预测与结果

- `data/states.csv` 是父版 Spindle 的 480 个 120 Hz 状态，含四个支点的位移、塑性量、平均法向力和左门旧伤。
- `data/roof-loads-1440.csv` 保存每个 120 Hz 窗口的 12 个子步。代理以子步载荷计算塑性增量，以窗口平均力计算弹性行程。每个支点独立递推塑性状态。
- 活动窗口按偶数 tick 拟合、奇数 tick 留出。1,440 Hz 两部分分别为 105 和 114 个窗口，划分覆盖同一镜头两次落顶。
- `evidence/roof-state-*.csv` 共 480 行，记录 `tick`、左门 `door_m`、四路总行程 `d0_m` 至 `d3_m`、四路塑性行程 `p0_m` 至 `p3_m` 与相对父版的平均位移差 `delta_mean_m`。左门逐值复制父版，tick 120 起水平不变。

| 载荷与算法 | 留出总压溃 RMSE | 留出塑性 RMSE | 最大绝对误差 |
| --- | ---: | ---: | ---: |
| 120 Hz · 自动微分 | 35.68 mm | 34.41 mm | 87.74 mm |
| 1,440 Hz · 自动微分 | 47.97 mm | 48.16 mm | 80.94 mm |
| 1,440 Hz · 无梯度搜索 | 48.03 mm | 48.18 mm | 87.09 mm |

均方根误差（Root Mean Square Error，RMSE）以毫米计。1,440 Hz 方案由初始参数的 53.32 毫米降至 47.97 毫米。梯度与中心差分的相对 L2 误差为 **3.39 × 10⁻⁹**。1,440 Hz 的两种优化器差约 0.06 毫米，原代码中两者的迭代次数分别为 900 和 300，无法据此比较同预算下的搜索效率。[120 Hz 记录](evidence/calibration-120.json) · [1,440 Hz 记录](evidence/calibration-1440.json) · [接触采集摘要](evidence/substep-capture.json)

## 可用范围与下一步

父版硬接触解提供拟合目标。代理压溃曲线尚未反馈到整车姿态、冲量或能量，也未使用同车型实验数据校准。它缺少支点间的载荷转移、接触力臂、几何屈曲和卸载刚度。奇偶留出只测同一段碰撞的插值，**跨模板待验证**。下一轮需先取得有尺度的单柱或顶压数据，再将可变支撑面送回硬接触求解，同时复核瞬间接触切换附近的梯度。

## 主仓证据

[原始 Forge 实验](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-23-forge/physics) · [四秒同步对照](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-23-forge/physics/outputs/physics-sync.mp4) · [Spindle 父版轨迹](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-23-spindle/free)
