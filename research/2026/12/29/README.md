# 车辆运动与接触 · 12 月 29 日

[实测](summary.md) · [决策](decisions.md) · [接力](next.md) · [输入与版本](manifest.json) · [跨仓记录](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026/12/29)

双车求解器产生 480 个采样时刻和接触记录。车顶塑性最大约 16 毫米，尚无同车实测标定。

![检视帧](eight.jpg)

[绊轮几何复查](wheel_gap.py) · [主仓同刻画面与数值](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-refit/preflight)。先按主仓复跑说明取出实际胎面，固定轨迹比较原坐标与仅改轮轴纵坐标两种摆放。求解器和历史成片未改动。

[有限宽度接触实验](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-tire) · [胎面](../../../../cinematic_vehicle_dynamics/tread.py) · [表面输出](../../../../cinematic_vehicle_dynamics/footprint.py)。默认入口仍为历史单点模型。

[四秒簧下质量与接触](../../../../experimental/suspension/)。三档频率末帧滚转趋同，前轮仍穿入，研究分支被否决。
