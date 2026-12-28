# 港城十车连环碰撞

在同一物理世界中重算十车碰撞和只移走一辆车的对照。原实验中，**两组车对车接触事件同为 25 次**，但仍在场的黄车与黑车再次接触晚了 **0.773 秒**，对向尾车在同一成片末帧相差 **9.42 米**。这两项变化提供了独立于被移走车辆自身接触的干预证据。

## 复跑

使用 Python 3.11、MuJoCo 3.4.0、NumPy 1.26.4。安装依赖后，求解和测试可完全离线运行。

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python pileup.py --write
```

`pileup.py` 在同一 MuJoCo 世界接入原始四车与六辆周边车，以 480 Hz 求解、96 Hz 记录。新增车前后各用两级串联滑轨。超过屈服位移后推进无应力位置，卸载后保留永久压缩。每辆新增车只屏蔽本车外吸能轨与本车主壳的内部接触。初始四车配置来自 `evidence/core-parameters.json`，其独立求解器随仓附带。

`--write` 将基线和仅删除 `a1` 的重算轨迹、接触摘要及生成的 MuJoCo XML 写入 `outputs/`。每车每个采样点依次记录位置 3 列、四元数 4 列、线速度 3 列、角速度 3 列、压缩 2 列、轮角 4 列和车体局部上轴的世界 Z 分量。接触间隔超过 90 毫秒时分段，段累计法向冲量超过 75 牛顿秒时计入事件。路径及力学量以国际单位制记录。

## 原实验结果

| 观测项 | 十车基线 | 移走 `a1` |
| --- | ---: | ---: |
| 接触事件 | 25 | 25 |
| 不重复的接触车对 | 11 | 9 |
| 涉及周边车的累计法向冲量 | 293,208.201 N·s | 182,430.079 N·s |
| 黄车和黑车在 5 秒后再次接触 | 6.48125 s | 7.25417 s |
| 永久压缩超过 15 毫米的车端 | 9 | 7 |

累计法向冲量下降 37.78%，包含原先施加于 `a1` 的接触。首个周边车接触在物理时间 5.400 秒，原四车求解在此前共比较 518 个样本，最大位置误差约 0.56 微米。末帧位移使用 [剪辑时刻映射](evidence/cut.json) 将第 479 帧换算为物理时间 9.0875 秒后插值。完整数字见 [历史摘要](evidence/pileup-summary.json) 和 [接触与时间轴](evidence/causality.json)。

## 失败、适用条件与下一步

[第一版](evidence/pileup-v0-failure.json)的永久压缩为零，部分车辆横向越界。后来一次内部自碰撞试算将永久压缩限制在 27.04 毫米。排除该自接触后，主解最大达到 0.52 米，部分车端触及行程上限。乘员舱仍是刚体，缺少车型材料、轮胎侧偏和焊点的实测标定。该求解适用于动画预演；碰撞安全和真实事故预测需要独立工程验证。原片的近景钣金、破口与玻璃表现未达到写实门槛。

跨模板待验证。取得另一处道路几何和有尺度的车身压溃数据后，可在固定机位复算先后顺序、横向越界、车身形变和移车干预。

## 主仓证据

[原始实验与影片](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-14-harbor-cascade) · [并排干预短片](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-14-harbor-cascade/outputs/control.mp4) · [求解器上游](https://github.com/AAAAyano206/epic-scene-replication/tree/main/skills/harbor-cascade)

[P3.3 · 甩尾和反打](p3-3/)

[P4.6 · 偏置追尾与有限时长接触](p4-6/)

[P5.5 · 三段结构与双向反馈](p5-5/)
