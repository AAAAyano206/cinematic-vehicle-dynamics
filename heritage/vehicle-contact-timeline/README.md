# 车辆接触与事件时钟

同一物理解中，金库能否按顺序撞翻两辆车？在四秒侧挤镜头中，移开路墩后还会翻滚吗？这里保留两个原创动画实验的求解器、锁定数据及离线复核。两组数据分别采用各自的时钟和场景。

## 已复核结果

| 实验 | 设置 | 结果 |
| --- | --- | --- |
| Switchyard | 64 秒连续运行，13 个运动刚体，MuJoCo 以 240 赫兹积分，120 赫兹缓存 7,681 个采样 | 金库在 52.1667 秒、53.0583 秒直接撞到警车 8、9，冲量分别为 15,752.94、14,473.47 牛顿秒。警车 8 最后四轮着地，警车 9 最后倒扣。两索对警车的抽样最小净空 1.991 米。 |
| Spindle · 有路墩 | 4 秒，1,440 赫兹积分，120 赫兹缓存 480 个采样，路墩局部布景横坐标 5.96 米 | 侧挤 F12.0、绊轮 F13.2、首次落顶 F39.6。车门永久凹陷 198.6 毫米，车顶四支点中的最大永久压缩 119.7 毫米。第 240 至 475 个采样纵移 18.23 米。 |
| Spindle · 路墩移出车道 | 路墩横坐标改为 30 米，其余参数原样复跑 | 左门仍凹陷 193.2 毫米。绊轮及车顶接地事件均未出现，期末滚转约 0.01°，四个屋顶支点的永久压缩为零。 |

F 是 24 帧每秒成片时钟的等效帧号，允许小数。Spindle 用 12 个子步平均载荷，按历史约定将第 `tick` 行标为 `tick / 120` 秒和 `F = tick / 5`，该行位姿来自本采样区间末端。报告里的侧挤、绊轮、落顶窗口是载荷超过 500 牛顿的首末采样，中间可出现卸载。Switchyard 的 120 赫兹状态包含起始状态，事件按 240 赫兹求解子步记录。倾覆角用车辆上轴计算，累计滚转单独展开角度。

## 本地运行

离线复核只需 Python 3.11 和 NumPy。重新求解另需 MuJoCo 4.2.0、SciPy，以及 Switchyard 所需的 C++17 编译器。数据与求解均可在本地运行，软件依赖可按常规方式提前安装。

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B verify.py
```

如需重新积分，两组输出写入临时目录。macOS 使用下列动态库文件名，Linux 可将其替换为 `world.so`。

```sh
python -m pip install -r requirements-replay.txt
work=$(mktemp -d)
python -B -m spindle.replay "$work/spindle"
PYTHON=python bash switchyard/stunt/build.sh "$work/world.dylib"
python -B switchyard/stunt/replay.py "$work/world.dylib" "$work/switchyard"
python -B verify.py --spindle "$work/spindle" --switchyard "$work/switchyard"
```

复核脚本对 Switchyard 检查 **14 项**，包括锁定文件散列、直接碰撞、双车翻覆、索净空和状态连续性。异平台浮点差可能导致重新求解的散列不一致，仍可直接运行归档数据的检查。对 Spindle 比较事件顺序、滚转与变形，并逐子步确认未接触的部件没有塑性增量，松索张力为零。

本次以 Python 3.11.15、NumPy 2.4.6、SciPy 1.17.1 与 MuJoCo 4.2.0 在 macOS 离线验证。**Switchyard 的状态、事件和审计三个文件散列完全相同，14 项通过。Spindle 有无路墩两组各三张表解压后与实跑结果逐字节相同。** 摘要见 [离线验证记录](data/offline-verification.json)。

## 源码与数据

- `switchyard/stunt/world.cpp` 是连续求解核，`dispatch.json` 保存已选配置。Python 包装重建轨道控制、写出刚体状态和接触事件。保留历史公共场景和短窗求解辅助代码供追溯。
- `data/switchyard/state.npz` 保留原始归档。数组 `state` 为 `[7681, 13, 11]`，依次记位置、航向／俯仰／滚转、轮程、转向、损伤、受撞侧和速度。旋转约定为 `Rz(yaw) Rx(pitch) Ry(roll)`。事件的 `t`、`end` 为秒，接触点为米，冲量为牛顿秒。
- `spindle/solver.py` 保留实际使用的降阶求解。导出版固定零外加翻转力矩，并把出目录改为显式参数。24 帧每秒的等效事件与 120 赫兹状态共享采样索引。
- `data/spindle/` 分别保存两组状态、四支点接触表和 1,440 赫兹屈服事件。CSV 使用 gzip 压缩，解压不改原表。支点 `p0…p3` 是永久位移，`d0…d3` 是包含永久位移在内的总行程。Switchyard 的碰撞体压入与 Spindle 的降阶部件行程各按各自的物理定义解释。

## 负结果与重开条件

Switchyard 在弯中仍有牵引车与金库持续软接触，累计约 **88.0 千牛顿秒**，平面最大压入约 **170 毫米**。金库代理盒最低点一度在地面下约 **169 毫米**。索净空用每段 37 点复核。Spindle 的门板总行程超过软限位约 **9.7 毫米**，翻滚对质量与初值敏感，车身代理和支点参数未经实车校准。历史摄影引导中的旧伤轮廓斜率 **0.181**，超过 **0.15** 门槛，卸载时仍出现一次亮斑。四秒视觉联合验收未通过，**跨模板待验证**。

有独立初值、车辆材料标定或新道路模板后，可先冻结阈值重跑有无路墩的对照，再用同步双机位检查旧伤、首次接触、卸载和二次承载。

- [Switchyard 完整研究、场景及放映入口](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-17-switchyard) · [锁定动力学说明](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-17-switchyard/physics/README.md)
- [Spindle 完整研究](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-23-spindle) · [有无路墩原速并排](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-23-spindle/free/outputs/kerb.mp4) · [无辅助对照报告](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-23-spindle/free.md)

[P2.2 · 半车悬挂与轮荷](p2-2/)

[P3.1 · 急加速与制停](p3-1/)

[P4.5 · 侧向接触与分离](p4-5/)

[P4.5 · 侧碰复验](p4-5b/)

[P4.5 新触点与碎片](p5-sb/)

[P4.5 反向轮载复算](p5-sc/)

[P4.5 车门接触位置筛选](p5-sd/)

[P6.4 车门与前角反作用](p6-4/)

[P7 · 侧击后错开路缘、避免再次穿插](p7-inversion/)
