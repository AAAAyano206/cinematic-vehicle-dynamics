# 车辆部件局部坐标与损伤记忆

《双索》Rebar 四秒实验把门板旧伤、车顶多点压溃和火星附着到同一份物理时钟。这里可用历史状态重新计算部件变形与火星，并核对原片对应的数值证据。部件验证使用 **12 个原创示例顶点**，历史整车的原始网格与媒体通过主仓报告查阅。

## 已复核结果

| 证据 | 历史记录与复算 |
| --- | --- |
| 左门旧伤 | 门板永久凹陷 **198.6 毫米**。历史整车的 **3,839 个**局部顶点从采样 84 起连续 **396 次**摘要一致。独立示例以同一状态重算，旧伤局部坐标也连续 396 次相同，世界坐标随整车继续移动。 |
| 车顶 | 采样 198 首次承载约 **31.2 千牛顿**，之后短暂卸载，采样 237 起再次承载。四支点最大永久压缩约 **119.7 毫米**。示例四个接点复核总行程插值和永久量单调性。 |
| 火星出生 | 固定随机种子 **941** 重新得到全部 **1,355 个**出生记录，首个为采样 **198**（1.650 秒，约 F39.6），卸载出生 **0**。逐条对照支点载荷、位置和历史粒子表。 |
| 接地修正 | 原车历史诊断的最低高度从约 **−281.446 毫米**修至 **0.5 毫米**，右侧最大永久内收 **291.790 毫米**。该数值源于单向展示网格校正。 |

`tick` 是 120 赫兹状态索引，从 0 到 479。`F = tick / 5` 对应 24 帧每秒的主镜。部件局部坐标以米为单位，+X 向右，+Y 向前，+Z 向上。姿态四元数按 WXYZ 排列。

## 本地运行

只需 Python 3.11 和 NumPy。

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B verify.py
```

若要导出重算的粒子出生表，可将结果写到一个新文件。

```sh
work=$(mktemp -d)
python -B verify.py --particles "$work/particles.csv"
cmp data/particles.csv "$work/particles.csv"
```

本次在 macOS 以 Python 3.11.15、NumPy 2.4.6 离线通过。校验覆盖示例网格变形、历史局部摘要、接触门槛与全部粒子数值。导出的粒子 CSV 与历史文件逐字节相同。记录见 [离线验证](data/offline-verification.json)。

## 实现与证据

- `deformation.py` 提取 Rebar 的原始局部变形、部件选择和姿态变换。左门凹陷由 `door` 驱动，褶皱由解析包络生成，内板、把手及门框按部件联动，内衬按入侵包络退让。车顶由四支点总位移 `d0…d3` 插值，永久位移 `p0…p3` 已在总量内。先求局部顶点与法线，再应用刚体旋转和平移。
- `surface.py` 保留接地精修，将世界地面法向带回局部。右侧金属与配件记住新侵入内收量，轮胎和其他支承的余量按采样修正，旧伤顶点受保护。灯架使用自己的内收历史。
- `contacts.py` 复用历史火星模型。只在当前支点平均载荷超过 **500 牛顿**时发射，位置取该支点的加权世界坐标，起始高度下限 5 毫米。粒子寿命为 0.04 至 0.22 秒，承载结束后已产生的粒子可继续飞行到寿命结束。
- `data/` 包含实际求解的状态、接触表及项目产生的粒子表，另有历史整车顶点摘要、接地修正诊断和分帧可见性。可用 `fixture.example_body()` 了解局部网格接口，再把独立部件数据传给 `deformation.deform_tick()`。渲染端和原网格加载器未纳入导出。

## 负结果与重开条件

主镜从 **F30 至 F95** 的 66 帧看不到左门漆面，旧伤的保持要靠车体检查机位和局部坐标记录。两条历史模型重绘在 **F24** 的离地底盘画出错误火光。直接成像版移除了这团火光，F49 后可见接地火星，但翻滚仍显轻，车顶逐次屈服在主镜读不清，街景与漆面也有分离感。历史四秒联合验收未通过，**跨模板待验证**。

历史数值来自降阶碰撞体和独立屈服支点，展示网格接地修正没有回写动力学，轮胎旋转是里程近似。示例网格用于验证算法和坐标约束。实车材料标定、能看见门板和顶柱的第二机位以及新模板先行冻结，才适合复验承载与旧伤的可见性。

- [Rebar 完整实验、源码和数据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-23-rebar) · [四秒主镜](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-23-rebar/outputs/support.mp4) · [车体检查机位](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-23-rebar/outputs/nested-side-slow.mp4)
- [部件直接成像与双机位观察](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-23-rebar/physical.md) · [生成重绘失败记录](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-23-rebar/neural.md)

[P5.1 · 部件分区与原片回归](p5-1/)

[P5.3 · 旧伤锁定与反例](p5-3/)
