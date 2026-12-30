# 同四秒 Cushion 旧门伤核验

**结论。** 旧伤属于近侧蓝车 **A 左后侧**。远侧车 **B 的右前角**是车间接触代理的对应部位。四档中 A 的门伤只在 **P111–114** 写入，P114 至 P479 完全冻结，基线幅度 **9.952482 mm**。渲染读取了同一标量，并沿左侧向车内压入。现有渲染掩膜以车身纵向 **+0.09 m** 为中心，求解代理的触点约在 **−1.16 至 −1.18 m**，因此**侧别、内凹方向和时间一致，纵向位置不一致**。现有主镜也无法连续看清这块左后侧旧伤。 [渲染收据](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/cushion/render.json) · [Retake 四秒对照](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-retake/physics.md)

## 车体方向与通道

车体 `+X` 朝前、`+Y` 朝左、`+Z` 朝上。侧别跟随车体翻转，使用坐标系和 FL/FR/RL/RR 映射，不按银蓝外观或画面左右定义。求解器在有正车间法向力时才可更新 `A.damage`。基线 `witness=0.645508`，受击点须满足 A 局部 `Y>0.45 m`、`X∈(−1.81,−0.09) m` 且车体顶轴竖向分量 `>0.9`。更新取历史最大值，新值由车间代理重叠量扣除 12 mm 后乘 0.46，上限 130 mm。该计算提供单一幅度，没有逐顶点钣金状态。 [接触和损伤条件](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/code/layer128.cpp#L432) · [轮序和左右](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/witness/witness.py#L15) · [基线配置](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/cushion/solve.json)

| 通道 | 实际含义 |
| --- | --- |
| `teacher[:,0:10]`、`teacher[:,10:20]` | 依次是 A、B 的窗首刚体位姿和四个轮转角。 |
| `teacher[:,20]` | A 的窗首累计门伤标量，单位米。B 没有独立门伤输出，求解函数也没有更新 `B.damage` 的路径。 |
| `teacher[:,21:25]`、`cap`、`surface` | A 的四组顶框永久量最大值、两车各 16 点永久量、两车各 16 点同刻总压缩。顶框数据不能用来定位门伤。 |
| `loads[:,3]`、`loads[:,13]`、`teacher[:,25]` | 前两个是同一个车间法向力窗峰值（N），逐值相等。后一个是该值的 32 位浮点副本。A/B 在同一个世界代理点受等大反向的完整接触力。三个标量没有记录力向或接触点。 |
| `duty[:,2]`、`duty_b[:,2]` | 同一正法向力按微步积分的窗冲量（N·s），两列逐值相等。Cushion 基线全窗各累计 **7,853.82 N·s**。 |

只取四次写入前的 **P110–113** 窗首位姿，按内核分离轴和接触代理公式回算。A 点位 `X=−1.180…−1.160 m`、`Y=+0.945…+0.965 m`，B 点位 `X=+1.865…+1.894 m`、`Y=−0.920…−0.917 m`。法向在 A 局部主要为 **−Y**，在 B 局部主要为 **+Y**。这是窗首几何复算。原包缺少每次写伤瞬间的微步接触点、局部方向和可见接触斑，不能据此指定精确门缝或材料受损边界。 [同点等大反向施力](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/code/layer128.cpp#L452) · [窗首与窗末出口](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/code/layer128.cpp#L489) · [运动包字段](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/code/model.py#L83)

## 冻结有多早

`P` 为零基 120 Hz 物理帧，载荷记在 `[P/120,(P+1)/120)`，状态取窗首。基线写入前一窗均有正峰力和正冲量。P109 首有车间载荷，P111 才首次写入门伤，P114（**0.950 s**）到达末值。余下 **366 帧**取值完全相同，P177–479 的历史监测窗内变化也为 **0 mm**。第二、三段车间正载 `[130,149)`、`[212,225)` 未引起追加，P182 绊轮和 P339 初顶载后也未增长或复位。 [基线运动包](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/cushion/motion.npz) · [历史旧伤检查](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/audit/check.py#L74)

| 窗首帧 | A 门伤 mm | 前窗车间法向峰值 kN | 前窗车间法向冲量 N·s |
| ---: | ---: | ---: | ---: |
| 111 | 4.872311 | 30.328 | 228.531 |
| 112 | 8.238441 | 25.756 | 190.542 |
| 113 | 9.726744 | 20.223 | 149.675 |
| 114 | 9.952482 | 15.847 | 116.558 |

4,800／9,600／19,200／38,400 Hz 四档的增长帧和冻结起点一致，末值依次为 **9.952482／9.952719／9.952838／9.952896 mm**，最大档差约 **0.000414 mm**。没有缩小帧，也没有缺少前一窗正载记录的增长帧。 [9,600 Hz](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/cushionx2/motion.npz) · [19,200 Hz](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/cushionx4/motion.npz) · [38,400 Hz](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/cushionx8/motion.npz)

## 渲染一致性与画面

- **数值链路一致。** `render.json` 的轨迹与主渲染脚本摘要均与本地对应文件相符。A 用完整行调用 `body`，`row[20]` 乘以固定 `displacements`，B 使用 10 列切片而跳过门伤分支。门伤在车体变换前施加，随车体翻转而保留。以 24 fps 每五帧取样时，F022 对应 P110 仍为零，F023 对应 P115 已取冻结幅度。 [形变入口](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/code/render.py#L145) · [双车分别调用](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/code/render.py#L219) · [引导抽样](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/code/guide.sh#L3)
- **形变位置偏前。** 仓库保留的 BA46 形变函数只对满足 `local lateral > 0.52 m` 且 `obj==3` 的左侧外壳点生效。纵向掩膜中心 **+0.09 m**，非零支撑区间 **(−1.05,+1.23) m**。将扫描坐标的形变向量代入渲染矩阵，仅有车身 **−Y** 的有效分量。在等高的合成侧板样点上，求解门区中心 **−0.95 m** 仅获得模板峰值的 **2.81%**，即基线冻结时约 **0.28 mm**。四个窗首代理触点的纵向坐标全落在该掩膜区间之外。约 **1.25–1.27 m** 的中心到代理点纵向偏差来自两种定位口径。收据没有记录被导入的 `orbit.py` 摘要。本轮对公开保留的函数复算，未逐点重载原 BA46 权重。 [BA46 形变函数](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-world/scan/code/orbit.py#L17) · [扫描坐标和分区](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-world/scan/code/parts.py#L3) · [渲染坐标矩阵](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/code/render.py#L76)
- **主镜可见性仍不可判。** 直接抽看 Cushion 的 P090、109、114、130、177、196、339、479。碰撞时主镜在 A 的右侧，P114 相机局部 `Y=−9.32 m`。预设左侧模板峰点即使忽略遮挡，P114 的几何投影位移也只有约 **0.57 px**，翻覆后所见边缘无法连续追踪成同一门板。该数值是合成样点的投影差。Retake 的 Full 盲审也未建立门板或触点跨帧对应。 [Cushion 原速](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/cushion/normal.mp4) · [相机投影](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/code/camera.py#L10) · [Full 侧碰基线](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-retake/baseline.md)

## 同四秒复核口径

只读复跑使用 `python3 -W error -B research/2026-12-30-contact/door.py`。脚本依赖 Python 和 NumPy，向标准输出报告四档状态、窗首代理点及渲染掩膜探针。要闭合空间一致性，需在写伤窗保留接触点和法向的 A 车体坐标，并用同一坐标定义左后门的形变锚点，再检查原速可见性。当前只确认一个全程锁存的标量，未重跑动力学或生成、未做实车校准及留出场景。跨模板待验证。 [审计脚本](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/door.py) · [Retake 验收要求](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-retake/criteria.md)
