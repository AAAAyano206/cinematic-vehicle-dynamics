# 车辆运动与接触 · 12 月 29 日

[反例搜索 · 全域删项](counter/)　低激励能查出离面失稳，全域删项新增56题末速度方向错误，冻结局部作用域对照

[竞争机制 · 独立否决](rival/)　首代离面发散，末代相对冻结和随机严胜均为零；保留反例，不晋级

[逐次测量 · 独立否决](adapt/)　35臂复核一致，34/48次力响应未转化为严格事件收益，保留六项对照

[主动干预 · 独立否决](probe/)　新系统三代严格通过0、1、0格。逐次学习在已开题诊断中取得29/48次力响应，未获晋级

[六系统接触事件研究](events/)　卸载、分离、回弹和再接触逐格核验。三种提案均未通过连续继承验证，不替换物理基线。

[实测](summary.md) · [决策](decisions.md) · [接力](next.md) · [输入与版本](manifest.json) · [跨仓记录](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026/12/29)

双车求解器产生 480 个采样时刻和接触记录。车顶塑性最大约 16 毫米，尚无同车实测标定。

![检视帧](eight.jpg)

[绊轮几何复查](wheel_gap.py) · [主仓同刻画面与数值](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-refit/preflight)。先按主仓复跑说明取出实际胎面，固定轨迹比较原坐标与仅改轮轴纵坐标两种摆放。求解器和历史成片未改动。

[有限宽度接触实验](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-tire) · [胎面](../../../../cinematic_vehicle_dynamics/tread.py) · [表面输出](../../../../cinematic_vehicle_dynamics/footprint.py)。默认入口仍为历史单点模型。

[四秒簧下质量与接触](../../../../experimental/suspension/)。三档频率末帧滚转趋同，前轮仍穿入，研究分支被否决。

[四秒悬架实验](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-suspension) · 四个有质量的轮组、弹塑性支座、轮辋限位与车顶反馈。副车仅平面增量，前轮穿入，转向留出未全部满足滑行要求。首轮与第二轮使用本仓实验内核，第二轮加记子步受力时间。

[四秒全程双车实验](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-register) · 八个惯性轮心、两车全程自由刚体与扫描顶盖承力。第二轮加局部接触、横向限位与频率复测。轮心仍偏出 544 mm。单轴冲量探针未用于出片。 P1 退回，跨模板待验证。

[四秒摄影纠偏 · Cosmos](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-reframe)　从三个频率档的原始近车轮心重算峰值和单帧增量。右前轮偏移均超 519 mm，原始 Spring 只作时序对照。 [配套证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-reframe/gate/spring.json)。P1 退回，跨模板待验证。

[四秒摄影纠偏 · H3](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-reframe)　将 Spring 的 F184 前轮受力和 F309 顶载同输出对时。H3 的墩与胎投影相交在参考受力之后，禁止用画面重合替代力学验证。 [配套证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-reframe/gate/spring.json)。P1 退回，跨模板待验证。

[四秒摄影纠偏 · Timing](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-reframe)　对照右前轮与四顶点投影和原始合力时钟。原运动仍有 520 mm 轮心偏差，最低支点只是估计，未证明各角载荷或接触位置。 [配套证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-reframe/gate/events.json)。P1 退回，跨模板待验证。

[四秒轮端与顶载 · Joint](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled)　轮端与顶载耦合，四频倒扣承重位移 22.327–22.328 米。轮辋实体仍入墩，未标定材料。 [配套证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled/audit/solid.md)。P1 退回，跨模板待验证。

[四秒轮端与顶载 · Field](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled)　硬限位与渐进胎壁实测。第三档翻不到底，保留频率反例。 [配套证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled/search/log22.jsonl)。P1 退回，跨模板待验证。

[四秒轮端与顶载 · Load](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled)　轮辋硬限位冲量分层与车顶屈服反事实测试。Cushion 倒扣承重 22.10 米，顶框重叠约 38 毫米。 [配套证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled/evidence/roof-return.json)。P1 退回，跨模板待验证。

[四秒轮端与顶载 · Pressure](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled)　Cushion 同源车顶屈服对照和按帧首核验的八轮净空。刚性轮辋通过局部复测，柔性胎面与车顶仍有几何重叠。 [配套证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled/yield/normal.mp4)。P1 退回，跨模板待验证。

[接触观测与四秒逐节点复核](sensing/)覆盖两个车顶各 16 个节点，提供完整子步回放和七套数值台架。
