# 证据边界

[反例搜索 · 独立否决](counter/)　局部改写在7200个开发探测点仍有1条限幅，末代退步且未胜切断，保留原基线

[竞争机制 · 独立否决](rival/)　首代离面发散，末代相对冻结和随机严胜均为零；保留反例，不晋级

[逐次测量 · 独立否决](adapt/)　35臂复核一致，34/48次力响应未转化为严格事件收益，保留六项对照

[主动干预 · 独立否决](probe/)　新系统三代严格通过0、1、0格。逐次学习在已开题诊断中取得29/48次力响应，未获晋级

双车求解器产生 480 个采样时刻和接触记录。车顶塑性最大约 16 毫米，尚无同车实测标定。

[控制与结果](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-refit/shot) · [CPU 联调](https://github.com/AAAAyano206/epic-scene-replication/tree/main/contracts)。原始素材与底层运行条件见主仓。审片属于代理判断。跨模板待验证。

同一轨迹重放，1200 Hz 的输出和主镜 480 个时刻核对通过。原位时右前、右后轮分别有 4、3 个画面采样时刻出现代理点在外、补充胎面点仍在墩内的情况。只校正纵向轮轴坐标后仍有 4、3 个，发生时刻有变化。单个接触点与有体积的胎面覆盖范围不同。未测完整外侧扫描、弹性变形与遮挡，不能据此数穿帮帧。

试验接口从 1.475 秒交接后启用。tread_scale 为零保持原求解。正值采用 96×5 采样，patch 控制点与面支撑。先导两条未翻覆，0.26 候选翻过但车辆投影余量为负。0.24 修正余量，轮胎穿入仍需复核。mount_yield_n 与 series 为未通过的支座试验，禁止用于生产。受力、轮胎材料和底盘没有实车标定。

第二批支座位移进入轮胎表面及反力力矩。0.248 和 12 m/s 限速仅在开发步长保住倒扣。复算步长减半及减至四分之一均改变末态，四个新转向参数也失败。停止晋升。本试验未建独立簧下质量或真实胎体。

独立复查后补充耦合试验。开启 coupled 时，使用实际支座状态确定下一接触点，支座速度经过限幅后再算阻尼、轮胎反力及力矩。固定同一输入和 0.248，4800、9600、19200 Hz 终态从原先约 −182、−260、−257 度变成 −153、−150、−148 度。后者双车投影重叠、倒扣滑行失败。升频仅为敏感性分析。九次接口未生效的实验已作废，入口修复后重跑九次。此分支仅为诊断，未晋升。当前支座没有独立惯量，路面力未计支座相对速度。

[四秒悬架实验](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-suspension) · 四个有质量的轮组、弹塑性支座、轮辋限位与车顶反馈。副车仅平面增量，前轮穿入，转向留出未全部满足滑行要求。首轮与第二轮使用本仓实验内核，第二轮加记子步受力时间。

[四秒全程双车实验](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-register) · 八个惯性轮心、两车全程自由刚体与扫描顶盖承力。第二轮加局部接触、横向限位与频率复测。轮心仍偏出 544 mm。单轴冲量探针未用于出片。 P1 退回，跨模板待验证。

[四秒摄影纠偏 · Cosmos](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-reframe)　从三个频率档的原始近车轮心重算峰值和单帧增量。右前轮偏移均超 519 mm，原始 Spring 只作时序对照。 [配套证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-reframe/gate/spring.json)。P1 退回，跨模板待验证。

[四秒摄影纠偏 · H3](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-reframe)　将 Spring 的 F184 前轮受力和 F309 顶载同输出对时。H3 的墩与胎投影相交在参考受力之后，禁止用画面重合替代力学验证。 [配套证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-reframe/gate/spring.json)。P1 退回，跨模板待验证。

[四秒摄影纠偏 · Timing](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-reframe)　对照右前轮与四顶点投影和原始合力时钟。原运动仍有 520 mm 轮心偏差，最低支点只是估计，未证明各角载荷或接触位置。 [配套证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-reframe/gate/events.json)。P1 退回，跨模板待验证。

[四秒轮端与顶载 · Joint](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled)　轮端与顶载耦合，四频倒扣承重位移 22.327–22.328 米。轮辋实体仍入墩，未标定材料。 [配套证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled/audit/solid.md)。P1 退回，跨模板待验证。

[四秒轮端与顶载 · Field](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled)　硬限位与渐进胎壁实测。第三档翻不到底，保留频率反例。 [配套证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled/search/log22.jsonl)。P1 退回，跨模板待验证。

[四秒轮端与顶载 · Load](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled)　轮辋硬限位冲量分层与车顶屈服反事实测试。Cushion 倒扣承重 22.10 米，顶框重叠约 38 毫米。 [配套证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled/evidence/roof-return.json)。P1 退回，跨模板待验证。

[四秒轮端与顶载 · Pressure](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled)　Cushion 同源车顶屈服对照和按帧首核验的八轮净空。刚性轮辋通过局部复测，柔性胎面与车顶仍有几何重叠。 [配套证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled/yield/normal.mp4)。P1 退回，跨模板待验证。
