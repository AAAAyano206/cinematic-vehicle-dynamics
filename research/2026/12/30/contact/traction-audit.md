# 四秒力矩返工独立复核

**Top 四档保住约 22.10 m 的连续倒扣承重。Matched1 的连续倒扣承重末段为 0 m，轮墩综合峰值在 P197 达 23.977 MN。** 该峰值含同轮同子步的胎面罚接触力与轮墩约束冲量除以实际步长。现有记录只保存合成后的帧窗最大值，无法拆出这个尖峰中两项各占多少。六档 A 车门伤均保持冻结，帧首刚性轮辋对路面和有限短墩均有正净空。[干预代码](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/traction.py) · [峰值实现](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/code/layer128.cpp#L400-L415)

## 峰值口径与实际改动

- **轮墩峰值。** `loads[:,0]` 保存各轮、各子步的 \(F_{\rm tread}+\sum J_{\rm curb}/\Delta t\) 在每帧窗内的最大值。求解档的 `peak` 是此列全片最大值除以 1,000，单位 kN，六份均与原数组一致。冲量求和涵盖该轮 kind 2 的柔顺和刚性约束行，实际步长为外步再除以当时的加密倍率。应区分综合峰、单行冲量折算和累积冲量。[罚力](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/code/layer128.cpp#L253-L279) · [冲量及加密时钟](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/code/layer128.cpp#L400-L489) · [字段导出](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/code/model.py#L69-L85)
- **连杆和车顶。** `link_peak_n` 是连杆单条约束行的冲量除实际步长后的最大值。两项轮辋冲量字段是分轮累计 N·s。`loads[:,1]` 的顶载峰值取同一子步的车级法向力，再在帧窗取最大。`duty[:,1]` 顶载冲量和同窗节点冲量求和的最大绝对差为 **1.14×10⁻¹² N·s**。例如 Top1 的 P342 顶载峰值 **164.153 kN**，该窗正载时段平均力 **143.867 kN**。[车级顶载](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/code/layer128.cpp#L291-L307) · [节点记录](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/code/layer128.cpp#L118-L126)
- **实际执行。** 六份生成的 C++ 文本摘要在内存重建并逐一吻合，六份运动包摘要也一致。六份命令摘要相同，Top 四档共用同一源码。Top 仅移动顶框切向反力的垂向力臂，上限 32 mm。Top1 相对同频 Nearest 的逐窗载荷首次差于 P339、轮端首次差于 P340、帧首车体和损伤数组首次差于 P341。Matched 同时移动轮面和顶框力臂，并相应改变两处切向速度的读取点，帧首车体状态从 P001 已有差异。该对照支持整套干预的结果。[干预实现](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/traction.py#L20-L33) · [支撑点实现](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/envelope.py#L12-L35)

## 六份实测

P 为 120 Hz 零基输出窗。倒扣净位移以相邻帧顶轴角均 ≥175°、窗内每子步均有车顶载荷的连续末段计算，终点为最后保存的位姿 P479。

| 档案 | Hz | A 侧碰／轮墩／首顶载 P | A 轮墩综合峰值 kN（P） | A 顶载峰值 kN（P） | 倒扣承重起点／净位移 m | 末帧倾角 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| [Nearest](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/solver/nearestsoft1/solve.json) | 4800 | 109／182／339 | 1,317.224（196） | 164.182（342） | 341／22.10258 | 178.80° |
| [Top1](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/solver/top1/solve.json) | 4800 | 109／182／339 | 1,317.224（196） | 164.153（342） | 341／22.10257 | 178.79° |
| [Top2](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/solver/top2/solve.json) | 9600 | 109／182／339 | 1,317.426（196） | 164.186（342） | 341／22.10188 | 178.79° |
| [Top4](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/solver/top4/solve.json) | 19200 | 109／182／339 | 1,317.531（196） | 164.082（342） | 341／22.10199 | 178.78° |
| [Top8](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/solver/top8/solve.json) | 38400 | 109／182／339 | 1,317.580（196） | 164.371（342） | 341／22.10184 | 178.78° |
| [Matched1](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/solver/matched1/solve.json) | 4800 | 109／182／372 | **23,976.987（197）** | 67.304（393） | 无／**0** | **167.84°** |

Matched1 首顶载晚 **33 帧（275 ms）**，顶轴只在 **[P392,P398)** 达到 175°，P409 起无顶载，末窗仍有 **16.75 m/s** 平面速度。0 m 指持续倒扣承重末段缺失。轮墩峰值为同频 Nearest 的 **18.20 倍**。Matched 在本次复核范围内只有 4,800 Hz 档，峰值跨步长稳定性待验证。Top 四档净位移极差 **0.00073 m**，均超过旧 **17.08889 m** 工程线。[承重判据](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-reframe/gate/check.py#L66) · [Top 原回归](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/top-rates.json) · [Cushion 对照](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/audit/cushion-review.md)

## 门伤与轮辋证据

- **门伤。** A 车六份均只在 **P111–114** 增长，各次上一载荷窗均有正侧碰载荷，P177 至 P479 波动 **0 mm**。Nearest／Top1 为 **9.95248 mm**，Top2／4／8 为 **9.95272／9.95284／9.95290 mm**，Matched1 为 **9.93317 mm**。B 门伤未导出，生成画面旧伤另验。[状态写入与门伤条件](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/code/layer128.cpp#L459-L496)
- **刚性轮辋。** 从两车八轮轮心和轮轴重算有限圆柱。Nearest 与 Top1 最小离地净空 **+0.3554 mm**（A 右后 P194），对有限短墩最小径向余量 **+6.5541 mm**（A 右后 P197）。Top 四档范围分别 **+0.3554 至 +0.3566 mm** 与 **+6.5480 至 +6.5541 mm**。Matched1 同轮同帧为 **+0.4916 mm** 与 **+8.2807 mm**。六份内核的刚性轮辋墩平面重叠记录均为零。Matched1 的 A 右后墩约束累计冲量由同频 Nearest 的 **5,073.34 增至 6,107.34 N·s**，A 右前从 **0 增至 167.91 N·s**。这些是累计冲量和帧首几何，未给出尖峰对应的单步分量或帧间实体净空。[有限圆柱检查](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-register/rim/audit.py#L134-L194)
- **柔性表面仍退回。** 旧 16 节点见证中，Top 四档顶框最低 **−37.17 至 −36.56 mm**（P344），Matched1 为 **−31.69 mm**（P394）。README 的可见顶框值采用不同表面，须分别读。Top1 的旧显示胎面最深仍入地 **44.72 mm**、入墩 **5.98 mm**。顶框与胎面的穿入证据仍然成立。[表面与力矩原记录](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/README.md#第四轮--轮胎和顶框的力矩) · [四秒接触门禁](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/gates.md)

本次只复算已存数组、源码文本与刚性几何，未编译或重新运行求解器。
