# Cushion 四秒接触复算 · 首版

**交付可复算的物理候选，几何验收仍退回。** [4800 Hz 运动包](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/solver/new/motion.npz) · [求解与见证数据](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/solver/new/solve.json) · [三档收敛裁判](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/solver/convergence.json)

选用 `road108`。在 Cushion 原方程的轮端速度求解中，给胎面路面法向增设 **108 mm 原始包络压缩上限**。车顶 16 个节点在 **12 mm** 入地后启用三倍切线刚度，法向力连续，逐节点同步求解与更新塑性，仍作用在同一步的变形后力臂。驱动、初态、有限短墩、旧伤和其余材料参数都取自 Cushion。运动包是从零积分的直接输出。空操作复算产生了与基线字节相同的运动包。 [接触代码](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/solver/build_kernel.py) · [求解入口](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/solver/run.py) · [Cushion 基线判据](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/audit/cushion-review.md)

| 档位 | A 侧碰／绊墩／首顶载，120 Hz 帧窗 | 持续倒扣滑移 | 显示胎面最深入地／入墩 | 变形顶框最深入地 |
| --- | --- | ---: | ---: | ---: |
| Cushion 4800 Hz | 109／182／339 | 22.1009 m | 44.72／5.98 mm | 38.02 mm |
| 首版 4800 Hz | 109／182／339 | 17.5011 m | 42.79／5.98 mm | 25.83 mm |
| 首版 9600 Hz | 109／182／339 | 17.5012 m | 42.79／5.98 mm | 25.40 mm |
| 首版 19200 Hz | 109／182／339 | 17.5011 m | 42.79／5.98 mm | 25.44 mm |

三档都从 F369 持续倒扣承重至四秒结束，超过 **17.08889 m** 历史门槛。相对 Cushion 的 F341，稳定承重开始晚 **28 帧**，滑移缩短 **4.60 m**。跨档最坏质心差 A/B 为 **1.264／2.526 mm**，A 滚角差 **0.044°**，顶框永久量差 **0.555 mm**。历史运动闸门三档零失败，刚性轮辋未测到帧首穿地、入墩或子步墩平面重叠。胎面是独立的**显示包络见证**，其残余入地及入墩仍否决几何，顶框也仍低于路面。首版未覆盖 38400 Hz、实车材料标定或原速画面可读性。 [当前四秒验收](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-retake/criteria.md)

更紧的胎面硬约束确实压小了入地或入墩，却使持续倒扣滑移跌到 **0 m**，部分试算的离散峰力也急升。仅 104 mm 路面限位虽能翻倒，持续承重仅 **15.10 m**。这批结果显示轮端冲量对翻滚分支敏感。首版保留一项小幅胎面路面改善与较大的顶框改善，留存未解的短墩接触。试算数值见 [候选摘要](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/solver/trials.json)。

复算可在仓库根目录执行 `python3 -B research/2026-12-30-contact/solver/run.py road108 4800 repeat`。以同一预设分别传入 `9600`、`19200` 和不同输出名得到双档复核。三个正式运动包分别位于 `new/`、`new-x2/`、`new-x4/`。没有后改运动数组。
