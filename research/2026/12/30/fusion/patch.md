# Top 地面胎面接触斑

[patch.py](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-fusion/patch.py) 提供纯函数 `transform(s: str) -> str`。A0 可在 Top 模式的 `feedback()` 已构造最终 C++ 文本后，对返回值调用 `transform(s)`，再沿用既有编译入口。重复调用返回相同文本，锚点缺失、歧义或半成品会报错。函数不读写文件，没有改动 `contact/` 与求解目录。 [Top 构造](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/traction.py) · [Top1 基线](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/solver/top1/solve.json)

## 力与悬架怎样耦合

轮胎从实际求解器的 **96×5 胎面环**取轮廓。轮胎压入包络时，以最低区为中心，根据压入量和胎面半径估计接触弧，沿圆周连续插值取三站，轴向取原五站。路面以上的点没有压力；路面以下的点投到变形后的路面接口。对站点以求积权重乘 $δ^{3/2}$ 分配正压力，再归一化到该轮原有的悬架耦合总法向载荷 $N$，因此 $\sum_i N_i=N$。这个幂律分配是降阶近似，缺少实测胎压、接触面积和胶层标定。

每站在**同一变形后作用点**读取 $v_{\rm hub}+\omega\times r_i$ 的纵横向分量，并在这一点施加反力。站点切向力受 $\lVert F_{t,i}\rVert\leq\mu N_i$ 约束。各站的力进入簧下轮心速度更新，力矩逐站回馈现有车身角动量路径。悬架弹阻和轮端连杆继续使用这些真实积分状态，接触斑随下一步轮心和车身姿态重算。总法向载荷沿用 Top 的压入定律。顶框、有限短墩、轮辋约束、事件窗及导出布局沿用 Top 接口。

## 接入核验与反例

在内存重建 Top1 最终 C++ 文本并核对归档摘要，已验证四处锚点均唯一、重入幂等、坏锚点拒绝、原有 C ABI 签名及顶框与轮墩入口仍在。编译和动力学复算由 A0 整合。原 Matched1 只把集中轮胎力移到变形位置就曾引发约 **23.98 MN** 轮墩峰值，并丢失倒扣承重末段。分布施力仍可能改变绊轮和翻滚。 [历史独立审计](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/traction-audit.md)

同输入先核对每轮法向总力，再按 **4800、9600、19200 Hz** 及可用的 **38400 Hz** 压力档检查轮墩峰值、轮辋净空、显示胎面剩余穿入、顶载窗、旧伤和稳定倒扣滑距。Top1 的原事件窗为 **P109／P182／P339**，从 **P341** 起承重滑约 **22.10 m**。若分布施力造成新的峰值尖刺、接触时序或滑距退步，应保留为反例。接触点剖面的压力分配和整片联合通过均待实算验证。
