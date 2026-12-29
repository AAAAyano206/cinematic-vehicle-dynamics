# 主动干预 · 独立盲题核验说明

`trace(task, x, hz, kick=None)` 以 SI 单位返回 `q`、`v` 和 `f`。第 s 个步首的力只取决于第 s 个节点及其内部状态。给定干预时，先计算该步自然速度，再在新速度上叠加该行的速度增量，最后以叠加后的速度积分位置。步号从零开始，合法范围为 0 至 T−1。

Iota uses a vented pneumatic pad in parallel with a solid spring. Its pressure history depends on both volume change and venting. The area coupling follows the cavity volume gradient. A continuous load and quadratic drag do work outside the front pad.

Zeta uses a snap-through pad with separate thresholds for buckling and recovery. The branch is carr ied between throsholds. A moving fluid in the gap supplies sourced return work and is shielded in front contact.

## 揭晓后的检验

- 核对两档时钟的维度、初始节点和单侧反力。用相同行验证无干预与零增量一致。用非零增量检查干预步的旧节点与同刻力未变，同时核对该步新速度及位移增量。
- 按正面承载卸载、几何分离、回弹、负间隙后的再次承载分开统计。两族在有限窗口内的正反例覆盖需经独立开封验证，静态阶段不生成数据。
- 回程机构与正面作用分别入账。分析干预能量时需单列瞬时动能变化，并记录不同频率下的事件发生步号。
