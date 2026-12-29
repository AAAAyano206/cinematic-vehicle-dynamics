# 主动干预 · 独立盲题封存说明

`trace(task, x, hz, kick=None)` 输出 SI 状态与正面反力。干预步号从零开始。正面反力和内部状态以步首节点求得，速度脉冲只加入该步的新速度，随后积分该步位移。同一行可用零增量得到配对空干预。

Chi combines a front spring with a spring-slider branch. The branch can slip in either direction and carries a remaining strain that relaxes when the front opens. A reversible power-limited motor is engaged only in the gap.

Psi combines a front spring with a delayed wave reflection. The history buffer represents a round trip and stores the outgoing wave. The free surface boundary is used when the front is unloaded. The return across the gap is driven by an uneaven position-dependent field and drag.

## 开封后核验

- 比较无干预、零增量与非零增量，核对第 s 步的力和截至第 s 个节点不变，速度增量以及位置增量只从第 s+1 个节点生效。覆盖首末步、负脉冲和同批不同行的不同步号。
- 分别记录承载卸载、几何分离、回弹、以及有负间隙见证的再承载。每种时钟独立验收事件覆盖，留存已分离而在 0.32 s 窗口内未再承载的反例。
- 数值能量审计应把正面传力、回程作功与脉冲动能跳变分开。未调用求解器或抽样。正反例覆盖是开封后核查项。
