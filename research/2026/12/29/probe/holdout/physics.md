# 主动干预第二实验 · 盲题机制

`trace(task, x, hz, kick=None)` 的节点时刻从 0 开始。干预行 `(s, Δv)` 指第 s 个积分步，先以旧节点求力和更新内部状态，把速度增量加到该步的新速度，再用新速度更新位置。第 s 个节点及该步求得的力保持原值。正面反力与回程机构的力分别入账。零增量可表示同一步的配对空干预。

Rho uses a peak-compression memory for irreversible softening of the front pad. Its periodic conservative return field allows both turnback and passage.

Tau tracks heat from the dissipated front-contact power. Warming reduces viscous resistance. The damped return suspension has its equilibrium in the negative gap. Return to the front requires enough overshoot.

## 开封后核查

- 两档都核对形状、单位、初态、单侧力门限和时钟。相同输入比较无干预与零干预。对非零干预先验证第 s 步的力和截至第 s 个节点完全相同，再验证新速度和新位移的相应变化。首步、末步和同批不同行使用不同步号都应覆盖。
- 分开记录承载卸载、几何分离、回弹和具有真实间隙后的正面再次承载。先冻结输入与判据，再检验两族正反例覆盖。窗口内未再承载只作窗口内的事件标签。
- 机制与覆盖均留给独立验收。静态交付阶段未调用求解器、未生成样本。
