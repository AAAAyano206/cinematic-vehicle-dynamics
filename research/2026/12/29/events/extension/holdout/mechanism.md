# 第二实验独立盲题 · 仅供核验方

两个任务均使用一个平移自由度和一个内部状态。实现与接口参数一并封存。正文仅供独立核验，开盲前不引用此文件的机制说明。

Gamma uses a relaxiation state in the front pad and a conservative softer return field. The state relaxes during flight as well as contact. The cadence of return depends on the amplitude of the rebound.

Delta uses a progressive front pad with speed-limited damping. The valve state rises during compression and bleeds down at all times. A negative gap opens a powered return actuator. Its work belongs to the external work budget.

## 开封后核验

- 核对初态、两档时钟与步进恒等式。检查 `q≤0` 时正面力严格为零，力在正压入区也始终非负。单独记录卸载、首次几何分离后的反向速度、以及出现负间隙后的再次承载。
- 检查每族在 0.32 s 内均含真实再承载和已分离但未再承载的工况。先冻结输入与判据，再统计覆盖。若覆盖不足，按预登记处理，不用盲测结果调方程。
- 独立核查材料倍率只作用于正面本构，返回力单独进入运动方程。两个频率分别保留事件标签。内部状态和外部作功不混入公开的正面反力通道。
- 静态交付阶段不调用接口、不求解、不抽样。方程能够产生两类后续事件是事前设计，覆盖计数待预登记后验证。
