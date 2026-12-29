# 逐次学习探测与物理事件迁移

[预登记](plan.md) · [测量与算法生成](probe.py) · [动力学继承](state.py) · [独立种子承诺](commit.sha256)

本轮检验上次 29/48 的后验覆盖能否改善未扰动工况的接触预测。三种策略共用四次先导，各自另用八次测量。每批每系统总计 28 次实际扰动，三种策略各看到 12 次。固定回归保留。CPU 单线程数值模拟，无视频。研究者负责观察与搜索机制，程序根据实测残差写出新效用公式和下一次干预。未独立证明 L4。

## 开发与独立留出

[候选封存](https://github.com/AAAAyano206/epic-scene-replication/commit/efe92908)之后接收[独立台架](holdout/physics.md)。[开发](results/development.json)在三个已知系统、两个批次、材料和频率四格中三代均为 0/24 严格通过，未触发数值限幅。停止本方法晋级，仅按预登记执行诊断。上一轮两套机制[回归复演](review/regression.txt)。七角色分工中 A0 集成与裁决，A1 独立编题，A2 奖励复核，A3 设计审计，A4 回归，A5 种子保管和独立验算，A6 登记。

[主仓完整依赖与历史](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-adapt)。执行请使用主仓相对路径。
