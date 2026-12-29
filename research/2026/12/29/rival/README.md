# 从力响应转向竞争机制的主动辨识

[预登记](plan.md) · [独立承诺](commit.sha256) · [竞争模型](rival.py) · [干预策略](probe.py)

上轮力响应覆盖增加，第二批 zeta 的部署却全回退。此次引入静态力模型与带峰值历史的力模型，两者对同一速度扰动引起的次步力变化给出独立预测。八条保留轨迹上的误差减少量作为奖励。程序拟合变量乘积作为选点修正，并按逐干预留一误差决定是否采用。保留最大力差、纯分歧、纯距离、随机、被动与前轮所有继承对照。留一法不消除自适应数据依赖，内部奖励不能算盲验。

七角色参与。A0 集成，A1 编制题源，A2 回退归因，A3 设计审计，A4 固定回归，A5 保管根及复算，A6 登记。CPU 数值模拟，未使用视频。算法结构和奖励由外部作者提供，具体生成的变量项与修正由程序决定。

## 公开回归与诊断封存

[第二批 zeta 回退归因](review/rejection.md) · [旧题重放](review/regression.txt) · [归因范围](review/audit.md)。[程序锁](https://github.com/AAAAyano206/epic-scene-replication/commit/c1053621)早于[题源与清单](seal.json)。[开发](results/development.json)三代均 0/24，主线无越界。末代事件均值 0.018203，弱于被动的 0.016571，未获晋级。只运行预定双批诊断。

[主仓完整依赖与历史](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-rival)。执行请使用主仓相对路径。
