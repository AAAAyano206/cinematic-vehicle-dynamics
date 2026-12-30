# 同四秒顶框 · 16 区相邻梁的永久损伤反馈

**交付 `roof.transform(s: str) -> str`。** 输入为 `contact/traction.py` 的 `top` 模式已经生成的最终 C++ 字符串。改动限于 `RoofContact`，在原 4×4 顶框的 **24 条相邻连接**上引入不可逆的传力刚度衰减。顶框仍通过 Top 的原接触反力及切向力臂反馈车身。轮胎代码、求解函数参数、导出接口和遥测列布局均保持原样。 [源码变换](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-fusion/roof.py) · [Top 力矩链路](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/traction.py#L26)

## 损伤、传力与卸载

1. 每辆车的 16 个顶框节点各有一个累计塑性功 `Wᵢ`，单位焦耳。节点有正法向力且完成一个微步后，累加原模型已计算的塑性功。弹性压缩、卸载和无载时该值不增长，跨帧和再触地时保留。首个塑性微步依旧用原始梁刚度，下一微步才读取已提交的历史量。 [塑性功与原车身反馈](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/code/layer128.cpp#L170)
2. 邻接梁以两端较大的累计功 `W=max(Wᵢ,Wⱼ)` 计算刚度保留率 `1−0.35W/(W+600 J)`。两方向读取相同的历史量，并使用相同的原梁刚度。初始保留率为 1，之后只能下降，渐近下限 **65%**。同一系数进入求解对角项、相邻项和梁力遥测。内力沿梁成对传递。地面仍只有原先的单侧法向力和摩擦力，接触合力与力矩各反馈一次。 [原四邻域与梁刚度](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-29-coupled/code/layer128.cpp#L85)
3. 卸载沿损伤后刚度释放可逆变形，由原隐式阻尼耗散。原柱塑性状态继续决定节点永久量，离地也不恢复梁刚度。**600 J 与最大衰减 35%** 是这轮固定试探参数。基线最重单节点累计约 **572.3 J**，代入同一公式对应 **17.1%** 的衰减，实际闭环变化待测。 [Top1 载荷与塑性功](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/solver/top1/motion.npz)

## 接入和验收

在 Top 构造函数产出最终字符串之后调用一次 `roof.transform(top_source)`，再交给现有编译入口。变换会拒绝不满足 Top 接触分支特征或已打过补丁的源。已在内存中复现 **Top1 归档源码摘要**，验证补丁前后 `RoofContact` 之外逐字节一致、原 Top 力臂符号仍在、24 条原梁的双向系数一致，并检查了错误模式和重复打补丁的拒绝路径。编译与整段动力学由 A0 执行，本轮尚无新轨迹、耗时或画面。 [Top1 求解回执](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/solver/top1/solve.json) · [原编译入口](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/solver/run.py#L76)

复核同四秒同机位的 Top1。基线事件为 **P109／182／339**，稳定倒扣从 **P341** 起，连续净滑移约 **22.103 m**，原记录的顶框节点最低值 **−37.17 mm**，可见表面另有约 **29.58 mm** 的入地。新解应逐项对比两套口径，并逐帧核对压溃、卸载和二次顶载。先查首笔塑性功之前的轨迹一致性，再查永久量无回退、无顶载时无新增功、邻接梁合力相消、门伤冻结及末段滑移。几何或滑移任一退化即保留 Top1。实车材料与跨模板待验证。 [原 Top 四秒结论](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-30-contact/README.md#第四轮--轮胎和顶框的力矩)
