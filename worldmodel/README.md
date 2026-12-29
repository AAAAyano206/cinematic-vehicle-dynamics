# 车辆世界模型 · 先看它在哪一帧算错

**整车外壳绑定**　[上下屏](scan/coupled/normal.mp4) · [慢放](scan/coupled/slow.mp4) · [四屏失败对照](scan/counterexample/normal.mp4) · [慢放](scan/counterexample/slow.mp4) · [独立复核](eyes.md) · [三维绑定实现和 214 机位来源](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-world/scan)

同一 3DRealCar 采集 2024_07_05_16_24_36 的外观经三维重建、形变、物理运动与分屏合成，见 [Apache 2.0](scan/LICENSE-2.0.txt)。物理参数未经该实车校准，车底没有扫描。上下屏分别为引擎和预测。四屏从左上开始逐行是引擎、第一批网络、加宽训练域、额外监督结局。未达生产条件。

**第二批 · [全新工况与两个反例](second/README.md)**　[原速](second/fresh/normal.mp4) · [失败慢放](second/edge/slow.mp4)。区间外末态错判从 41 降到 17，区间内从 26 升到 32，拒绝替换。

[有无路缘，原速](pair/normal.mp4) · [五倍慢放](pair/slow.mp4) · [最差外推，原速](stress/normal.mp4) · [失败慢放](stress/slow.mp4) · [网络对照，原速](compare/normal.mp4) · [五倍慢放](compare/slow.mp4)

![F303 同帧的求解与预测](pair/still.jpg)

**没有放行。** 主片上排有路缘，下排撤掉路缘。左边是引擎，右边是从 8 帧出发的预测。历史工况能再现侧撞、绊轮、顶棚接地和滑行。F303，参考与预测车顶最大永久压入均约 16.2 mm。换到区间外，模型把有路缘的 23 条全部预测成倒扣，引擎只有 11 条。离开训练区间，甚至简单近邻在位置和平均滚角上更稳。

![第12组错误结局](stress/still.jpg)

## 放在哪个阶段

[训练前约定](contract.md) · [上游 P0 究竟指什么](upstream.md) · [独立审查](audit.md) · [提交测试前的决定](freeze.md)。本仓没有已通过的车辆 P0。十二阶段从 P1 起，重验 0/12。这里做 P4 接触、P5 车损、P6 结构和 P7 翻滚的离线预研，最终连续验收归 P7。P1 的同车外观、承力结构和多视角条件仍独立要求。不能凭这套蓝橙色诊断片替代实拍验收。

[自研教师引擎 94d830e](https://github.com/AAAAyano206/cinematic-vehicle-dynamics/tree/94d830ee71ae75be9919d2a9b74ef1d38f52b27c) 先算双车平面接触和弹塑性承力分支。1.475 秒交接到 A 车六自由度翻滚，轮缘和四个车顶点通过接触力、力矩、永久压溃与摩擦反馈运动。B 沿分离后的独立轨迹继续。固定驾驶脚本，非实车标定。复跑 14 个软件测试通过，耗时 9.996 秒。引擎 1200 Hz 输出，交接后 4 子步。每 10 行取一次姿态，区间力取峰值。

借鉴 [PhyWorldModel 的对象交互与状态预测](https://gitee.com/hubinix/phyworldmodel/blob/5804dbf73f74978c6f2d28d1dd287d0ad4ced9d2/tools/physon_impact/unified_physon_model.py)，本地独立实现。没有使用上游代码或权重。车辆、路缘和材料形成四个输入，四头注意力交换信息。门控循环单元（Gated Recurrent Unit，GRU）用 59 个时间块输出速度残差、损伤增量和事件，积分出 472 帧。初始位姿取 F7，速度取 F0 至 F7 的差商。输入文件没有未来位姿或事件。它是开放环条件轨迹模型，隐藏状态递推，预测的几何和力没有逐步送回网络。没学习玻璃、碎件或力值。接触灯分别表示侧撞、绊轮、车顶载荷在随后 1/120 秒窗口超过 250、1000、500 N 或模型概率超过 0.5。曲线只画到当前帧。

## 第一批的实测对比

随机种子和分组见 [生成器](code/generate.py)。288 对同初态有无路缘，232 对训练，32 对开发，1 对历史与 23 对区间外留出。一个驾驶模板，跨模板待验证。统计 23 对区间外样本，轨迹均值覆盖两种条件 F8–479，末帧只统计有路缘。误判数含两种条件，末帧滚角绝对值超过 150° 算倒扣。车损误差平均车门与车顶四角的绝对偏差。近邻从训练集归一化参数检索整条轨迹，仅作校验。

|方法|A 位置 m|滚角 °|有路缘末帧 °|车损 mm|末态错判 /46|
|---|---:|---:|---:|---:|---:|
|初速外推|4.397|37.24|154.97|5.633|11|
|训练近邻|0.028|4.45|35.00|0.498|12|
|展平 GRU|0.063|5.38|36.39|0.361|12|
|对象注意力|0.542|15.01|35.39|0.579|18|
|接触门控|0.046|5.16|39.52|0.563|12|
|分支积分|0.038|4.56|37.62|0.219|12|

加入注意力本身不能保证改善。接触门控与损失共同调整，无法分离二者贡献。分支积分先算无路缘分支，再在预测绊轮之后开放路缘分支，在预测车顶接地后开放材料差异。结构保证两种条件前段一致，旧伤单调来自约束。包含历史组的 48 条里，F192 起门侧最大漂移为 0，**11 条**在参考未达受力阈值的窗口仍产生大于 0.01 mm 的新压入。结构约束没有解决接触预测偏差。

## 结果如何复核

[开发集](records/validation-scores.json) · [测试和全种子](records/challenge-scores.json) · [权重散列](records/challenge.json) · [展示状态](records/display.npz) · [媒体与时间戳](media.json)。12 次基础训练，四种结构各三个种子 31–33，各 4000 步，单任务约 40 秒含启动。两机并发。自动返工根据开发错误挑目标并按训练集难例重采样，3 路各 3 次每次 800 步。9 次均触发保护项拒绝，耗时各路约 54 秒。[记录一](records/revision-3.json) · [二](records/revision-4.json) · [三](records/revision-5.json)。没有证据表明系统能自主提出新算法。代码修改、阈值与视觉复核由 Codex 完成，用户未参与逐帧标注，未做人类验收。无原片、生成提示词或音乐。首轮 3 组原速各约 42 秒渲染，合计 12 秒，另附同压缩帧 24 fps 慢放，合格成片 0 秒。最初三个数据分片启动时模块命名冲突，改用脚本路径后全部成功。

复跑用 Python 3.12、NumPy、PyTorch 2.14.1 CUDA 13、OpenCV、FFmpeg。安装上面固定版本引擎，工作目录下放 code，创建 out 与 data。先运行以下命令。仅看影片可复制 records/display.npz 到工作目录并直接执行最后一行。

```bash
python code/generate.py 8 0 288 1
python code/pack.py
python code/history.py
for m in flat graph memory factor; do for s in 31 32 33; do python code/train.py "$m" "$s" 4000 "$m$s"; done; done
python code/predict.py validation && python code/score.py validation
for s in 3 4 5; do python code/revise.py "$s"; done
python code/predict.py challenge && python code/score.py challenge
for k in pair compare stress; do python code/render.py "$k"; done
```

模型维护位置已迁至 [世界模型仓](https://github.com/AAAAyano206/cinematic-world-model/tree/main/wm4)。这里冻结上一轮可复现实验，现行动力学代码只负责求解与状态导出。
