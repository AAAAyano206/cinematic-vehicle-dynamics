# Cinematic Vehicle Dynamics

[研究方法内循环 · 物理反证](research/2026/12/30/kernel/)　十二卡闭环搜索产生69个部署方程，第三代9个种子改变物理行为，均有逐题退步

[闭环误差驱动提案 · 独立否决](research/2026/12/30/frontier/)　凌晨14项实验、67条执行记录，双通道切断复现全部432次决策，未达L4

[干预与测点分离 · 独立否决](research/2026/12/30/aliasing/)　首轮旧投影归因已复核，双版修正仍未通过，拒绝推进

[稀疏观测与历史否决 · 复核归档](research/2026/12/30/abstain/)　同步独立复核补充稿，保持原登记摘要与四仓证据一致

[步幅迁移纠偏 · 独立否决](research/2026/12/30/truststep/)　独立复核三代同轨，保留无历史强对照，拒绝晋级

[峰值记忆迁移 · 复核补充](research/2026/12/30/retention/)　补存独立审查澄清稿，保持原判决与证据摘要

[自选反证干预 · 继承否决](research/2026/12/30/interrogate/)　短式返工128条改善，清空同样接近数值精度，未证明继承优势

[承力切换递推 · 独立否决](research/2026/12/30/switching/)　双脉冲验证承力记忆，补核14份轨迹未超阈值，继承门禁仍失败

[接触记忆辨识 · 独立否决](research/2026/12/30/recall/)　多次离面递推每档496对受控差分通过，闭环仍有53题退步，拒绝晋级

[正交状态干预 · 独立否决](research/2026/12/30/tangent/)　离面局部辨识改善，分层正交臂仍有79题退步，下一步区分接触记忆

[响应差约束 · 独立否决](research/2026/12/30/contrast/)　历史改变第二代方程，相对切断29题纯获益、99题退步，保留原基线

[离面方程辨识 · 独立否决](research/2026/12/30/flight/)　两条旧反例速度改善，仍有70题退步，18次方程选择与切断一致

[事件分支辨识 · 独立否决](research/2026/12/30/branching/)　连续通过0/32，固定响应安全上界仅2格，转向离面动力学辨识

[干预收益辨识 · 独立否决](research/2026/12/30/separate/)　跨机制误收84条，主动校准仍有2条末速反向，未通过连续收益门槛

[首越界研究 · 独立否决](research/2026/12/30/onset/)　卸载力越界消除，原查询零退步但零严格收益，切断和清空均复现部署

[反例搜索 · 独立否决](research/2026/12/29/counter/)　局部改写在7200个开发探测点仍有1条限幅，末代退步且未胜切断，保留原基线

[竞争机制 · 独立否决](research/2026/12/29/rival/)　首代离面发散，末代相对冻结和随机严胜均为零；保留反例，不晋级

[逐次测量 · 独立否决](research/2026/12/29/adapt/)　35臂复核一致，34/48次力响应未转化为严格事件收益，保留六项对照

[主动干预 · 独立否决](research/2026/12/29/probe/)　新系统三代严格通过0、1、0格。逐次学习在已开题诊断中取得29/48次力响应，未获晋级

[六系统接触事件研究](research/2026/12/29/events/)　卸载、分离、回弹和再接触逐格核验。三种提案均未通过连续继承验证，不替换物理基线。

**第二批 · [全新工况与两个反例](worldmodel/second/README.md)**　[原速](worldmodel/second/fresh/normal.mp4) · [失败慢放](worldmodel/second/edge/slow.mp4)。区间外末态错判从 41 降到 17，区间内从 26 升到 32，拒绝替换。

<!-- world29 -->
**车辆世界模型第一次留出 · 未通过。** [引擎与预测](https://raw.githubusercontent.com/AAAAyano206/cinematic-vehicle-dynamics/main/worldmodel/pair/normal.mp4) · [五倍慢放](https://raw.githubusercontent.com/AAAAyano206/cinematic-vehicle-dynamics/main/worldmodel/pair/slow.mp4) · [失败工况](https://raw.githubusercontent.com/AAAAyano206/cinematic-vehicle-dynamics/main/worldmodel/stress/normal.mp4) · [报告、代码与权重](worldmodel/README.md)

只看前八帧与已知条件，历史算例末帧滚角差 0.23°。转向区间外 23 个有路缘算例有 12 个误判倒扣。P4–P7 离线实验，正式 P1 重验仍为 0/12。

**从双车驾驶输入，重算侧撞、绊轮、翻覆、车顶压溃和倒扣滑行。** 这是面向电影预演的降阶车辆动力学实验。核心只依赖 Python 和 NumPy，可以断网运行。未按实车碰撞试验标定，不用于车辆安全、事故鉴定或伤害预测。

[翻滚原速](https://raw.githubusercontent.com/AAAAyano206/cinematic-vehicle-dynamics/main/media/rollover.mp4) · [五倍慢放](https://raw.githubusercontent.com/AAAAyano206/cinematic-vehicle-dynamics/main/media/rollover-slow.mp4) · [动力学诊断片](https://raw.githubusercontent.com/AAAAyano206/cinematic-vehicle-dynamics/main/media/diagnostic.mp4) · [诊断慢放](https://raw.githubusercontent.com/AAAAyano206/cinematic-vehicle-dynamics/main/media/diagnostic-slow.mp4)

![四秒侧击、路缘绊轮、倒扣连续滑行的原实验抽帧](media/rollover.jpg)

## 直接看结果

| 工况 | 原速 4 秒 | 五倍慢放 20 秒 | 可复核范围 |
| --- | --- | --- | --- |
| 偏置追尾 | [120 fps](https://raw.githubusercontent.com/AAAAyano206/cinematic-vehicle-dynamics/main/media/rear.mp4) | [24 fps](https://raw.githubusercontent.com/AAAAyano206/cinematic-vehicle-dynamics/main/media/rear-slow.mp4) | 两条承力路径、不可逆压溃和四个卡扣断开 |
| 车门侧撞 | [120 fps](https://raw.githubusercontent.com/AAAAyano206/cinematic-vehicle-dynamics/main/media/side.mp4) | [24 fps](https://raw.githubusercontent.com/AAAAyano206/cinematic-vehicle-dynamics/main/media/side-slow.mp4) | 门梁、立柱、门槛和对车前角反馈，玻璃来自历史渲染 |
| 侧撞后翻覆 | [120 fps](https://raw.githubusercontent.com/AAAAyano206/cinematic-vehicle-dynamics/main/media/rollover.mp4) | [24 fps](https://raw.githubusercontent.com/AAAAyano206/cinematic-vehicle-dynamics/main/media/rollover-slow.mp4) | 同一镜头内继承旧伤、接地压顶并持续滑行 |
| 本次独立重算 | [120 fps](https://raw.githubusercontent.com/AAAAyano206/cinematic-vehicle-dynamics/main/media/diagnostic.mp4) | [24 fps](https://raw.githubusercontent.com/AAAAyano206/cinematic-vehicle-dynamics/main/media/diagnostic-slow.mp4) | 一米网格俯视图、滚转截面、三路载荷和两处永久变形 |

前三对是主仓既有的原创研究片，分别来自 P6.6、P6.5r、P7.6c。第四对由新包重新积分并绘制。每对均为相同的 480 个视频包，慢放只改时间戳。影片无声。原实验的侧面摄影投影、背面近似和程序底盘仍可见，电影级视觉验收未通过。车在第 4 秒仍有 18.72 m/s，片中没有滑停。

## 从零运行

使用 Python 3.10 或更高版本。下列命令在仓库外的空目录开始。Windows 可将激活命令换成 `.venv\Scripts\activate`。

```bash
git clone https://github.com/AAAAyano206/cinematic-vehicle-dynamics.git
cd cinematic-vehicle-dynamics
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m cinematic_vehicle_dynamics --substeps 32 --dataset --out output/roll
python -m cinematic_vehicle_dynamics --no-curb --out output/flat
python -m cinematic_vehicle_dynamics --case rear --out output/rear
python -m unittest discover -s tests -v
```

重画诊断片需要 OpenCV 和含 libx264、setts 的 FFmpeg。将 ffmpeg 和 ffprobe 放入 PATH，再执行下面三行。无需显卡、云端凭据、模型权重或主仓目录。

```bash
python -m pip install '.[video]'
cvd --substeps 32 --video --out output/review
python examples/verify_media.py
```

默认快速档为每个输出数据间隔做 4 个翻滚积分子步。精细档为 32 个子步。两个档位的双车碰撞段均为 1,200 Hz。空路面对照默认运行快速档，请对比同档基线。

## 一次试验能回答什么

用相同驾驶输入，仅移除路缘，侧撞仍然发生，车身回正，车顶载荷降为零。将门部反力换为纯弹性对照，法向冲量改变，末态翻滚角也随之改变。入口与输出之间没有读取轨迹表或视频帧。

| 同一场景 | 侧撞法向冲量 N·s | 末态滚转 | 车顶永久压入峰值 |
| --- | ---: | ---: | ---: |
| [快速档](evidence/fast.json) | 1859.80 | −179.75° | 16.24 mm |
| [仅去掉路缘](evidence/control.json) | 1859.80 | 约 0° | 0 mm |
| [仅提高顶棚屈服阈值](evidence/hard.json) | 1859.80 | −152.70° | 0 mm |
| [仅改侧撞反力](evidence/elastic.json) | 2186.86 | −113.63° | 21.01 mm |
| [精细档](evidence/base.json) | 1859.80 | −179.78° | 17.39 mm |

[架构与物理模型](docs/architecture.md) · [接口、复跑与反事实](docs/guide.md) · [验证、已知误差与素材来源](docs/validation.md) · [研究迁移索引](docs/migration.md) · [电影制作主仓](https://github.com/AAAAyano206/epic-scene-replication)

## 研究交接 · 2026-12-29
[日报](research/2026/12/29) · [知识库](knowledge) · [接力计划](roadmap) · [验收基准](baselines) · [同刻视频、慢放与消融](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-refit/shot)

双车求解器产生 480 个采样时刻和接触记录。车顶塑性最大约 16 毫米，尚无同车实测标定。 [五引擎集成验证](https://github.com/AAAAyano206/epic-scene-replication/tree/main/contracts)。下图来自主仓实跑的对照镜头，独立 CPU 示例的能力见上文。

![四秒抽帧](research/2026/12/29/eight.jpg)

### 保留原提交的研究来源

- [differentiable-contact-calibration](heritage/differentiable-contact-calibration) · 37a083f6e2e26938901a3b5e89305cf975ded314

旧脚本按当时环境保存，不随 SDK 执行。原路径和失效引用用[跨仓映射](https://github.com/AAAAyano206/epic-scene-replication/tree/main/docs/refit/migration)查找。原文件许可没有改变。

[epic-scene-replication](https://github.com/AAAAyano206/epic-scene-replication) · [cinematic-evaluation](https://github.com/AAAAyano206/cinematic-evaluation) · [cinematic-neural-rendering](https://github.com/AAAAyano206/cinematic-neural-rendering) · [cinematic-production-engine](https://github.com/AAAAyano206/cinematic-production-engine) · [cinematic-world-model](https://github.com/AAAAyano206/cinematic-world-model)
