# 运行、接口和监督数据

按[首页](../README.md)安装后，命令行可用 cvd 或 python -m cinematic_vehicle_dynamics。不同工况请输出到不同目录，重用同一路径会覆盖同名文件。

## 复跑矩阵

```bash
cvd --out output/fast
cvd --no-curb --out output/control
cvd --elastic-feedback --out output/elastic
cvd --roof-yield 100000000 --out output/hard
cvd --substeps 32 --dataset --video --out output/base
cvd --case rear --out output/rear
cvd --case rear --mild --out output/rear-mild
cvd --case rear --rear-mode fixed --out output/rear-fixed
cvd --case rear --rear-mode off --out output/rear-off
```

默认侧撞的两个驾驶器以 24 和 24.05 m/s 起步，仿真先运行 0.85 秒预热，再取 4 秒。首个几何接触约为片内 0.87981 秒。追尾采用自己的时钟、驾驶输入和局部接触垫，两个算例没有前后剧情关系。

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| --substeps | 4 | 可取 4、8、16、32。乘以 1200 得翻滚段积分频率。 |
| --steering-gain | 0.38726 | 侧撞目标车变道目标的横向修正量，单位米，可取 0 至 0.5。 |
| --no-curb | 关闭 | 打开时移除斜面，保留相同六自由度地面求解。 |
| --elastic-feedback | 关闭 | 以纯弹性反力改变运动，同时保留塑性诊断量用于对比。 |
| --roof-yield | 27500 | 顶棚单点屈服载荷，牛。 |
| --roof-mu | 0.20 | 滑动摩擦系数，范围 0 至 1。 |
| --roof-damping | 15000 | 顶棚单点法向阻尼，N·s/m。 |
| --rear-mode | coupled | 追尾结构反力、固定反馈 fixed、无接触 off。 |
| --mild | 关闭 | 在追尾算例中还原较低速度差和原始横向偏置，同时改变两项，不能用于单因素归因。 |

## Python 接口

```python
from cinematic_vehicle_dynamics import Config, simulate
from cinematic_vehicle_dynamics.rear import rear_impact

r = simulate(Config(substeps=4))
print(r.metrics["first_curb_load_s"], r.metrics["peak_roof_set_m"])
print(r.impacts[0]["impulse_on_a_world_ns"])
r.save("output/python")
tracks, pulse, structure, diagnostics, error, permanent = rear_impact()
print(structure[-1, 4], error)
```

## 时间和坐标

每张表有 4801 行，含 0 和 4 秒。序号从零起，影片第 f 帧读第 10f 行，最后一帧为 479。第 4800 行仅用于物理终态检查。CSV（逗号分隔值）保留九位小数。JSON 摘要中几何首触和采样力首次大于零的时间略有不同。

车体局部坐标使用 X 向前、Y 向左、Z 向上。世界坐标和局部坐标均为右手系。俯仰正值为抬头。角度为弧度，摘要以 deg 结尾的字段为度。距离为米，时间为秒，力为牛，冲量为牛秒，功为焦耳。

- a.csv 与 b.csv 依次保存时间、世界平面位置、偏航角、随偏航转动坐标中的纵横速度、偏航率、转角、左前到右后四轮相位、俯仰、滚转、升沉和四轮垂向载荷。翻滚段轮荷不包含车顶反力。
- damage.csv 记录门部、对车前角、立柱、门槛行程，门侧残余行程、接触力、门侧累积塑性功，顶棚最大永久压入、总接地力、加权滑速、绊轮力，以及四点永久量和四点载荷。两组都以**后左、后右、前左、前右**排列。
- summary.json 的 impacts 给出真实积分中的双车作用点、法向、双车局部位置、接触前后相对速度与冲量平衡。qualified_clearance 仅检查交接后六组包围盒的二维投影，不能替代精确网格碰撞。
- 追尾额外导出 pulse.csv 和 structure.csv。前者包括间隙、压缩、法向与切向力、残余行程、塑性功与弹性能，后者的 clip 为累计失效比例，1 代表全部四个扣件失效。

## 提供给学习模型的接口

借鉴 [phyworldmodel 的 PIT 训练样本定义](https://gitee.com/hubinix/phyworldmodel/blob/9c9b330d2e9b1f545f6e972f2e87a445f916f40c/tools/physon_impact/pit_t1_data.py)及[整体状态推理报告](https://gitee.com/hubinix/phyworldmodel/blob/9c9b330d2e9b1f545f6e972f2e87a445f916f40c/docs/Physon-AMD整体状态QKV推理与PIT转圈起飞验证报告.md)，将当前状态与未来八帧目标分开导出。此处按两个车体和局部行程重新设计字段。没有复制对方源码、模型、训练数据或影片，不能直接加载对方权重。

| 文件 | 内容 |
| --- | --- |
| states.npz | 480 个时刻。xyz 为两车的世界参考位置，升沉加 0.56 m。rotation 为车体到世界的 3×3 矩阵。velocity 用后向差分，首帧 velocity_valid 为假。damage 为门侧残余行程、对车前角当前行程、四点顶棚永久量。load 为侧撞、路缘、车顶三路载荷。 |
| labels.npz | 472 个起点。delta_xyz 为往后 8 帧的位移，delta_rotation 为目标旋转矩阵乘当前转置，delta_roof_set 为四点增量，future_peak_n 为三路载荷在未来 80 个 1200 Hz 采样中的峰值。 |

同一初态的不同渲染、步长、去路缘和材料对照必须作为一个来源分组，避免随机切帧造成训练与测试泄漏。仅有一组工况不能证明泛化。后续可在相同初态下比较规则积分、学习模型闭环和视频生成三个层次，分别报告位姿误差、接触时序、旧伤漂移以及画面可读性。当前未训练神经网络。
