# 研究归档与模块边界

本仓的可安装程序位于 [cinematic_vehicle_dynamics](../cinematic_vehicle_dynamics)。历史研究放在 heritage，保留原始路径、读我文件和当时的失败记录。三个主分支通过 Git 子树合并，原提交均为本仓 main 的祖先，未压缩为单次快照。历史说明中提到的外部路径、旧机位和论文指标仅适用于各自实验。

| 原项目 | 迁入的主分支提交 | 作用 |
| --- | --- | --- |
| [urban-pileup-physics](../heritage/urban-pileup-physics) | 20825bf159a537b5d0df95b795000de8c3935fef | 连环碰撞、偏置追尾、载荷分流、翻滚与步长 |
| [vehicle-damage-memory](../heritage/vehicle-damage-memory) | bf16674fa09eef12b1e07d3f5ec3f389cca3e4ce | 部件坐标、旧伤冻结、永久压溃和顶棚 |
| [vehicle-contact-timeline](../heritage/vehicle-contact-timeline) | 250fd27a3f728f7e13398ecbf0e78f1636992b6a | 接触时钟、路缘、双车干涉与金库旧实验 |
| [material-response-lab](../heritage/material-response-lab) | 84c983e4def728cba2b85ae633835d7502236985 的三个目录 | 仅 P6.5、P6.5b 和 P7 玻璃与碎片研究。[原仓](https://github.com/AAAAyano206/material-response-lab)保留独立材质研究。 |

最初三仓各自的实验依赖不互通。例如十车连环碰撞需要单独的 MuJoCo，历史成片依赖外观输入。保留历史供复核。常规安装不需要这些依赖，也不会读取 heritage 下的轨迹。

## 旧实验的核心如何移入

| 主仓来源 | 新入口 |
| --- | --- |
| P3 vector 与 P4 tandem 的 motion | chassis.py 与 contact.py，四轮动态和圆角接触几何 |
| P6 rupture 的 side | impact.py，接触内求力、写回双车速度和长期车损 |
| P5 crush 的 contact 及 P6 load | pads.py 与 rear.py，近远双路径、共同作用点和卡扣阈值 |
| P7 inversion 的 dynamics 和 convergence | rollover.py 与 engine.py，冻结 63 号几何，统一局部点位顺序，移除外部轨迹加载 |
| 本次新增 | viewer.py 画检查片，dataset.py 导出时序监督，tests 提供独立回归 |

在完整克隆中可以自行核对三棵快照。将下面的变量换成表中另两组即可检查其余项目。

```bash
name=urban-pileup-physics
commit=20825bf159a537b5d0df95b795000de8c3935fef
git merge-base --is-ancestor "$commit" HEAD
git diff --exit-code "$commit^{tree}" "HEAD:heritage/$name"
```

[主仓的制作与交付流程](https://github.com/AAAAyano206/epic-scene-replication)继续维护摄影、世界模型、素材和全片验收。这里维护模型、数值输出、诊断影像及其测试。
