# 如何检查这轮研究能否自主改进

## 先区分三种继承

- 沿用神经网络权重。看 [12 个种子](results/gpu.json)，各代都重建优化器。
- 沿用物理父模型或误差状态。看 [参数搜索](results/particles.json) 的 parent、chosen 和 factor。选样指对已知轨迹加权取子集，所有训练参考已经可用，不能声称节省观测成本。
- 改写产生研究方法的代码。看 [研究请求](results/dispatch.json)、[提案生成器](transform.py) 和[实测快照](projected.py)。接受一次源码变化，仍需证明有历史的研究者能持续超过同预算从头研究的研究者。当前切断覆盖模型内部状态，未提供独立空白 Codex 会话的等预算研究反事实。

## 流程与负责方

```mermaid
flowchart TD
  Dev["公开训练观测"] --> Run["模型拟合与真实轨迹积分"]
  Run --> Critic["A3 反例与训练损失"]
  Critic --> Dispatch["分派程序和 A0 审查"]
  Dispatch --> A2["A2 阅读论文与提出新表示"]
  Dispatch --> A4["A4 重写算法与最简消融"]
  Dispatch --> A1["A1 可达性与计算预算"]
  A2 --> Freeze["审核源码并锁定运行版本"]
  A4 --> Freeze
  Freeze --> Run
  Freeze --> Controls["亲代、单切、双切、清空与独立无历史"]
  A1 --> Controls
  Controls --> Fixed["原始固定回归"]
  Fixed --> Check["A5 独立否决"]
  Check -->|否决| Log["A6 保存反例和版本"]
  Log --> Dispatch
  Check -->|全部前置门槛通过| Blind["独立物理系统双批，尚未开启"]
  Blind --> Decision["A0 核验与裁决"]
```

图中发消息和源码复核通过当前 Codex 会话完成。运行环境需要由调用者提供已有角色会话和消息接口，单独克隆仓库无法凭空启动模型。没有授予候选程序修改裁判、发布或访问密钥的能力。工作区不提供身份隔离，验收不得依赖文件名保密。

## 复验入口

在主仓根目录使用 Python 3.15.2、NumPy 2.5.5、Node.js。物理重跑还需要 C++17 工具链。不要给 Python 使用 -O。归档核对只读，不启动新训练。

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
d=research/2026-12-30-kernel
node "$d/check-bridge.mjs"
python3 -B "$d/check-rounds.py"
python3 -B "$d/check-evidence.py"
python3 -B "$d/feedback.py"
python3 -B "$d/transfer-request.py"
```

[固定评估](review/first.md) · [物理异频独立判决](review/final.md) · [封存协议](review/protocol.md) · [源码与证据核对](review/evidence.md)

同一份证据有多份镜像，独立科研样本数按物理系统和输入划分。无影片、原片、真人评价或摄影模型调用。所有数据来自项目已公开的合成物理台架。
