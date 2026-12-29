# 双车全程求解

在同级[主仓实验](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-register)运行 code/lock.py，驱动按源码哈希编译此处的 C++17 共享库。参数和数组布局以 code/model.py 为准。只使用片头状态与驾驶控制。每车刚体含平动和角动量，轮心三向位移，八轮相互独立。顶棚支座接地屈服后缩短力臂。无有限元实测材料标定，轮胎相位近似，悬架缺少铰点闭环。代理点和合并碰撞盒未覆盖薄壁。只作为退回实验。
