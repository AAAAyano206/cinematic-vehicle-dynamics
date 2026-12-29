# 导出复核

Python 3.11.15、MuJoCo 3.4.0、NumPy 1.26.4，Apple Silicon。

- `python -B -m unittest -v` 通过 **7/7**，约 2.5 秒。含原四车轨迹校验、永久压缩、主接触拓扑、移车对照和剪辑末帧插值。
- `python -B pileup.py --write` 成功写出两个求解分支，约 2.6 秒。接触数、冲量、永久压缩及原四车位置误差与历史摘要一致。
- 验证为 CPU 物理复算，跨平台数值一致性待验证。
