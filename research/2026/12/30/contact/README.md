# 接触面统一 · vehicle-dynamics

[主仓实验、视频与完整运行依赖](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-30-contact/)

[anchor.py](anchor.py) · [damper.py](damper.py) · [damping.json](damping.json) · [dense.py](dense.py) · [door.md](door.md) · [door.py](door.py) · [envelope.py](envelope.py) · [feedback.json](feedback.json) · [feedback.py](feedback.py) · [material.py](material.py) · [nearest.py](nearest.py) · [pairs.json](pairs.json) · [patch.py](patch.py) · [pose.json](pose.json) · [pose.py](pose.py) · [recheck.py](recheck.py) · [recover.py](recover.py) · [recovery.json](recovery.json) · [register.py](register.py) · [rejected.npz](rejected.npz) · [search.json](search.json) · [search.py](search.py) · [signed.json](signed.json) · [signed.py](signed.py) · [solver](solver) · [steer-rates.json](steer-rates.json) · [surface.py](surface.py) · [sweep.json](sweep.json) · [top-rates.json](top-rates.json) · [traction-audit.md](traction-audit.md) · [traction.py](traction.py) · [unilateral.py](unilateral.py)

原始文件按主仓目录布局运行。车轮渲染采样与物理支承分开量测，Near 保住约 22.10 米持续滑行，完整轮面力矩反馈退步，联合验收未通过。120 帧三维预演和 24 帧生成片分开验收，维持 P1。
