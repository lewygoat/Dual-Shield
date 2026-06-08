# configs — 实验配置

各实验对应的YAML超参文件，由 `run.py --config` 加载。

| 文件 | 用途 |
|------|------|
| `nwpu_main.yaml` | NWPU数据集主实验配置 |
| `nwpu_smoke.yaml` | NWPU烟雾测试（短轮次冒烟） |
| `smoke.yaml` | 通用烟雾测试 |
| `yolo_gate.yaml` | YOLO门控机制实验 |
| `yolo_micro_a.yaml` | YOLO微型实验A组 |
| `yolo_micro_b.yaml` | YOLO微型实验B组 |
| `yolo_viz.yaml` | YOLO可视化推理配置 |
| `idlg.yaml` | iDLG梯度重构攻击实验 |
| `idlg_eps2.yaml` | iDLG在ε=2隐私预算下的实验 |
| `idlg_new.yaml` | iDLG新版配置 |
