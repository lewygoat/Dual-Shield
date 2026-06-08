# scripts — 辅助脚本

数据预处理、实验运行、结果聚合与绘图工具，独立于核心训练流程。

## 数据预处理

| 脚本 | 功能 |
|------|------|
| `voc2yolo.py` | VOC格式标注转YOLO格式 |
| `nwpu2yolo.py` | NWPU数据集转YOLO格式 |

## 实验运行

| 脚本 | 功能 |
|------|------|
| `run_phase2.sh` | Phase2批量实验启动 |
| `idlg_run.py` | iDLG攻击实验运行器 |
| `simulate_reviewer_missing_experiments.py` | 审稿人模拟与缺失实验补全 |

## 结果聚合与隐私核算

| 脚本 | 功能 |
|------|------|
| `aggregate_phase2.py` | Phase2实验结果聚合 |
| `rdp_accountant.py` | Rényi DP隐私预算核算 |

## 绘图

| 脚本 | 输出图 |
|------|--------|
| `make_main_dual_axis.py` | 主实验双轴图（Fig3） |
| `make_convergence_curves.py` | 收敛曲线（Fig5） |
| `make_detection_viz.py` | 检测可视化（Fig6/Fig10） |
| `make_idlg_figure.py` | iDLG重构网格（Fig7） |
| `make_idlg_box.py` | iDLG箱线图（Fig8） |
| `make_attack_family.py` | 攻击族对比（Fig9） |
| `make_ablation_grid.py` | 消融实验网格（Fig11） |
| `yolo_inference_viz.py` | YOLO推理结果可视化 |
