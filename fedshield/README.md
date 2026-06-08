# fedshield — 核心源码包

双盾联邦防御框架的全部源码模块。

| 文件 | 模块职责 |
|------|---------|
| `config.py` | 配置解析与全局参数 |
| `data.py` | 数据加载与联邦分片 |
| `data_real.py` | 真实数据集（NWPU等）适配 |
| `model.py` | 通用模型定义 |
| `yolo_model.py` | YOLOv8检测模型封装 |
| `engine.py` | 通用训练/评估循环 |
| `yolo_engine.py` | YOLO专用训练引擎 |
| `guards.py` | 双盾防御（后门检测+自适应DP）实现 |
| `aggregate.py` | 联邦聚合算法 |
| `metrics.py` | 通用评估指标 |
| `yolo_metrics.py` | 检测任务mAP等指标 |
| `__init__.py` | 包初始化 |
