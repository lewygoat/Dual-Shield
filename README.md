# FedShield-OD

Reference implementation for **Dual-Shield Federated Object Detection: Backdoor Defense and Adaptive Differential Privacy in Heterogeneous Edge Networks**.

FedShield-OD combines **Cosine Gradient Filtering (CGF)** with **Heterogeneous Reputation Aggregation (HRA)** as the defense shield, and an **Adaptive Differential Privacy (ADP)** noise mechanism as the privacy shield. The framework is benchmarked on remote-sensing detection (NWPU VHR-10, DIOR) and a 10-class COCO subset, across seven aggregation baselines and five backdoor attack families.

## Highlights

- **Two backbones**: YOLOv8n (default, fast) and Faster R-CNN (heavy, for size-robust checks).
- **Defense aggregators**: FedAvg, Krum, Multi-Krum, Median, Trimmed Mean, FLAME, FLDetector, FLIP, BackdoorIndicator, CGF-only, HRA-only, **FedShield (CGF + HRA + ADP)**.
- **Backdoor attacks**: ODA / BadNets, BadDet, DBA, Edge-case, Scaling, Neurotoxin, Projection (adaptive).
- **Privacy accountant**: per-client RDP accountant for the ADP noise budget.
- **Reproducible**: every figure / table in the paper maps to one YAML config under `configs/`.

## Installation

```bash
git clone https://github.com/<your-username>/fedshield-od.git
cd fedshield-od
pip install -r requirements.txt
```

Tested with Python 3.10, PyTorch 2.1 on Linux (CUDA) and macOS (MPS).

## Data preparation

This repository does **not** ship datasets. Download them yourself and place under `../data/` (or any path) and set `data_root` in the YAML.

| Dataset | Source | Suggested layout |
|---|---|---|
| NWPU VHR-10 | http://www.escience.cn/people/JunweiHan/NWPU-VHR-10.html | `data/NWPU/positive image set/`, `data/NWPU/labels/` |
| DIOR | https://gcheng-nwpu.github.io/ | `data/DIOR/JPEGImages-trainval/`, `data/DIOR/labels/` |
| COCO subset | https://cocodataset.org/ | `data/COCO-subset/images/`, `data/COCO-subset/labels/` |

Annotations must be in YOLO format (`<cls> <cx> <cy> <w> <h>`, normalized). Helper scripts `scripts/nwpu2yolo.py` and `scripts/voc2yolo.py` convert from the original formats.

Pretrained YOLOv8n weights (`yolov8n.pt`) are not included; obtain them from [Ultralytics](https://github.com/ultralytics/assets/releases) and place at the repo root.

## Quick start

Single command to reproduce the main NWPU experiment with FedShield:

```bash
python run.py --config configs/nwpu_main.yaml
```

Override any field with `--set key=value`:

```bash
python run.py --config configs/nwpu_main.yaml \
  --set rounds=40 aggregator=fedshield attack_type=projection \
        adp_enabled=true out_dir=runs/demo
```

Results land in `runs/<out_dir>/history.json` together with the resolved `config.json`.

## Full experiment matrix

| Group | Description | Driver |
|---|---|---|
| **R1** | Main comparison (FedAvg vs FedShield vs FedShield-NoDP) | `scripts/run_phase2.sh` |
| **R2** | Ablation: CGF-only / HRA-only | override `aggregator` |
| **R3** | Defense baselines (Krum, Median, FLAME, BackdoorIndicator) | override `aggregator` |
| **R4** | Attack family (ODA, Scaling, Edge-case) | override `attack_type` |
| **R5** | Adaptive vs fixed σ across ε ∈ {2, 4, 8} | override `adp_sigma_base`, `adp_eps_round` |
| **R6** | Sensitivity grid (`eps_round`, `malicious_ratio`) | override flags |
| **X1** | Adaptive projection attack | `attack_type=projection` |
| **Y1** | Cross-domain (COCO subset) | `configs/coco_subset.yaml` |
| **Y2** | Scale (`num_clients` ∈ {25, 50}) | override `num_clients` |
| **Y3** | Local-epoch sensitivity | override `local_epochs` |
| **Z1** | Non-IID severity (Dirichlet α) | override `dirichlet_alpha` |
| **Z2** | CGF λ sensitivity | override `cgf_lambda` |
| **Z3** | Per-round client profiling | inspect `history.json` diagnostics |

The phase-2 main runs:

```bash
bash scripts/run_phase2.sh
```

After all runs finish, aggregate metrics:

```bash
python scripts/aggregate_phase2.py
```

## Repository layout

```
fedshield-od/
├── run.py                 # entrypoint, dispatches to YOLO / Faster R-CNN engine
├── configs/               # YAML configs, one per experiment cell
├── fedshield/
│   ├── config.py          # dataclass with all hyperparameters
│   ├── data.py            # synthetic data backend (smoke tests)
│   ├── data_real.py       # real-image backend (NWPU / DIOR / COCO)
│   ├── attacks.py         # update-level attacks (Scaling, Neurotoxin, Projection)
│   ├── aggregate.py       # 11 aggregators including FedShield
│   ├── guards.py          # runtime sanity guards (loss, norm, KL)
│   ├── model.py           # MiniDetector reference model
│   ├── yolo_model.py      # YOLOv8n wrapper (Ultralytics)
│   ├── yolo_engine.py     # FL training loop for YOLO
│   ├── yolo_metrics.py    # mAP / ASR evaluators (YOLO)
│   ├── frcnn_model.py     # Faster R-CNN wrapper (torchvision)
│   ├── frcnn_engine.py    # FL training loop for Faster R-CNN
│   └── metrics.py         # generic mAP / ASR utilities
└── scripts/
    ├── run_phase2.sh      # main reproduction driver
    ├── aggregate_phase2.py
    ├── make_*.py          # figure-generation scripts
    ├── nwpu2yolo.py       # dataset conversion
    ├── voc2yolo.py
    └── rdp_accountant.py  # RDP privacy accountant
```

## Reproducibility notes

- Every run writes its resolved `config.json` next to `history.json`, so reported numbers are tied to exact hyperparameters.
- Seeds for client sampling and Dirichlet partition are derived from `cfg.seed`; the main results use seeds `{0, 1, 2}` and report the mean.
- DP noise is drawn fresh each round; the RDP accountant in `scripts/rdp_accountant.py` is consistent with Mironov 2017.

## Citation

If you use this code, please cite:

```bibtex
@article{fedshield2026,
  title   = {Dual-Shield Federated Object Detection: Backdoor Defense and Adaptive
             Differential Privacy in Heterogeneous Edge Networks},
  author  = {Anonymous},
  journal = {TBA},
  year    = {2026}
}
```

## License

Released under the MIT License — see [LICENSE](LICENSE) for details.

## Acknowledgements

- Ultralytics YOLOv8 (model and NMS utilities)
- torchvision Faster R-CNN
- NWPU VHR-10 and DIOR remote-sensing benchmarks
