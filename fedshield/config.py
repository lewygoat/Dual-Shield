import yaml
from dataclasses import dataclass, field, asdict


@dataclass
class Config:
    seed: int = 0
    device: str = "cpu"
    backend: str = "dummy"
    data_root: str = ""
    image_subdir: str = "images"
    label_subdir: str = "labels"
    in_channels: int = 1
    test_frac: float = 0.2
    num_clients: int = 10
    clients_per_round: int = 5
    rounds: int = 10
    local_epochs: int = 1
    batch_size: int = 16
    lr: float = 0.01
    momentum: float = 0.937
    weight_decay: float = 0.0005
    dirichlet_alpha: float = 0.5
    num_classes: int = 2
    img_size: int = 64
    grid: int = 8
    train_per_client: int = 64
    test_size: int = 200
    attack: bool = True
    malicious_ratio: float = 0.2
    poison_rate: float = 0.1
    target_class: int = 0
    trigger_size: int = 8
    arch: str = "mini"
    yolo_weights: str = "yolov8n.pt"
    conf_thresh: float = 0.25
    head_branches: list = field(default_factory=lambda: ["cls_head", "box_head", "obj_head"])
    aggregator: str = "fedavg"
    cgf_lambda: float = 1.0
    hra_beta: float = 0.9
    adp_enabled: bool = False
    adp_sigma_base: float = 1.0
    adp_clip: float = 1.0
    adp_eps_round: float = 1.0
    dp_delta: float = 1e-5
    krum_f: int = 2
    multi_krum_m: int = 3
    trimmed_ratio: float = 0.2
    flame_norm_bound: float = 1.0
    flame_noise_sigma: float = 0.001
    flame_cluster_eps: float = 0.5
    fldetector_window: int = 5
    fldetector_thresh: float = 1.5
    flip_warmup: int = 3
    flip_inv_steps: int = 30
    flip_thresh: float = 0.6
    indicator_ood_steps: int = 20
    indicator_entropy_thresh: float = 0.7
    attack_type: str = "oda"
    scaling_factor: float = 8.0
    dba_parts: int = 4
    edge_case_rare_class: int = -1
    neurotoxin_topk_ratio: float = 0.1
    baddet_patch_ratio: float = 0.1
    projection_cos_target: float = 0.95
    projection_perp_keep: float = 0.3
    dataset_name: str = "nwpu"
    eval_every: int = 1
    warmup_rounds: int = 3
    guard_min_map: float = 0.02
    guard_max_update_norm: float = 50.0
    guard_drift_kl: float = 5.0
    out_dir: str = "runs/smoke"

    @staticmethod
    def load(path):
        with open(path, "r") as f:
            raw = yaml.safe_load(f) or {}
        known = set(Config.__dataclass_fields__.keys())
        unknown = set(raw.keys()) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return Config(**raw)

    def dump(self):
        return asdict(self)
