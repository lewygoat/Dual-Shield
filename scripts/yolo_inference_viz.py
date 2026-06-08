"""
yolo_inference_viz.py — Generate the 3-row detection visualisation (Fig.10).

Rows:
    Row A — GT boxes (green)
    Row B — FedAvg + ODA attack predictions (red boxes show triggered errors)
    Row C — Dual-Shield predictions (green = correct, blue = recovered)

Output (consumed by Fig.10):
    runs/yolo_viz/row_a/sample_<i>.png
    runs/yolo_viz/row_b/sample_<i>.png
    runs/yolo_viz/row_c/sample_<i>.png
    runs/yolo_viz/grid.png            -- 3xN matplotlib stitched grid

This is a SKELETON. TODO blocks mark what must be filled before running.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class YoloVizConfig:
    dataset_root: str
    image_list: list           # file names to visualise, length == num_samples
    out_dir: str
    image_size: int
    conf_threshold: float
    iou_threshold: float
    ckpt_fedavg_attacked: str  # weights after FedAvg + ODA backdoor
    ckpt_dualshield: str       # weights after Dual-Shield + ODA backdoor
    trigger_patch: str         # path to ODA trigger patch png
    trigger_pos: list          # [x, y] insertion top-left in pixels
    class_names: list
    device: str


def load_config(path: str) -> YoloVizConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return YoloVizConfig(**raw)


def load_yolo_model(ckpt_path: str, device: str):
    """TODO: load ultralytics YOLO model from ckpt_path."""
    raise NotImplementedError


def load_image_with_trigger(image_path: str, trigger_path: str,
                             trigger_pos: list, attacked: bool):
    """TODO: read image; if attacked, paste the ODA trigger patch at trigger_pos.
    Return numpy HxWxC uint8 RGB."""
    raise NotImplementedError


def load_gt_boxes(label_path: str, image_size: int):
    """TODO: parse NWPU label file '(x1,y1),(x2,y2),class' lines.
    Return list of (cls, x1, y1, x2, y2)."""
    raise NotImplementedError


def predict(model, image_np, conf: float, iou: float):
    """TODO: run model.predict, return list of (cls, x1, y1, x2, y2, conf)."""
    raise NotImplementedError


def draw_boxes(image_np, boxes, color, class_names, save_path: str) -> None:
    """TODO: draw rectangles + labels with PIL ImageDraw, save PNG."""
    raise NotImplementedError


def stitch_grid(row_a_dir: Path, row_b_dir: Path, row_c_dir: Path,
                 save_path: Path) -> None:
    """TODO: matplotlib 3xN subplot stitching with column titles."""
    raise NotImplementedError


def run(cfg: YoloVizConfig) -> None:
    out_root = Path(cfg.out_dir)
    row_a = out_root / "row_a"; row_a.mkdir(parents=True, exist_ok=True)
    row_b = out_root / "row_b"; row_b.mkdir(parents=True, exist_ok=True)
    row_c = out_root / "row_c"; row_c.mkdir(parents=True, exist_ok=True)

    # TODO: m_fedavg = load_yolo_model(cfg.ckpt_fedavg_attacked, cfg.device)
    # TODO: m_dual   = load_yolo_model(cfg.ckpt_dualshield, cfg.device)

    for i, name in enumerate(cfg.image_list):
        # TODO: img_clean = load_image_with_trigger(.., attacked=False)
        # TODO: img_attk  = load_image_with_trigger(.., attacked=True)
        # TODO: gt_boxes  = load_gt_boxes(...)
        # TODO: pred_b    = predict(m_fedavg, img_attk, ...)
        # TODO: pred_c    = predict(m_dual,   img_attk, ...)
        # TODO: draw_boxes(img_clean, gt_boxes, color=(0,255,0), ..., row_a / f"sample_{i}.png")
        # TODO: draw_boxes(img_attk,  pred_b,   color=(255,0,0), ..., row_b / f"sample_{i}.png")
        # TODO: draw_boxes(img_attk,  pred_c,   color=(0,128,255), ..., row_c / f"sample_{i}.png")
        pass

    # TODO: stitch_grid(row_a, row_b, row_c, out_root / "grid.png")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YOLO inference viz skeleton")
    p.add_argument("--config", type=str, required=True,
                   help="Path to yolo_viz.yaml")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    run(cfg)


if __name__ == "__main__":
    main()
