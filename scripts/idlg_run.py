"""
idlg_run.py — iDLG gradient inversion attack runner.

Goal:
    Quantify how the proposed \\adp{} module degrades reconstruction quality
    of leaked gradients under varying privacy budgets (epsilon).

Output (consumed by Fig.7):
    runs/idlg/eps_<eps>/sample_<i>.png   -- reconstructed image
    runs/idlg/metrics.csv                -- (eps, sample_id, psnr, ssim, mse)

Victim model is a small ConvNet (LeNet-style, sigmoid activations) consistent
with the original iDLG / DLG papers. Inputs are 32x32 RGB crops sampled from
NWPU VHR-10 positive images, labelled via the per-image annotation file.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


# ----------------------------- config -----------------------------

@dataclass
class IDLGConfig:
    dataset_root: str
    out_dir: str
    image_size: int
    num_samples: int
    eps_list: list
    delta: float
    clip_norm: float
    sigma_map: dict
    iters: int
    lr: float
    tv_weight: float
    device: str
    seed: int


def load_config(path: str) -> IDLGConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return IDLGConfig(**raw)


# ----------------------------- victim model -----------------------------

class LeNetSigmoid(nn.Module):
    """LeNet-style ConvNet with sigmoid activations.

    Sigmoid (rather than ReLU) keeps gradients smooth, which is the original
    iDLG setting and improves L-BFGS convergence."""

    def __init__(self, num_classes: int = 10, image_size: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 12, kernel_size=5, padding=2, stride=2)
        self.conv2 = nn.Conv2d(12, 12, kernel_size=5, padding=2, stride=2)
        self.conv3 = nn.Conv2d(12, 12, kernel_size=5, padding=2, stride=1)
        flat = 12 * (image_size // 4) * (image_size // 4)
        self.fc = nn.Linear(flat, num_classes)

    def forward(self, x):
        x = torch.sigmoid(self.conv1(x))
        x = torch.sigmoid(self.conv2(x))
        x = torch.sigmoid(self.conv3(x))
        x = x.flatten(1)
        return self.fc(x)


def build_victim_model(num_classes: int, image_size: int, device: str):
    model = LeNetSigmoid(num_classes=num_classes, image_size=image_size).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(True)
    return model


# ----------------------------- data -----------------------------

NWPU_NUM_CLASSES = 10


def _parse_label_file(label_path: Path):
    boxes = []
    if not label_path.exists():
        return boxes
    line_re = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*(\d+)")
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = line_re.search(line)
        if not m:
            continue
        x1, y1, x2, y2, c = map(int, m.groups())
        boxes.append((c - 1, x1, y1, x2, y2))
    return boxes


def sample_target_batch(dataset_root: str, image_size: int, num_samples: int,
                         seed: int, device: str):
    root = Path(dataset_root)
    image_dir = root / "positive image set"
    label_dir = root / "ground truth"

    image_files = sorted(image_dir.glob("*.jpg"))
    rng = random.Random(seed)
    rng.shuffle(image_files)

    picks_images = []
    picks_labels = []
    picks_ids = []

    for img_path in image_files:
        if len(picks_images) >= num_samples:
            break
        label_path = label_dir / f"{img_path.stem}.txt"
        boxes = _parse_label_file(label_path)
        if not boxes:
            continue
        cls, x1, y1, x2, y2 = boxes[0]
        if cls < 0 or cls >= NWPU_NUM_CLASSES:
            continue
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        bw, bh = max(x2 - x1, 16), max(y2 - y1, 16)
        side = int(max(bw, bh) * 1.4)
        half = side // 2

        img = Image.open(img_path).convert("RGB")
        W, H = img.size
        left = max(0, min(W - side, cx - half))
        upper = max(0, min(H - side, cy - half))
        right = min(W, left + side)
        lower = min(H, upper + side)
        crop = img.crop((left, upper, right, lower)).resize(
            (image_size, image_size), Image.BICUBIC)

        arr = np.asarray(crop, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)

        picks_images.append(tensor)
        picks_labels.append(torch.tensor([cls], dtype=torch.long, device=device))
        picks_ids.append(img_path.stem)

    if len(picks_images) < num_samples:
        raise RuntimeError(
            f"Only {len(picks_images)} valid images found in {image_dir} "
            f"(need {num_samples}).")

    return picks_images, picks_labels, picks_ids


# ----------------------------- gradient + DP -----------------------------

def compute_true_gradient(model, image, label):
    model.zero_grad()
    out = model(image)
    loss = F.cross_entropy(out, label)
    grads = torch.autograd.grad(loss, list(model.parameters()),
                                create_graph=False, retain_graph=False)
    return [g.detach().clone() for g in grads]


def apply_adp_noise(gradients, eps: float, sigma: float, clip_norm: float):
    total_norm = torch.sqrt(sum((g.pow(2).sum() for g in gradients)))
    scale = (clip_norm / (total_norm + 1e-12)).clamp(max=1.0)
    clipped = [g * scale for g in gradients]
    if sigma <= 0:
        return clipped
    noisy = [g + sigma * torch.randn_like(g) for g in clipped]
    return noisy


# ----------------------------- iDLG core -----------------------------

def idlg_reconstruct(model, leaked_gradients, image_shape, iters: int,
                      lr: float, tv_weight: float, device: str,
                      true_label: torch.Tensor, clip_norm: float = 1.0):
    dummy = (torch.rand(image_shape, device=device) * 0.5 + 0.25).clone()
    dummy.requires_grad_(True)
    optimizer = torch.optim.Adam([dummy], lr=lr)
    label = true_label.detach().clone()
    last_finite = dummy.detach().clone()

    for step in range(iters):
        optimizer.zero_grad()
        out = model(dummy)
        loss = F.cross_entropy(out, label)
        grads = torch.autograd.grad(loss, list(model.parameters()),
                                    create_graph=True)
        total_norm = torch.sqrt(sum((g.pow(2).sum() for g in grads)) + 1e-12)
        scale = torch.clamp(clip_norm / total_norm, max=1.0)
        clipped = [g * scale for g in grads]
        grad_diff = sum(((g - l).pow(2).sum() for g, l in zip(clipped, leaked_gradients)))
        dx = dummy[:, :, :, 1:] - dummy[:, :, :, :-1]
        dy = dummy[:, :, 1:, :] - dummy[:, :, :-1, :]
        tv = dx.abs().mean() + dy.abs().mean()
        total = grad_diff + tv_weight * tv
        total.backward()
        optimizer.step()
        with torch.no_grad():
            dummy.clamp_(0.0, 1.0)
        if torch.isfinite(dummy).all():
            last_finite = dummy.detach().clone()
        else:
            break

    return last_finite.clamp(0.0, 1.0)


# ----------------------------- metrics + io -----------------------------

def compute_metrics(reconstructed: torch.Tensor, ground_truth: torch.Tensor):
    rec = reconstructed.squeeze(0).permute(1, 2, 0).cpu().numpy()
    gt = ground_truth.squeeze(0).permute(1, 2, 0).cpu().numpy()
    rec = np.clip(rec, 0.0, 1.0)
    gt = np.clip(gt, 0.0, 1.0)
    mse = float(np.mean((rec - gt) ** 2))
    psnr = float(peak_signal_noise_ratio(gt, rec, data_range=1.0))
    ssim = float(structural_similarity(gt, rec, channel_axis=2, data_range=1.0))
    return {"psnr": psnr, "ssim": ssim, "mse": mse}


def save_visualization(image_tensor: torch.Tensor, save_path: Path) -> None:
    arr = image_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(save_path)


# ----------------------------- main loop -----------------------------

def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run(cfg: IDLGConfig) -> None:
    set_global_seed(cfg.seed)
    out_root = Path(cfg.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    csv_path = out_root / "metrics.csv"
    log_path = out_root / "run.log"

    device = cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu"

    images, labels, ids = sample_target_batch(
        cfg.dataset_root, cfg.image_size, cfg.num_samples, cfg.seed, device)

    save_root_gt = out_root / "gt"
    save_root_gt.mkdir(exist_ok=True)
    for i, img in enumerate(images):
        save_visualization(img, save_root_gt / f"sample_{i}_{ids[i]}.png")

    model = build_victim_model(num_classes=NWPU_NUM_CLASSES,
                                image_size=cfg.image_size, device=device)

    with open(csv_path, "w", newline="", encoding="utf-8") as fp, \
         open(log_path, "w", encoding="utf-8") as lg:
        writer = csv.writer(fp)
        writer.writerow(["eps", "sample_id", "image_id", "psnr", "ssim", "mse",
                          "seconds"])
        lg.write(f"device={device} samples={cfg.num_samples} "
                 f"eps_list={cfg.eps_list}\n")
        lg.flush()

        for eps in cfg.eps_list:
            eps_dir = out_root / f"eps_{eps}"
            eps_dir.mkdir(exist_ok=True)
            sigma = float(cfg.sigma_map.get(eps, cfg.sigma_map.get(str(eps), 0.0)))
            lg.write(f"\n=== eps={eps}  sigma={sigma} ===\n"); lg.flush()

            for i, (img, lab) in enumerate(zip(images, labels)):
                t0 = time.time()
                g_true = compute_true_gradient(model, img, lab)
                g_priv = apply_adp_noise(g_true, eps, sigma, cfg.clip_norm)
                recon = idlg_reconstruct(
                    model, g_priv, img.shape, cfg.iters, cfg.lr,
                    cfg.tv_weight, device, lab, clip_norm=cfg.clip_norm)
                metrics = compute_metrics(recon, img)
                save_visualization(recon, eps_dir / f"sample_{i}_{ids[i]}.png")
                dt = time.time() - t0
                writer.writerow([eps, i, ids[i], metrics["psnr"],
                                  metrics["ssim"], metrics["mse"], f"{dt:.1f}"])
                fp.flush()
                lg.write(f"eps={eps} sample={i} id={ids[i]} "
                         f"psnr={metrics['psnr']:.2f} ssim={metrics['ssim']:.3f} "
                         f"dt={dt:.1f}s\n"); lg.flush()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="iDLG runner")
    p.add_argument("--config", type=str, required=True,
                   help="Path to idlg.yaml")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    run(cfg)


if __name__ == "__main__":
    main()
