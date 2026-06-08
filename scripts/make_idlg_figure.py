"""
make_idlg_figure.py — assemble Fig.7 from real iDLG reconstructions.

Layout:
    5 rows (samples) x 5 columns (GT, eps=inf, eps=8, eps=4, eps=1)
    PSNR / SSIM annotated under each reconstruction cell.

Input:
    runs/idlg/metrics.csv
    runs/idlg/gt/sample_*.png
    runs/idlg/eps_<eps>/sample_*.png

Output:
    ../实验结果/figure/Fig7_iDLG_reconstruction_grid.{png,pdf}
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
RUNS = PROJECT_ROOT / "实验代码" / "runs" / "idlg"
OUT_DIR = PROJECT_ROOT / "实验结果" / "figure"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EPS_ORDER = [100.0, 8.0, 4.0, 2.0]
COL_TITLES = ["Ground truth", r"$\varepsilon=\infty$",
              r"$\varepsilon=8$", r"$\varepsilon=4$", r"$\varepsilon=2$",
              r"$|\mathrm{GT}-\mathrm{rec}_{\varepsilon=4}|$"]
DELTA_EPS = 4.0


def load_metrics():
    table = {}
    with open(RUNS / "metrics.csv", "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            key = (float(row["eps"]), int(row["sample_id"]))
            table[key] = {
                "image_id": row["image_id"],
                "psnr": float(row["psnr"]),
                "ssim": float(row["ssim"]),
            }
    return table


def load_image(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def main():
    metrics = load_metrics()
    n_samples = 5
    n_cols = 1 + len(EPS_ORDER) + 1

    fig, axes = plt.subplots(n_samples, n_cols,
                              figsize=(n_cols * 1.6, n_samples * 1.85),
                              dpi=180)

    image_ids = []
    for s in range(n_samples):
        image_ids.append(metrics[(EPS_ORDER[0], s)]["image_id"])

    gt_paths = sorted((RUNS / "gt").glob("sample_*.png"))
    gt_lookup = {p.stem.split("_", 2)[-1]: p for p in gt_paths}

    for s in range(n_samples):
        img_id = image_ids[s]
        gt_path = gt_lookup.get(img_id)
        if gt_path is None:
            gt_path = gt_paths[s]
        gt_img = load_image(gt_path)
        ax = axes[s, 0]
        ax.imshow(gt_img)
        ax.set_xticks([]); ax.set_yticks([])
        if s == 0:
            ax.set_title(COL_TITLES[0], fontsize=9)
        ax.set_ylabel(f"S{s+1}\nID {img_id}", fontsize=7, rotation=0,
                       ha="right", va="center", labelpad=18)

        delta_recon = None
        for ci, eps in enumerate(EPS_ORDER):
            ax = axes[s, ci + 1]
            recon_path = list((RUNS / f"eps_{eps}").glob(
                f"sample_{s}_*.png"))
            if not recon_path:
                ax.axis("off")
                continue
            recon = load_image(recon_path[0])
            if abs(eps - DELTA_EPS) < 1e-6:
                delta_recon = recon
            ax.imshow(recon)
            ax.set_xticks([]); ax.set_yticks([])
            if s == 0:
                ax.set_title(COL_TITLES[ci + 1], fontsize=9)
            m = metrics[(eps, s)]
            ax.set_xlabel(
                f"PSNR {m['psnr']:.1f}\nSSIM {m['ssim']:.2f}",
                fontsize=7, labelpad=2)

        ax_delta = axes[s, n_cols - 1]
        if delta_recon is not None:
            gt_f = gt_img.astype(np.float32)
            rc_f = delta_recon.astype(np.float32)
            if rc_f.shape != gt_f.shape:
                rc_f = np.asarray(Image.fromarray(delta_recon).resize(
                    (gt_f.shape[1], gt_f.shape[0]), Image.BILINEAR),
                    dtype=np.float32)
            delta = np.abs(gt_f - rc_f).mean(axis=2)
            delta_norm = delta / (delta.max() + 1e-8)
            ax_delta.imshow(delta_norm, cmap="inferno", vmin=0.0, vmax=1.0)
        else:
            ax_delta.axis("off")
        ax_delta.set_xticks([]); ax_delta.set_yticks([])
        if s == 0:
            ax_delta.set_title(COL_TITLES[-1], fontsize=9)

    fig.suptitle(
        "iDLG reconstruction under adaptive differential privacy",
        fontsize=10, y=0.995)
    fig.tight_layout(rect=[0.03, 0.0, 1.0, 0.975])

    png_path = OUT_DIR / "Fig7_iDLG_reconstruction_grid.png"
    pdf_path = OUT_DIR / "Fig7_iDLG_reconstruction_grid.pdf"
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"saved {png_path}")
    print(f"saved {pdf_path}")


if __name__ == "__main__":
    main()
