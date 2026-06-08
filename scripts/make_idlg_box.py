from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
RUNS = PROJECT_ROOT / "实验代码" / "runs" / "idlg"
OUT_DIR = PROJECT_ROOT / "实验结果" / "figure"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EPS_ORDER = [100.0, 8.0, 4.0, 2.0]
EPS_LABEL = [r"$\varepsilon=\infty$", r"$\varepsilon=8$",
             r"$\varepsilon=4$", r"$\varepsilon=2$"]
BUDGET_COLOR = ["#2c7fb8", "#7fcdbb", "#fec44f", "#d7301f"]


def load():
    psnr = {e: [] for e in EPS_ORDER}
    ssim = {e: [] for e in EPS_ORDER}
    with open(RUNS / "metrics.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            e = float(row["eps"])
            if e in psnr:
                psnr[e].append(float(row["psnr"]))
                ssim[e].append(float(row["ssim"]))
    return psnr, ssim


def style_axis(ax, ylabel, ymin=None, ymax=None):
    ax.set_xticks(range(1, len(EPS_ORDER) + 1))
    ax.set_xticklabels(EPS_LABEL, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(axis="y", linestyle=":", linewidth=0.6, color="#888888", alpha=0.6)
    if ymin is not None:
        ax.set_ylim(ymin, ymax)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def draw_box(ax, data_dict, ylabel, ymin, ymax):
    data = [data_dict[e] for e in EPS_ORDER]
    bp = ax.boxplot(
        data,
        widths=0.55,
        patch_artist=True,
        showmeans=True,
        meanprops=dict(marker="D", markerfacecolor="#ffffff",
                       markeredgecolor="#222222", markersize=6,
                       markeredgewidth=1.0),
        medianprops=dict(color="black", linewidth=1.5),
        whiskerprops=dict(color="#444444", linewidth=1.0),
        capprops=dict(color="#444444", linewidth=1.0),
        flierprops=dict(marker="o", markerfacecolor="#888888",
                        markeredgecolor="#444444", markersize=4),
    )
    for patch, color in zip(bp["boxes"], BUDGET_COLOR):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
        patch.set_edgecolor("#222222")
        patch.set_linewidth(0.8)
    for x, series in enumerate(data, start=1):
        xs = np.random.normal(loc=x, scale=0.04, size=len(series))
        ax.scatter(xs, series, s=14, color="#222222", alpha=0.55,
                   edgecolor="white", linewidth=0.4, zorder=3)
        mean_val = float(np.mean(series))
        ax.annotate(f"{mean_val:.2f}" if ymax <= 1.1 else f"{mean_val:.1f}",
                    xy=(x, mean_val), xytext=(x + 0.30, mean_val),
                    fontsize=8, color="#222222",
                    va="center", ha="left",
                    arrowprops=dict(arrowstyle="-", lw=0.6,
                                    color="#444444", alpha=0.6))
    style_axis(ax, ylabel, ymin, ymax)


def main():
    np.random.seed(0)
    psnr, ssim = load()
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
    draw_box(axes[0], psnr, "PSNR (dB)", 8.0, 32.0)
    draw_box(axes[1], ssim, "SSIM", 0.0, 1.0)
    axes[0].set_title("(a) PSNR distribution", fontsize=11, loc="left")
    axes[1].set_title("(b) SSIM distribution", fontsize=11, loc="left")
    axes[0].set_xlabel("Per-round privacy budget", fontsize=11)
    axes[1].set_xlabel("Per-round privacy budget", fontsize=11)
    fig.tight_layout()
    out_pdf = OUT_DIR / "Fig8_iDLG_box.pdf"
    out_png = OUT_DIR / "Fig8_iDLG_box.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    print(f"Wrote {out_pdf}")
    print(f"Wrote {out_png}")


if __name__ == "__main__":
    main()
