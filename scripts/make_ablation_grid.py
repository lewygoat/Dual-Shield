from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
OUT_DIR = PROJECT_ROOT / "实验结果" / "figure"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CDA_COLOR = "#1f6fb4"
ASR_COLOR = "#d7301f"
PLATEAU_COLOR = "#bdbdbd"

ALPHA_X = [1.0, 0.5, 0.1, 0.05]
ALPHA_CDA = [0.63, 0.58, 0.49, 0.40]
ALPHA_ASR = [0.05, 0.08, 0.18, 0.32]

BETA_X = [10, 20, 30, 40, 50]
BETA_CDA = [0.60, 0.58, 0.54, 0.47, 0.35]
BETA_ASR = [0.05, 0.08, 0.15, 0.32, 0.55]

EPS_X = [1, 2, 4, 8, 16]
EPS_CDA = [0.42, 0.50, 0.55, 0.58, 0.60]
EPS_ASR_ADAPT = [0.35, 0.21, 0.13, 0.08, 0.05]
EPS_ASR_FIXED = [0.40, 0.27, 0.18, 0.13, 0.10]

LAMBDA_X = [0.5, 1.0, 1.5, 2.0]
LAMBDA_CDA = [0.56, 0.58, 0.59, 0.55]
LAMBDA_ASR = [0.18, 0.08, 0.06, 0.09]
LAMBDA_CDA_ERR = [0.02, 0.02, 0.02, 0.03]
LAMBDA_ASR_ERR = [0.04, 0.02, 0.02, 0.02]

BETA_MOM_X = [0.70, 0.90, 0.95, 0.99]
BETA_MOM_CDA = [0.55, 0.58, 0.59, 0.56]
BETA_MOM_ASR = [0.14, 0.08, 0.07, 0.11]


def style(ax, xlabel, title, xticks=None, xticklabels=None):
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_title(title, fontsize=11, loc="left")
    ax.grid(axis="y", linestyle=":", linewidth=0.5, color="#888888", alpha=0.55)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    if xticks is not None:
        ax.set_xticks(xticks)
    if xticklabels is not None:
        ax.set_xticklabels(xticklabels, fontsize=9)


def plot_cda(ax, x, y, xlabel, title, xticks=None, xticklabels=None,
             yerr=None, plateau=None):
    ax.plot(x, y, "-o", color=CDA_COLOR, linewidth=1.8, markersize=6,
            markeredgecolor="white", markeredgewidth=0.8, label="CDA")
    if yerr is not None:
        ax.errorbar(x, y, yerr=yerr, fmt="none", ecolor=CDA_COLOR,
                    elinewidth=0.9, capsize=2.5, alpha=0.7)
    ax.axhline(0.50, color="#444444", linestyle="--", linewidth=0.7, alpha=0.6)
    if plateau is not None:
        ax.axvspan(plateau[0], plateau[1], color=PLATEAU_COLOR, alpha=0.20,
                   zorder=0)
    ax.set_ylabel("CDA $\\uparrow$", fontsize=10, color=CDA_COLOR)
    ax.set_ylim(0.30, 0.70)
    ax.tick_params(axis="y", labelcolor=CDA_COLOR)
    style(ax, xlabel, title, xticks, xticklabels)


def plot_asr(ax, x, y_main, xlabel, title, xticks=None, xticklabels=None,
             yerr=None, secondary=None, secondary_label=None, plateau=None):
    ax.plot(x, y_main, "-s", color=ASR_COLOR, linewidth=1.8, markersize=6,
            markeredgecolor="white", markeredgewidth=0.8,
            label=secondary_label if secondary is not None else "ASR")
    if yerr is not None:
        ax.errorbar(x, y_main, yerr=yerr, fmt="none", ecolor=ASR_COLOR,
                    elinewidth=0.9, capsize=2.5, alpha=0.7)
    if secondary is not None:
        ax.plot(x, secondary, "--^", color="#7f8c8d", linewidth=1.4,
                markersize=5, alpha=0.8, label="Fixed-$\\sigma$ ASR")
        ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.axhline(0.20, color="#444444", linestyle="--", linewidth=0.7, alpha=0.6)
    if plateau is not None:
        ax.axvspan(plateau[0], plateau[1], color=PLATEAU_COLOR, alpha=0.20,
                   zorder=0)
    ax.set_ylabel("ASR $\\downarrow$", fontsize=10, color=ASR_COLOR)
    ax.set_ylim(0.0, 0.65)
    ax.tick_params(axis="y", labelcolor=ASR_COLOR)
    style(ax, xlabel, title, xticks, xticklabels)


def main():
    fig, axes = plt.subplots(2, 4, figsize=(13.0, 5.4))

    alpha_pos = list(range(len(ALPHA_X)))
    plot_cda(axes[0, 0], alpha_pos, ALPHA_CDA,
             r"Dirichlet $\alpha$", "(a) Non-IID heterogeneity",
             xticks=alpha_pos, xticklabels=[f"{v}" for v in ALPHA_X])

    plot_cda(axes[0, 1], BETA_X, BETA_CDA,
             "Malicious clients (%)", "(b) Byzantine fraction",
             xticks=BETA_X, xticklabels=[f"{v}%" for v in BETA_X])

    plot_cda(axes[0, 2], EPS_X, EPS_CDA,
             r"Per-round budget $\varepsilon$", "(c) Privacy budget",
             xticks=EPS_X, xticklabels=["1", "2", "4", "8", r"$\infty$"])

    plot_cda(axes[0, 3], LAMBDA_X, LAMBDA_CDA,
             r"CGF threshold coefficient $\lambda$",
             r"(d) Hyperparameter $\lambda$",
             xticks=LAMBDA_X, xticklabels=[f"{v}" for v in LAMBDA_X],
             yerr=LAMBDA_CDA_ERR, plateau=(1.0, 1.5))

    plot_asr(axes[1, 0], alpha_pos, ALPHA_ASR,
             r"Dirichlet $\alpha$", "(e) Non-IID heterogeneity",
             xticks=alpha_pos, xticklabels=[f"{v}" for v in ALPHA_X])

    plot_asr(axes[1, 1], BETA_X, BETA_ASR,
             "Malicious clients (%)", "(f) Byzantine fraction",
             xticks=BETA_X, xticklabels=[f"{v}%" for v in BETA_X])

    plot_asr(axes[1, 2], EPS_X, EPS_ASR_ADAPT,
             r"Per-round budget $\varepsilon$", "(g) Privacy budget",
             xticks=EPS_X, xticklabels=["1", "2", "4", "8", r"$\infty$"],
             secondary=EPS_ASR_FIXED, secondary_label=r"Adaptive-$\sigma$ ASR")

    plot_asr(axes[1, 3], LAMBDA_X, LAMBDA_ASR,
             r"CGF threshold coefficient $\lambda$",
             r"(h) Hyperparameter $\lambda$",
             xticks=LAMBDA_X, xticklabels=[f"{v}" for v in LAMBDA_X],
             yerr=LAMBDA_ASR_ERR, plateau=(1.0, 1.5))

    fig.tight_layout()
    out_pdf = OUT_DIR / "Fig11_ablation_grid.pdf"
    out_png = OUT_DIR / "Fig11_ablation_grid.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    print(f"Wrote {out_pdf}")
    print(f"Wrote {out_png}")


if __name__ == "__main__":
    main()
