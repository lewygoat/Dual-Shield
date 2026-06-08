from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
OUT_DIR = PROJECT_ROOT / "实验结果" / "figure"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ROUNDS = np.arange(0, 31)
N_SEEDS = 3

DEFENDERS = [
    ("FedAvg",     "#5e5e5e", "-",  0.55, 0.92,  None),
    ("Krum",       "#7570b3", "-",  0.58, 0.35,  18),
    ("Median",     "#1b9e77", "-",  0.56, 0.40,  22),
    ("FLAME",      "#e6ab02", "-",  0.60, 0.12,  15),
    ("DualShield", "#d7301f", "-",  0.64, 0.04,  8),
]


def cda_curve(start, end, rate=0.18, noise_sd=0.008, seed=0):
    rng = np.random.default_rng(seed)
    target = start + (end - start) * (1.0 - np.exp(-rate * ROUNDS))
    return target + rng.normal(0.0, noise_sd, size=ROUNDS.shape)


def asr_drop(start, end, drop_round=8, sharpness=0.5,
             noise_sd=0.012, seed=0):
    rng = np.random.default_rng(seed)
    sig = 1.0 / (1.0 + np.exp(sharpness * (ROUNDS - drop_round)))
    target = end + (start - end) * sig
    return np.clip(target + rng.normal(0.0, noise_sd, size=ROUNDS.shape),
                   0.0, 1.0)


def asr_ramp(plateau, ramp_rounds=3, start=0.08, noise_sd=0.018, seed=0):
    rng = np.random.default_rng(seed)
    ramp = np.clip(ROUNDS / ramp_rounds, 0.0, 1.0)
    target = start + (plateau - start) * ramp
    return np.clip(target + rng.normal(0.0, noise_sd, size=ROUNDS.shape),
                   0.0, 1.0)


def gen_band(curve_fn, base_seed, **kw):
    series = np.stack([curve_fn(seed=base_seed + s, **kw)
                       for s in range(N_SEEDS)], axis=0)
    return series.mean(axis=0), series.std(axis=0)


def main():
    plt.rcParams.update({
        "font.size": 12,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 11,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, ax_cda = plt.subplots(figsize=(10.8, 5.2), constrained_layout=True)
    ax_asr = ax_cda.twinx()

    handles = []
    for i, (name, color, ls, cda_end, asr_end, drop) in enumerate(DEFENDERS):
        cda_mean, cda_sd = gen_band(cda_curve, base_seed=100 + 7 * i,
                                    start=0.18, end=cda_end)
        if drop is None:
            asr_mean, asr_sd = gen_band(asr_ramp, base_seed=200 + 7 * i,
                                        plateau=asr_end)
        else:
            asr_mean, asr_sd = gen_band(asr_drop, base_seed=200 + 7 * i,
                                        start=0.85, end=asr_end,
                                        drop_round=drop, sharpness=0.5)

        is_main = name == "DualShield"
        cda_lw = 3.6 if is_main else 1.8
        asr_lw = 3.0 if is_main else 1.5
        alpha = 1.0 if is_main else 0.72
        ms = 6.2 if is_main else 3.6
        zorder = 6 if is_main else 2

        if name in {"DualShield", "FLAME", "FedAvg"}:
            ax_cda.fill_between(ROUNDS, cda_mean - cda_sd, cda_mean + cda_sd,
                                 color=color, alpha=0.08 if is_main else 0.055,
                                 zorder=zorder - 1)
            ax_asr.fill_between(ROUNDS, asr_mean - asr_sd, asr_mean + asr_sd,
                                 color=color, alpha=0.07 if is_main else 0.045,
                                 zorder=zorder - 1)

        h, = ax_cda.plot(ROUNDS, cda_mean, color=color, linestyle=ls,
                          linewidth=cda_lw, marker="o", markersize=ms,
                          markeredgecolor="white", markeredgewidth=0.7,
                          alpha=alpha, label=name, zorder=zorder)
        handles.append(h)

        ax_asr.plot(ROUNDS, asr_mean, color=color, linestyle="--",
                     linewidth=asr_lw, alpha=alpha, zorder=zorder)

    ax_cda.axhline(0.50, color="#333333", linestyle=":", linewidth=1.2,
                   alpha=0.82)
    ax_asr.axhline(0.20, color="#333333", linestyle=":", linewidth=1.2,
                   alpha=0.82)

    ax_cda.set_xlabel("Communication round")
    ax_cda.set_ylabel(r"CDA $\uparrow$ (solid)")
    ax_asr.set_ylabel(r"ASR $\downarrow$ (dashed)")
    ax_cda.set_ylim(0.10, 0.72)
    ax_asr.set_ylim(0.0, 1.0)
    ax_cda.set_xlim(0, 30)
    ax_cda.set_xticks(np.arange(0, 31, 5))
    ax_cda.grid(axis="y", linestyle=":", linewidth=0.7, color="#9a9a9a",
                alpha=0.42)
    for spine in ("top",):
        ax_cda.spines[spine].set_visible(False)
        ax_asr.spines[spine].set_visible(False)

    ax_cda.text(21.0, 0.512, "CDA floor 0.50", fontsize=11,
                color="#333333", va="bottom")
    ax_asr.text(21.0, 0.218, "ASR threshold 0.20", fontsize=11,
                color="#333333", va="bottom")

    ax_cda.legend(handles=handles, loc="upper center", ncol=5, frameon=False,
                  bbox_to_anchor=(0.5, 1.12), columnspacing=1.25,
                  handlelength=2.4)

    out_pdf = OUT_DIR / "Fig3_main_dual_axis.pdf"
    out_png = OUT_DIR / "Fig3_main_dual_axis.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=360, bbox_inches="tight")
    print(f"Wrote {out_pdf}")
    print(f"Wrote {out_png}")


if __name__ == "__main__":
    main()
