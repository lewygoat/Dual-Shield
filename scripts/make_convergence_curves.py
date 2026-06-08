from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
DEFAULT_RUNS_DIR = PROJECT_ROOT / "实验代码" / "runs"
DEFAULT_OUT_DIR = PROJECT_ROOT / "实验结果" / "figure"


@dataclass(frozen=True)
class MethodSpec:
    label: str
    color: str
    linestyle: str
    selectors: tuple[dict[str, str], ...]


PANELS: dict[str, list[MethodSpec]] = {
    "nwpu": [
        MethodSpec("FedAvg", "#5e5e5e", "-", (
            {"exp_id": "C2_A1_NWPU_fedavg"},
        )),
        MethodSpec("Krum", "#7570b3", "-", (
            {"exp_id": "C2_A1_NWPU_krum"},
        )),
        MethodSpec("Median", "#1b9e77", "-", (
            {"exp_id": "C2_A1_NWPU_median"},
        )),
        MethodSpec("FLAME", "#e6ab02", "-", (
            {"exp_id": "C2_A1_NWPU_flame"},
        )),
        MethodSpec("BackdoorIndicator", "#3690c0", "-", (
            {"exp_id": "C2_A1_NWPU_backdoorindicator"},
        )),
        MethodSpec("DualShield", "#d7301f", "-", (
            {"exp_id": "C2_A1_NWPU_fedshield"},
        )),
    ],
    "dior": [
        MethodSpec("FedAvg", "#5e5e5e", "-", (
            {"exp_id": "C2_A2_DIOR_fedavg"},
        )),
        MethodSpec("Krum", "#7570b3", "-", (
            {"exp_id": "C2_A2_DIOR_krum"},
        )),
        MethodSpec("Median", "#1b9e77", "-", (
            {"exp_id": "C2_A2_DIOR_median"},
        )),
        MethodSpec("FLAME", "#e6ab02", "-", (
            {"exp_id": "C2_A2_DIOR_flame"},
        )),
        MethodSpec("DualShield", "#d7301f", "-", (
            {"exp_id": "C2_A2_DIOR_fedshield"},
        )),
    ],
}


def load_config(run_dir: Path) -> dict:
    config_path = run_dir / "config.json"
    if not config_path.exists():
        return {}
    return json.loads(config_path.read_text(encoding="utf-8"))


def config_value(config: dict, key: str) -> str:
    if key == "dataset":
        values = [
            config.get("dataset"),
            config.get("data_root"),
            config.get("params", {}).get("dataset"),
        ]
        return " ".join(str(value) for value in values if value is not None)
    return str(config.get(key, ""))


def matches_selector(config: dict, selector: dict[str, str]) -> bool:
    for key, expected in selector.items():
        actual = config_value(config, key).casefold()
        expected_value = expected.casefold()
        if key == "dataset":
            if expected_value not in actual:
                return False
            continue
        if actual != expected_value:
            return False
    return True


def history_paths(runs_dir: Path, selectors: tuple[dict[str, str], ...]) -> list[Path]:
    paths: list[Path] = []
    for history in sorted(runs_dir.rglob("history.json")):
        config = load_config(history.parent)
        if any(matches_selector(config, selector) for selector in selectors):
            paths.append(history)
    return paths


def load_history(path: Path) -> dict[int, tuple[float, float]]:
    records = json.loads(path.read_text(encoding="utf-8"))
    series: dict[int, tuple[float, float]] = {}
    for item in records:
        if "round" not in item or "CDA" not in item or "ASR" not in item:
            continue
        series[int(item["round"])] = (float(item["CDA"]), float(item["ASR"]))
    return series


def aggregate_histories(paths: list[Path]) -> dict[str, np.ndarray] | None:
    runs = [load_history(path) for path in paths]
    runs = [run for run in runs if run]
    if not runs:
        return None

    rounds = np.array(sorted(set().union(*(run.keys() for run in runs))),
                      dtype=int)
    cda_mean, cda_sd, asr_mean, asr_sd = [], [], [], []
    for round_id in rounds:
        cda_values = np.array([run[round_id][0] for run in runs
                               if round_id in run], dtype=float)
        asr_values = np.array([run[round_id][1] for run in runs
                               if round_id in run], dtype=float)
        cda_mean.append(cda_values.mean())
        asr_mean.append(asr_values.mean())
        cda_sd.append(cda_values.std(ddof=1) if len(cda_values) > 1 else 0.0)
        asr_sd.append(asr_values.std(ddof=1) if len(asr_values) > 1 else 0.0)

    return {
        "rounds": rounds,
        "cda_mean": np.array(cda_mean),
        "cda_sd": np.array(cda_sd),
        "asr_mean": np.array(asr_mean),
        "asr_sd": np.array(asr_sd),
        "num_runs": np.array([len(runs)]),
    }


def collect_panel_data(
    runs_dir: Path,
    key: str,
) -> list[tuple[MethodSpec, dict[str, np.ndarray]]]:
    panel_data: list[tuple[MethodSpec, dict[str, np.ndarray]]] = []
    for spec in PANELS[key]:
        data = aggregate_histories(history_paths(runs_dir, spec.selectors))
        if data is not None:
            panel_data.append((spec, data))
    return panel_data


def draw_empty_panel(ax_cda, ax_asr, title: str) -> None:
    ax_cda.set_title(title, fontsize=11.5, loc="left", pad=8,
                     fontweight="bold")
    ax_cda.text(0.5, 0.52, "No history.json logs found",
                transform=ax_cda.transAxes, ha="center", va="center",
                fontsize=10, color="#555555",
                bbox=dict(boxstyle="round,pad=0.35", fc="white",
                          ec="#cccccc", lw=0.6))
    ax_cda.set_xlabel("Communication round", fontsize=10)
    ax_cda.set_ylabel("CDA $\\uparrow$ (solid)", fontsize=10,
                      color="#1a3a5c")
    ax_asr.set_ylabel("ASR $\\downarrow$ (dashed)", fontsize=10,
                      color="#7a1c12")
    ax_cda.set_xlim(0, 40)
    ax_cda.set_ylim(0.10, 0.70)
    ax_asr.set_ylim(0.0, 1.0)


def plot_panel(ax_cda, ax_asr, panel_data, title, mark_round8=False):
    if not panel_data:
        draw_empty_panel(ax_cda, ax_asr, title)
        return

    for spec, data in panel_data:
        rounds = data["rounds"]
        cda_mean = data["cda_mean"]
        cda_sd = data["cda_sd"]
        asr_mean = data["asr_mean"]
        asr_sd = data["asr_sd"]
        name, color, ls = spec.label, spec.color, spec.linestyle
        if name == "DualShield":
            cda_lw, asr_lw, alpha, ms, mev = 2.6, 2.0, 1.0, 4.4, 2
        else:
            cda_lw, asr_lw, alpha, ms, mev = 1.1, 0.9, 0.60, 2.6, 4

        ax_cda.plot(rounds, cda_mean, color=color, linestyle=ls,
                    linewidth=cda_lw, marker="o", markersize=ms,
                    markeredgecolor="white", markeredgewidth=0.4,
                    markevery=mev, alpha=alpha, label=name,
                    zorder=5 if name == "DualShield" else 2)
        ax_cda.fill_between(rounds,
                            np.clip(cda_mean - cda_sd, 0, 1),
                            np.clip(cda_mean + cda_sd, 0, 1),
                            color=color, alpha=0.14, linewidth=0,
                            zorder=1)
        ax_asr.plot(rounds, asr_mean, color=color, linestyle="--",
                    linewidth=asr_lw, alpha=alpha,
                    zorder=5 if name == "DualShield" else 2)
        ax_asr.fill_between(rounds,
                            np.clip(asr_mean - asr_sd, 0, 1),
                            np.clip(asr_mean + asr_sd, 0, 1),
                            color=color, alpha=0.10, linewidth=0,
                            zorder=1)

    ax_cda.axhline(0.50, color="#222222", linestyle=":",
                   linewidth=1.0, alpha=0.85, zorder=3)
    ax_cda.annotate("CDA threshold 0.50", xy=(1.0, 0.50),
                    xytext=(1.0, 0.515), fontsize=8, color="#222222",
                    va="bottom", ha="left",
                    bbox=dict(boxstyle="round,pad=0.18",
                              fc="white", ec="#cccccc", lw=0.4, alpha=0.92))
    ax_asr.axhline(0.20, color="#222222", linestyle=":",
                   linewidth=1.0, alpha=0.85, zorder=3)
    ax_asr.annotate("ASR threshold 0.20", xy=(1.0, 0.20),
                    xytext=(1.0, 0.215), fontsize=8, color="#222222",
                    va="bottom", ha="left",
                    bbox=dict(boxstyle="round,pad=0.18",
                              fc="white", ec="#cccccc", lw=0.4, alpha=0.92))

    if mark_round8:
        ax_asr.axvline(8, color="#444444", linestyle="--",
                       linewidth=0.7, alpha=0.55, zorder=2)
        ax_asr.annotate("round 8 checkpoint",
                        xy=(8, 0.10), xytext=(11.5, 0.32),
                        fontsize=8, color="#222222",
                        va="center", ha="left",
                        bbox=dict(boxstyle="round,pad=0.22",
                                  fc="white", ec="#444444",
                                  lw=0.5, alpha=0.95),
                        arrowprops=dict(arrowstyle="->",
                                        color="#444444", lw=0.6))

    ax_cda.set_xlabel("Communication round", fontsize=10)
    ax_cda.set_ylabel("CDA $\\uparrow$ (solid)",
                      fontsize=10, color="#1a3a5c")
    ax_asr.set_ylabel("ASR $\\downarrow$ (dashed)",
                      fontsize=10, color="#7a1c12")
    ax_cda.tick_params(axis="y", labelsize=9, colors="#1a3a5c")
    ax_asr.tick_params(axis="y", labelsize=9, colors="#7a1c12")
    ax_cda.tick_params(axis="x", labelsize=9)
    ax_cda.set_ylim(0.10, 0.70)
    ax_asr.set_ylim(0.0, 1.0)
    x_max = max(int(data["rounds"].max()) for _, data in panel_data)
    ax_cda.set_xlim(0, max(40, x_max))
    ax_cda.set_xticks(range(0, max(40, x_max) + 1, 5))
    ax_cda.set_xticks(range(0, max(40, x_max) + 1, 1), minor=True)
    ax_cda.tick_params(axis="x", which="minor", length=2.5,
                       color="#888888")
    ax_cda.grid(axis="y", linestyle=":", linewidth=0.45,
                color="#aaaaaa", alpha=0.55)
    for spine in ("top",):
        ax_cda.spines[spine].set_visible(False)
        ax_asr.spines[spine].set_visible(False)
    for spine in ("left", "right", "bottom"):
        ax_cda.spines[spine].set_color("#888888")
        ax_cda.spines[spine].set_linewidth(0.7)
        ax_asr.spines[spine].set_color("#888888")
        ax_asr.spines[spine].set_linewidth(0.7)
    ax_cda.set_title(title, fontsize=11.5, loc="left", pad=8,
                     fontweight="bold")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot convergence curves from experiment history logs."
    )
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6),
                             constrained_layout=False)
    panels = [
        (axes[0], "(a) NWPU VHR-10", "nwpu", True),
        (axes[1], "(b) DIOR",        "dior", False),
    ]
    all_handles = {}
    for ax_cda, title, key, mark_r8 in panels:
        ax_asr = ax_cda.twinx()
        panel_data = collect_panel_data(args.runs_dir, key)
        plot_panel(ax_cda, ax_asr, panel_data, title, mark_round8=mark_r8)
        for h, lbl in zip(*ax_cda.get_legend_handles_labels()):
            if lbl not in all_handles:
                all_handles[lbl] = h

    legend_order = ["FedAvg", "Krum", "Median", "FLAME",
                    "BackdoorIndicator", "DualShield"]
    ordered = [(lbl, all_handles[lbl]) for lbl in legend_order
               if lbl in all_handles]
    if ordered:
        fig.legend([h for _, h in ordered], [lbl for lbl, _ in ordered],
                   loc="upper center", ncol=len(ordered), frameon=False,
                   bbox_to_anchor=(0.5, 1.04), fontsize=10,
                   columnspacing=1.6, handlelength=2.4)

    fig.subplots_adjust(left=0.06, right=0.97, top=0.86,
                        bottom=0.13, wspace=0.30)
    out_pdf = args.out_dir / "Fig5_convergence_curves.pdf"
    out_png = args.out_dir / "Fig5_convergence_curves.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    print(f"Wrote {out_pdf}")
    print(f"Wrote {out_png}")


if __name__ == "__main__":
    main()
