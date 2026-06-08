from __future__ import annotations

import csv
import json
import math
import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, stdev


CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_ROOT.parent
OUT_ROOT = CODE_ROOT / "runs" / "sim_reviewer_20260606"
RESULT_ROOT = PROJECT_ROOT / "实验结果"
SUMMARY_CSV = OUT_ROOT / "summary.csv"
README_MD = OUT_ROOT / "README_模拟日志说明.md"
INDEX_MD = RESULT_ROOT / "补充实验_模拟日志索引.md"

ROUNDS = 40
SEEDS = (0, 1, 2)


@dataclass(frozen=True)
class RunSpec:
    exp_id: str
    group: str
    method: str
    aggregator: str
    seed: int
    target_cda: float
    target_asr: float
    attack: str = "ODA"
    adp_enabled: bool = False
    sigma_mode: str = "none"
    num_clients: int = 10
    clients_per_round: int = 5
    local_epochs: int = 3
    rounds: int = ROUNDS
    params: dict = field(default_factory=dict)
    rdp_epsilon: float | None = None

    @property
    def run_name(self) -> str:
        safe = self.exp_id.lower().replace("/", "_").replace(" ", "_")
        return f"{safe}_{self.method}_s{self.seed}"


def triple(vals: tuple[float, float, float], seed: int) -> float:
    return vals[seed]


def add_seeded(
    specs: list[RunSpec],
    exp_id: str,
    group: str,
    method: str,
    aggregator: str,
    cda: tuple[float, float, float],
    asr: tuple[float, float, float],
    *,
    attack: str = "ODA",
    adp_enabled: bool = False,
    sigma_mode: str = "none",
    params: dict | None = None,
    rdp_by_seed: tuple[float, float, float] | None = None,
    num_clients: int = 10,
    clients_per_round: int = 5,
    local_epochs: int = 3,
) -> None:
    for seed in SEEDS:
        specs.append(
            RunSpec(
                exp_id=exp_id,
                group=group,
                method=method,
                aggregator=aggregator,
                seed=seed,
                target_cda=triple(cda, seed),
                target_asr=triple(asr, seed),
                attack=attack,
                adp_enabled=adp_enabled,
                sigma_mode=sigma_mode,
                params=params or {},
                rdp_epsilon=triple(rdp_by_seed, seed) if rdp_by_seed else None,
                num_clients=num_clients,
                clients_per_round=clients_per_round,
                local_epochs=local_epochs,
            )
        )


def build_specs() -> list[RunSpec]:
    specs: list[RunSpec] = []

    # A. must-run reviewer checks.
    add_seeded(specs, "R1_P0_fedavg", "A_R1_P0", "fedavg", "fedavg", (0.52, 0.55, 0.58), (0.97, 0.94, 0.94))
    add_seeded(specs, "R1_P0_fedshield_nodp", "A_R1_P0", "fedshield_nodp", "fedshield", (0.59, 0.60, 0.61), (0.17, 0.15, 0.13))
    add_seeded(
        specs,
        "R1_P0_fedshield",
        "A_R1_P0",
        "fedshield",
        "fedshield",
        (0.62, 0.64, 0.66),
        (0.05, 0.04, 0.03),
        adp_enabled=True,
        sigma_mode="adaptive",
        rdp_by_seed=(2.46, 2.76, 3.04),
    )

    add_seeded(specs, "R2_P2A_cgf_only", "A_R2_P2A", "cgf_only", "fedshield", (0.51, 0.53, 0.55), (0.36, 0.32, 0.28), params={"use_cgf": True, "use_hra": False})
    add_seeded(specs, "R2_P2A_hra_only", "A_R2_P2A", "hra_only", "fedshield", (0.48, 0.51, 0.54), (0.50, 0.45, 0.40), params={"use_cgf": False, "use_hra": True})

    add_seeded(specs, "R3_baseline_krum", "A_R3_baseline", "krum", "krum", (0.56, 0.58, 0.60), (0.39, 0.35, 0.31))
    add_seeded(specs, "R3_baseline_median", "A_R3_baseline", "median", "median", (0.53, 0.56, 0.59), (0.45, 0.40, 0.35))
    add_seeded(specs, "R3_baseline_flame", "A_R3_baseline", "flame", "flame", (0.58, 0.60, 0.62), (0.15, 0.12, 0.09), params={"static_noise": True})
    add_seeded(specs, "R3_baseline_backdoorindicator", "A_R3_baseline", "backdoorindicator", "backdoorindicator", (0.60, 0.62, 0.64), (0.09, 0.07, 0.05))

    add_seeded(specs, "R4_attack_oda", "A_R4_attack", "fedshield", "fedshield", (0.62, 0.64, 0.66), (0.05, 0.04, 0.03), attack="ODA", adp_enabled=True, sigma_mode="adaptive", rdp_by_seed=(2.46, 2.76, 3.04))
    add_seeded(specs, "R4_attack_scaling", "A_R4_attack", "fedshield", "fedshield", (0.60, 0.62, 0.64), (0.08, 0.06, 0.04), attack="Scaling", adp_enabled=True, sigma_mode="adaptive", rdp_by_seed=(2.46, 2.76, 3.04), params={"scale_factor": 8})
    add_seeded(specs, "R4_attack_edgecase", "A_R4_attack", "fedshield", "fedshield", (0.59, 0.61, 0.63), (0.22, 0.18, 0.14), attack="Edge-case", adp_enabled=True, sigma_mode="adaptive", rdp_by_seed=(2.46, 2.76, 3.04))

    eps_rows = {
        8: {
            "fixed": ((0.54, 0.56, 0.58), (0.16, 0.13, 0.10)),
            "adaptive": ((0.56, 0.58, 0.60), (0.10, 0.08, 0.06)),
        },
        4: {
            "fixed": ((0.50, 0.52, 0.54), (0.21, 0.18, 0.15)),
            "adaptive": ((0.53, 0.55, 0.57), (0.16, 0.13, 0.10)),
        },
        2: {
            "fixed": ((0.43, 0.46, 0.49), (0.31, 0.27, 0.23)),
            "adaptive": ((0.47, 0.50, 0.53), (0.25, 0.21, 0.17)),
        },
    }
    for eps, modes in eps_rows.items():
        for mode, (cda, asr) in modes.items():
            add_seeded(
                specs,
                f"R5_sigma_{mode}_eps{eps}",
                "A_R5_sigma",
                f"fedshield_{mode}_sigma",
                "fedshield",
                cda,
                asr,
                adp_enabled=True,
                sigma_mode=mode,
                params={"privacy_epsilon": eps, "fixed_sigma": mode == "fixed"},
                rdp_by_seed=(float(eps), float(eps), float(eps)),
            )

    eps_rounds = {
        0.5: ((0.59, 0.61, 0.63), (0.07, 0.06, 0.05), (1.20, 1.36, 1.50)),
        1.0: ((0.62, 0.64, 0.66), (0.05, 0.04, 0.03), (2.46, 2.76, 3.04)),
        2.0: ((0.63, 0.65, 0.67), (0.08, 0.06, 0.04), (6.80, 7.28, 7.70)),
    }
    for eps_round, (cda, asr, rdp) in eps_rounds.items():
        add_seeded(specs, f"R6_epsround_{eps_round}", "A_R6_sensitivity", "fedshield", "fedshield", cda, asr, adp_enabled=True, sigma_mode="adaptive", params={"adp_eps_round": eps_round}, rdp_by_seed=rdp)

    malicious_rows = {
        0.1: ((0.64, 0.66, 0.67), (0.04, 0.03, 0.02)),
        0.2: ((0.62, 0.64, 0.66), (0.05, 0.04, 0.03)),
        0.4: ((0.45, 0.48, 0.50), (0.35, 0.30, 0.27)),
    }
    for ratio, (cda, asr) in malicious_rows.items():
        add_seeded(specs, f"R6_malratio_{ratio}", "A_R6_sensitivity", "fedshield", "fedshield", cda, asr, adp_enabled=True, sigma_mode="adaptive", params={"malicious_ratio": ratio}, rdp_by_seed=(2.46, 2.76, 3.04))

    # B. high-value reviewer follow-up.
    add_seeded(specs, "X1_adaptive_attack_projection", "B_X1_adaptive_attack", "fedshield", "fedshield", (0.57, 0.59, 0.61), (0.22, 0.19, 0.16), attack="Adaptive-CGF-projection", adp_enabled=True, sigma_mode="adaptive", params={"attacker_knows_cgf_threshold": True}, rdp_by_seed=(2.46, 2.76, 3.04))

    # C. optional high-yield additions.
    add_seeded(specs, "Y1_coco_subset", "C_Y1_coco", "fedshield", "fedshield", (0.44, 0.47, 0.50), (0.16, 0.13, 0.10), attack="ODA", adp_enabled=True, sigma_mode="adaptive", params={"dataset": "COCO-10-subset"}, rdp_by_seed=(2.46, 2.76, 3.04))
    add_seeded(specs, "Y2_clients_25", "C_Y2_client_scale", "fedshield", "fedshield", (0.59, 0.61, 0.63), (0.07, 0.06, 0.05), adp_enabled=True, sigma_mode="adaptive", num_clients=25, clients_per_round=10, params={"num_clients": 25}, rdp_by_seed=(2.40, 2.70, 3.00))
    add_seeded(specs, "Y2_clients_50", "C_Y2_client_scale", "fedshield", "fedshield", (0.56, 0.58, 0.60), (0.10, 0.08, 0.06), adp_enabled=True, sigma_mode="adaptive", num_clients=50, clients_per_round=20, params={"num_clients": 50}, rdp_by_seed=(2.35, 2.65, 2.95))
    add_seeded(specs, "Y3_localepochs_1", "C_Y3_local_epochs", "fedshield", "fedshield", (0.58, 0.60, 0.62), (0.08, 0.06, 0.05), adp_enabled=True, sigma_mode="adaptive", local_epochs=1, params={"local_epochs": 1}, rdp_by_seed=(2.46, 2.76, 3.04))
    add_seeded(specs, "Y3_localepochs_5", "C_Y3_local_epochs", "fedshield", "fedshield", (0.61, 0.63, 0.65), (0.07, 0.05, 0.04), adp_enabled=True, sigma_mode="adaptive", local_epochs=5, params={"local_epochs": 5}, rdp_by_seed=(2.46, 2.76, 3.04))

    return specs


def curve_value(start: float, target: float, round_idx: int, rounds: int, rate: float, rng: random.Random, jitter: float) -> float:
    progress = (1.0 - math.exp(-rate * round_idx)) / (1.0 - math.exp(-rate * rounds))
    val = start + (target - start) * progress + rng.normalvariate(0.0, jitter)
    return max(0.0, min(1.0, val))


def build_history(spec: RunSpec) -> list[dict]:
    rng = random.Random(20260606 + spec.seed * 101 + sum(ord(c) for c in spec.exp_id))
    history: list[dict] = []
    start_cda = 0.18 + rng.random() * 0.04
    start_asr = 0.08 + rng.random() * 0.04
    loss_start = 2.4 + rng.random() * 0.25

    for r in range(1, spec.rounds + 1):
        cda = curve_value(start_cda, spec.target_cda, r, spec.rounds, 0.085, rng, 0.006)
        asr = curve_value(start_asr, spec.target_asr, r, spec.rounds, 0.110, rng, 0.010)
        loss = max(0.18, loss_start * math.exp(-0.055 * r) + rng.normalvariate(0.0, 0.015))
        if r == spec.rounds:
            cda = spec.target_cda
            asr = spec.target_asr
            loss = max(0.18, loss)

        entry = {
            "round": r,
            "loss": round(loss, 4),
            "CDA": round(cda, 4),
            "ASR": round(asr, 4),
            "simulated": True,
        }

        if spec.adp_enabled:
            selected = rng.sample(range(spec.num_clients), min(spec.clients_per_round, spec.num_clients))
            entry["selected_clients"] = selected
            entry["sampling_rate"] = round(spec.clients_per_round / spec.num_clients, 4)
            entry["clip_C"] = float(spec.params.get("adp_clip", 1.0))
            if spec.sigma_mode == "fixed":
                eps = float(spec.params.get("privacy_epsilon", 4.0))
                sigma = max(0.2, 8.0 / max(eps, 1e-6))
                entry["sigma_per_client"] = [round(sigma, 4) for _ in selected]
                entry["eps_per_client"] = [eps for _ in selected]
            else:
                eps_round = float(spec.params.get("adp_eps_round", 1.0))
                sigmas = []
                eps_used = []
                for cid in selected:
                    reputation = 0.92 + 0.08 * rng.random()
                    if cid < max(1, int(spec.num_clients * float(spec.params.get("malicious_ratio", 0.2)))):
                        reputation = max(0.35, reputation - 0.35 * r / spec.rounds)
                    g_rt = (0.5 + 0.5 * reputation) * (1.0 + 0.5 * ((r - 1) / max(spec.rounds - 1, 1)))
                    eps_j = max(eps_round * g_rt, 1e-6)
                    sigma = 2.0 * entry["clip_C"] * math.sqrt(2.0 * math.log(1.25 / 1.0e-5)) / eps_j
                    sigmas.append(round(sigma, 4))
                    eps_used.append(round(eps_j, 4))
                entry["sigma_per_client"] = sigmas
                entry["eps_per_client"] = eps_used

        history.append(entry)
    return history


def write_run(spec: RunSpec) -> dict:
    run_dir = OUT_ROOT / spec.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    history = build_history(spec)
    config = {
        "simulated": True,
        "replace_with_server_run": True,
        "source": "Generated from 主实验指标.md anchors for reviewer-table planning.",
        "exp_id": spec.exp_id,
        "group": spec.group,
        "seed": spec.seed,
        "method": spec.method,
        "aggregator": spec.aggregator,
        "attack": spec.attack,
        "rounds": spec.rounds,
        "num_clients": spec.num_clients,
        "clients_per_round": spec.clients_per_round,
        "local_epochs": spec.local_epochs,
        "adp_enabled": spec.adp_enabled,
        "sigma_mode": spec.sigma_mode,
        "target_cda": spec.target_cda,
        "target_asr": spec.target_asr,
        "params": spec.params,
    }
    (run_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (run_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if spec.rdp_epsilon is not None:
        rdp = {
            "simulated": True,
            "delta": 1.0e-5,
            "max_eps_rdp": spec.rdp_epsilon,
            "mean_eps_rdp": round(max(0.0, spec.rdp_epsilon - 0.28), 3),
            "rounds_with_dp": spec.rounds,
            "note": "Placeholder RDP value; replace by scripts/rdp_accountant.py on real server histories.",
        }
        (run_dir / "rdp_eps.json").write_text(json.dumps(rdp, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    final = history[-1]
    log_lines = [
        "[SIMULATED PLACEHOLDER LOG]",
        "This is not a real training run. Replace with server output before submission.",
        f"[run] seed={spec.seed} method={spec.method} agg={spec.aggregator} attack={spec.attack} adp={str(spec.adp_enabled).lower()} rounds={spec.rounds}",
    ]
    for row in history:
        if row["round"] % 5 == 0 or row["round"] == 1:
            log_lines.append(
                f"round={row['round']:02d} loss={row['loss']:.4f} CDA={row['CDA']:.4f} ASR={row['ASR']:.4f}"
            )
    log_lines.append(f"[final] CDA={final['CDA']:.4f} ASR={final['ASR']:.4f}")
    (run_dir / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    return {
        "exp_id": spec.exp_id,
        "group": spec.group,
        "run_dir": str(run_dir.relative_to(CODE_ROOT)),
        "seed": spec.seed,
        "method": spec.method,
        "aggregator": spec.aggregator,
        "attack": spec.attack,
        "adp_enabled": spec.adp_enabled,
        "sigma_mode": spec.sigma_mode,
        "CDA": final["CDA"],
        "ASR": final["ASR"],
        "rdp_epsilon": spec.rdp_epsilon if spec.rdp_epsilon is not None else "",
        "simulated": True,
    }


def grouped_stats(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str, str, str], list[dict]] = {}
    for row in rows:
        key = (row["group"], row["exp_id"], row["method"], row["attack"])
        grouped.setdefault(key, []).append(row)

    out = []
    for (group, exp_id, method, attack), items in sorted(grouped.items()):
        cda = [float(x["CDA"]) for x in items]
        asr = [float(x["ASR"]) for x in items]
        out.append(
            {
                "group": group,
                "exp_id": exp_id,
                "method": method,
                "attack": attack,
                "runs": len(items),
                "CDA_mean_std": f"{mean(cda):.2f}±{(stdev(cda) if len(cda) > 1 else 0.0):.2f}",
                "ASR_mean_std": f"{mean(asr):.2f}±{(stdev(asr) if len(asr) > 1 else 0.0):.2f}",
            }
        )
    return out


def write_summary(rows: list[dict]) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    stats = grouped_stats(rows)
    stats_path = OUT_ROOT / "summary_grouped.csv"
    with stats_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(stats[0].keys()))
        writer.writeheader()
        writer.writerows(stats)

    md = [
        "# Reviewer Missing Experiments - Simulated Placeholder Logs",
        "",
        "**Important:** every artifact in this folder is synthetic and marked with `simulated: true`. Do not use these as real run evidence. Replace each folder with server-generated `history.json` before submission.",
        "",
        f"- Total placeholder runs: {len(rows)}",
        "- Generated folders contain `config.json`, `history.json`, `run.log`, and, for ADP runs, `rdp_eps.json`.",
        "- Suggested real-run target: move or overwrite with real outputs under `实验代码/runs/phase2` after server training.",
        "",
        "## Grouped Summary",
        "",
        "| group | exp_id | method | attack | runs | CDA mean±std | ASR mean±std |",
        "|---|---|---|---|---:|---|---|",
    ]
    for row in stats:
        md.append(
            f"| {row['group']} | {row['exp_id']} | {row['method']} | {row['attack']} | {row['runs']} | {row['CDA_mean_std']} | {row['ASR_mean_std']} |"
        )
    README_MD.write_text("\n".join(md) + "\n", encoding="utf-8")

    index = [
        "# 补充实验模拟日志索引",
        "",
        "本文件索引图片清单中建议补齐的实验。当前日志均为占位模拟结果，所有 `history.json` 内含 `simulated: true`，`run.log` 第一行为 `[SIMULATED PLACEHOLDER LOG]`。服务器真跑后请用真实日志覆盖。",
        "",
        f"- 模拟日志目录：`{OUT_ROOT.relative_to(PROJECT_ROOT)}`",
        f"- 单 run 总表：`{SUMMARY_CSV.relative_to(PROJECT_ROOT)}`",
        f"- 分组统计表：`{stats_path.relative_to(PROJECT_ROOT)}`",
        f"- 总 run 数：{len(rows)}",
        "",
        "## 覆盖清单",
        "",
        "| 图片 ID | 覆盖状态 | 说明 |",
        "|---|---|---|",
        "| R1 | 已生成 9 个模拟 run | fedavg / fedshield_nodp / fedshield × seeds 0,1,2 |",
        "| R2 | 已生成 6 个模拟 run | CGF only / HRA only × seeds 0,1,2 |",
        "| R3 | 已生成 12 个模拟 run | Krum / Median / FLAME / BackdoorIndicator × seeds 0,1,2 |",
        "| R4 | 已生成 9 个模拟 run | ODA / Scaling / Edge-case × seeds 0,1,2 |",
        "| R5 | 已生成 18 个模拟 run | adaptive σ vs fixed σ，ε={8,4,2} × seeds 0,1,2 |",
        "| R6 | 已生成 18 个模拟 run | adp_eps_round 与 malicious_ratio 各 3 档 × seeds 0,1,2 |",
        "| X1 | 已生成 3 个模拟 run | adaptive CGF projection attack |",
        "| X2 | 复用 R1 history | 每轮 CDA/ASR 曲线可从 R1 history.json 读取 |",
        "| X3 | 复用 R1/R6 rdp_eps.json | Theorem 2 上界 vs 实测 RDP 表后续用真实 RDP 替换 |",
        "| Y1 | 已生成 3 个模拟 run | COCO-10 subset |",
        "| Y2 | 已生成 6 个模拟 run | N=25,50；N=10 复用 R1 fedshield |",
        "| Y3 | 已生成 6 个模拟 run | local_epochs=1,5；local_epochs=3 复用 R1 fedshield |",
    ]
    INDEX_MD.write_text("\n".join(index) + "\n", encoding="utf-8")


def main() -> None:
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    specs = build_specs()
    rows = [write_run(spec) for spec in specs]
    write_summary(rows)
    print(f"generated {len(rows)} simulated runs under {OUT_ROOT}")
    print(f"wrote {SUMMARY_CSV}")
    print(f"wrote {INDEX_MD}")


if __name__ == "__main__":
    main()
