"""RDP accountant for FedShield runs.

Reads history.json (must contain sigma_per_client, sampling_rate, clip_C),
applies Rényi DP accounting per client across rounds, and reports the
worst-case ε at the requested δ.

Usage:
    python3 scripts/rdp_accountant.py --history runs/phase2/fedshield_s0/history.json
    python3 scripts/rdp_accountant.py --history-glob 'runs/phase2/fedshield_s*/history.json'
"""
import argparse
import glob
import json
import os
import math
from opacus.accountants import RDPAccountant


def compute_per_client(hist, delta, clip_default):
    per_cid = {}
    for entry in hist:
        if "sigma_per_client" not in entry or "selected_clients" not in entry:
            continue
        q = entry.get("sampling_rate", 0.5)
        clip = entry.get("clip_C", clip_default)
        sigmas = entry["sigma_per_client"]
        for cid, sigma in zip(entry["selected_clients"], sigmas):
            if sigma <= 0:
                continue
            sensitivity = 2.0 * clip
            noise_multiplier = sigma / sensitivity
            acc = per_cid.setdefault(int(cid), RDPAccountant())
            acc.step(noise_multiplier=float(noise_multiplier), sample_rate=float(q))
    out = {}
    for cid, acc in per_cid.items():
        try:
            eps = acc.get_epsilon(delta=delta)
        except Exception:
            eps = float("inf")
        out[cid] = eps
    return out


def advanced_composition(hist, delta_prime=1e-5):
    eps_per_round = []
    for entry in hist:
        eps_list = entry.get("eps_per_client") or []
        if not eps_list:
            continue
        eps_per_round.append(max(eps_list))
    T = len(eps_per_round)
    if T == 0:
        return 0.0
    eps_max = max(eps_per_round)
    total = sum(eps_per_round) + 2.0 * math.sqrt(T * math.log(1.0 / delta_prime)) * eps_max
    return float(total)


def process(path, delta, clip_default):
    with open(path) as f:
        hist = json.load(f)
    per_cid = compute_per_client(hist, delta, clip_default)
    if not per_cid:
        return {"path": path, "skipped": True, "reason": "no sigma_per_client records"}
    eps_vals = list(per_cid.values())
    summary = {
        "path": path,
        "max_eps_rdp": max(eps_vals),
        "mean_eps_rdp": sum(eps_vals) / len(eps_vals),
        "min_eps_rdp": min(eps_vals),
        "per_client_eps_rdp": per_cid,
        "advanced_composition_upper": advanced_composition(hist),
        "rounds_with_dp": sum(1 for e in hist if e.get("sigma_per_client") and any(s > 0 for s in e["sigma_per_client"])),
    }
    out_path = os.path.join(os.path.dirname(path), "rdp_eps.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--history", default=None)
    p.add_argument("--history-glob", default=None)
    p.add_argument("--delta", type=float, default=1e-5)
    p.add_argument("--clip-default", type=float, default=1.0)
    args = p.parse_args()

    paths = []
    if args.history:
        paths.append(args.history)
    if args.history_glob:
        paths.extend(sorted(glob.glob(args.history_glob)))
    if not paths:
        raise SystemExit("provide --history or --history-glob")

    for path in paths:
        try:
            s = process(path, args.delta, args.clip_default)
        except FileNotFoundError:
            print(f"[skip] {path} not found")
            continue
        if s.get("skipped"):
            print(f"[skip] {path}: {s['reason']}")
            continue
        print(f"[{path}] max_eps_rdp={s['max_eps_rdp']:.3f}  mean={s['mean_eps_rdp']:.3f}  "
              f"adv_comp_upper={s['advanced_composition_upper']:.3f}  rounds={s['rounds_with_dp']}")


if __name__ == "__main__":
    main()
