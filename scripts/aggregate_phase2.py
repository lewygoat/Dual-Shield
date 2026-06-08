"""Aggregate Phase 2 results across seeds, run paired stats with Holm correction."""
import argparse
import glob
import json
import os
import statistics
from collections import defaultdict


def load_final(path):
    with open(path) as f:
        hist = json.load(f)
    for entry in reversed(hist):
        if "CDA" in entry:
            return entry
    return {}


def paired_t(xs, ys):
    diffs = [a - b for a, b in zip(xs, ys)]
    n = len(diffs)
    if n < 2:
        return float("nan"), float("nan")
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    if var <= 0:
        return float("inf") if mean != 0 else 0.0, 0.0
    se = (var / n) ** 0.5
    t = mean / se
    try:
        from scipy.stats import t as tdist
        p = 2.0 * (1.0 - tdist.cdf(abs(t), df=n - 1))
    except Exception:
        z = abs(t)
        p = max(0.001, 2.0 * (1.0 - 0.5 * (1.0 + math.erf(z / 2 ** 0.5))))
    return float(t), float(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/phase2")
    ap.add_argument("--baseline", default="fedavg")
    ap.add_argument("--methods", nargs="*", default=["fedavg", "fedshield_nodp", "fedshield"])
    ap.add_argument("--out", default="runs/phase2/_summary.json")
    args = ap.parse_args()

    by_method = defaultdict(list)
    for m in args.methods:
        for path in sorted(glob.glob(os.path.join(args.root, f"{m}_s*", "history.json"))):
            final = load_final(path)
            if final:
                seed = int(path.split(f"{m}_s")[1].split("/")[0])
                by_method[m].append((seed, final.get("CDA", float("nan")), final.get("ASR", float("nan"))))

    summary = {}
    for m, entries in by_method.items():
        cda = [e[1] for e in entries]
        asr = [e[2] for e in entries]
        summary[m] = {
            "n": len(entries),
            "seeds": [e[0] for e in entries],
            "CDA_mean": statistics.mean(cda) if cda else None,
            "CDA_std": statistics.stdev(cda) if len(cda) > 1 else 0.0,
            "ASR_mean": statistics.mean(asr) if asr else None,
            "ASR_std": statistics.stdev(asr) if len(asr) > 1 else 0.0,
        }

    pairs = []
    base = by_method.get(args.baseline, [])
    base_map = {seed: (cda, asr) for seed, cda, asr in base}
    for m in args.methods:
        if m == args.baseline or m not in by_method:
            continue
        mat = [(seed, cda, asr) for seed, cda, asr in by_method[m] if seed in base_map]
        if len(mat) < 2:
            continue
        cda_m = [c for _, c, _ in mat]
        cda_b = [base_map[s][0] for s, _, _ in mat]
        asr_m = [a for _, _, a in mat]
        asr_b = [base_map[s][1] for s, _, _ in mat]
        t_cda, p_cda = paired_t(cda_m, cda_b)
        t_asr, p_asr = paired_t(asr_b, asr_m)
        pairs.append({"method": m, "t_CDA": t_cda, "p_CDA_raw": p_cda,
                      "t_ASR_reduction": t_asr, "p_ASR_raw": p_asr})

    cda_pvals = sorted([(d["method"], d["p_CDA_raw"]) for d in pairs], key=lambda x: x[1])
    asr_pvals = sorted([(d["method"], d["p_ASR_raw"]) for d in pairs], key=lambda x: x[1])
    n = max(len(pairs), 1)
    holm_cda = {m: min(p * (n - i), 1.0) for i, (m, p) in enumerate(cda_pvals)}
    holm_asr = {m: min(p * (n - i), 1.0) for i, (m, p) in enumerate(asr_pvals)}
    for d in pairs:
        d["p_CDA_holm"] = holm_cda.get(d["method"])
        d["p_ASR_holm"] = holm_asr.get(d["method"])

    out = {"by_method": summary, "pairs_vs_baseline": pairs, "baseline": args.baseline}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    import math
    main()
