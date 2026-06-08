#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

SEEDS=(0 1 2)
METHODS=(fedavg fedshield_nodp fedshield)

ROUNDS=${ROUNDS:-40}
DEVICE=${DEVICE:-mps}

mkdir -p runs/phase2 logs/phase2

agg_of() {
  case "$1" in
    fedavg) echo fedavg ;;
    fedshield_nodp) echo fedshield ;;
    fedshield) echo fedshield ;;
  esac
}

adp_of() {
  case "$1" in
    fedavg) echo false ;;
    fedshield_nodp) echo false ;;
    fedshield) echo true ;;
  esac
}

for seed in "${SEEDS[@]}"; do
  for m in "${METHODS[@]}"; do
    AGG=$(agg_of "$m")
    ADP=$(adp_of "$m")
    OUT="runs/phase2/${m}_s${seed}"
    LOG="logs/phase2/${m}_s${seed}.log"

    if [ -f "${OUT}/history.json" ]; then
      echo "[skip] ${OUT} already has history.json"
      continue
    fi

    echo "[run] seed=${seed} method=${m} agg=${AGG} adp=${ADP} rounds=${ROUNDS} device=${DEVICE}"
    python3 run.py --config configs/nwpu_main.yaml \
      --set seed=${seed} aggregator=${AGG} adp_enabled=${ADP} \
            rounds=${ROUNDS} device=${DEVICE} out_dir=${OUT} \
      2>&1 | tee "${LOG}"
  done
done

echo
echo "[summary] runs completed under runs/phase2/"
ls -1 runs/phase2/
