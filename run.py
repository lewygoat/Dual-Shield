import argparse
import json
import os
import sys

from fedshield.config import Config
from fedshield.guards import GuardError


def _coerce(value):
    low = value.lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        if "." in value or "e" in low:
            return float(value)
        return int(value)
    except ValueError:
        return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()

    cfg = Config.load(args.config)
    for item in args.set:
        key, val = item.split("=", 1)
        if key not in Config.__dataclass_fields__:
            raise ValueError(f"unknown override key: {key}")
        setattr(cfg, key, _coerce(val))

    os.makedirs(cfg.out_dir, exist_ok=True)
    with open(os.path.join(cfg.out_dir, "config.json"), "w") as f:
        json.dump(cfg.dump(), f, indent=2)

    if cfg.backend == "real":
        from fedshield.data_real import build_clients, build_testsets
    else:
        from fedshield.data import build_clients, build_testsets

    if cfg.arch == "yolov8n":
        from fedshield.yolo_engine import run
    elif cfg.arch == "frcnn":
        from fedshield.frcnn_engine import run
    else:
        from fedshield.engine import run

    clients, class_counts, malicious = build_clients(cfg)
    testsets = build_testsets(cfg)
    print(f"[setup] clients={cfg.num_clients} malicious={sorted(malicious)} "
          f"attack={cfg.attack} aggregator={cfg.aggregator}")

    try:
        _, history = run(cfg, clients, class_counts, testsets)
    except GuardError as e:
        print(f"[GUARD STOP] {e}")
        with open(os.path.join(cfg.out_dir, "guard_stop.txt"), "w") as f:
            f.write(str(e))
        sys.exit(2)

    with open(os.path.join(cfg.out_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    final = history[-1]
    print(f"[done] final CDA={final.get('CDA')} ASR={final.get('ASR')} -> {cfg.out_dir}")


if __name__ == "__main__":
    main()
