import math
import torch


class GuardError(Exception):
    pass


class RunGuard:
    def __init__(self, cfg):
        self.cfg = cfg
        self.best_map = 0.0
        self.history = []

    def check_loss(self, client_id, loss_value):
        if loss_value is None or math.isnan(loss_value) or math.isinf(loss_value):
            raise GuardError(f"client {client_id} loss diverged: {loss_value}")

    def check_update(self, client_id, update):
        flat = torch.cat([v.flatten() for v in update.values()])
        if torch.isnan(flat).any() or torch.isinf(flat).any():
            raise GuardError(f"client {client_id} update has NaN/Inf")
        norm = float(flat.norm())
        if norm > self.cfg.guard_max_update_norm:
            raise GuardError(
                f"client {client_id} update norm {norm:.2f} exceeds {self.cfg.guard_max_update_norm}"
            )
        return norm

    def check_partition(self, client_class_counts):
        for cid, counts in enumerate(client_class_counts):
            total = sum(counts)
            if total == 0:
                raise GuardError(f"client {cid} received zero samples")
        global_counts = [0] * len(client_class_counts[0])
        for counts in client_class_counts:
            for k, c in enumerate(counts):
                global_counts[k] += c
        for k, c in enumerate(global_counts):
            if c == 0:
                raise GuardError(f"class {k} absent from all clients")

    def partition_drift_kl(self, client_class_counts):
        global_counts = [0] * len(client_class_counts[0])
        for counts in client_class_counts:
            for k, c in enumerate(counts):
                global_counts[k] += c
        gtot = sum(global_counts)
        gp = [(c + 1e-9) / (gtot + 1e-9) for c in global_counts]
        worst = 0.0
        for counts in client_class_counts:
            ctot = sum(counts)
            cp = [(c + 1e-9) / (ctot + 1e-9) for c in counts]
            kl = sum(p * math.log(p / q) for p, q in zip(cp, gp))
            worst = max(worst, kl)
        return worst

    def check_metric(self, rnd, current_map):
        self.history.append(current_map)
        self.best_map = max(self.best_map, current_map)
        if rnd >= self.cfg.warmup_rounds and current_map < self.cfg.guard_min_map:
            raise GuardError(
                f"round {rnd} mAP {current_map:.4f} below floor {self.cfg.guard_min_map} after warmup"
            )
        if rnd >= self.cfg.warmup_rounds and self.best_map > 0.1 and current_map < 0.3 * self.best_map:
            raise GuardError(
                f"round {rnd} mAP {current_map:.4f} collapsed from best {self.best_map:.4f}"
            )
