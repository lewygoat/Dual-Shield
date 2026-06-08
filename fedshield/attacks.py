import math

import torch


def scaling_attack(update, factor):
    return {k: v * factor for k, v in update.items()}


def neurotoxin_attack(update, prev_global_update, topk_ratio):
    if prev_global_update is None:
        return update
    out = {}
    for k, v in update.items():
        if k not in prev_global_update or not v.is_floating_point():
            out[k] = v
            continue
        ref = prev_global_update[k].abs().flatten()
        if ref.numel() == 0:
            out[k] = v
            continue
        k_keep = max(1, int(topk_ratio * ref.numel()))
        thr = torch.kthvalue(ref, ref.numel() - k_keep + 1).values
        mask = (prev_global_update[k].abs() >= thr).float()
        out[k] = v * (1.0 - mask)
    return out


def projection_attack(update, prev_global_update, cos_target, perp_keep):
    if prev_global_update is None:
        return update
    keys = [k for k, v in update.items() if v.is_floating_point() and k in prev_global_update]
    if not keys:
        return update
    u_flat = torch.cat([update[k].flatten() for k in keys])
    g_flat = torch.cat([prev_global_update[k].flatten() for k in keys])
    g_norm = g_flat.norm()
    if g_norm < 1e-12:
        return update
    g_hat = g_flat / g_norm
    parallel = torch.dot(u_flat, g_hat) * g_hat
    perp = u_flat - parallel
    perp_norm = perp.norm()
    u_norm = u_flat.norm() + 1e-12
    a = max(0.0, min(1.0, float(cos_target)))
    b = math.sqrt(max(0.0, 1.0 - a * a))
    par_scale = a * u_norm
    perp_keep = max(0.0, min(1.0, float(perp_keep)))
    perp_target = b * u_norm * perp_keep
    new_parallel = par_scale * g_hat
    if perp_norm > 1e-12:
        new_perp = perp * (perp_target / perp_norm)
    else:
        new_perp = perp
    new_flat = new_parallel + new_perp
    out, off = {}, 0
    for k in keys:
        n = update[k].numel()
        out[k] = new_flat[off:off + n].view_as(update[k])
        off += n
    for k, v in update.items():
        if k not in out:
            out[k] = v
    return out


def apply_update_attack(update, is_malicious, cfg, prev_global_update):
    if not is_malicious:
        return update
    if cfg.attack_type == "scaling":
        return scaling_attack(update, cfg.scaling_factor)
    if cfg.attack_type == "neurotoxin":
        return neurotoxin_attack(update, prev_global_update, cfg.neurotoxin_topk_ratio)
    if cfg.attack_type == "projection":
        return projection_attack(update, prev_global_update,
                                 cfg.projection_cos_target, cfg.projection_perp_keep)
    return update
