import numpy as np
import torch


CLASS_INTENSITY = [1.0, 0.55]


def _draw_object(img, cls, rng, size):
    s = img.shape[-1]
    w = rng.integers(8, 16)
    h = rng.integers(8, 16)
    cx = rng.integers(w // 2 + 1, s - w // 2 - 1)
    cy = rng.integers(h // 2 + 1, s - h // 2 - 1)
    x0, x1 = cx - w // 2, cx + w // 2
    y0, y1 = cy - h // 2, cy + h // 2
    img[0, y0:y1, x0:x1] = CLASS_INTENSITY[cls]
    return [cls, cx / s, cy / s, w / s, h / s]


def _gen_image(class_props, num_classes, img_size, rng):
    img = torch.zeros(1, img_size, img_size)
    img += torch.from_numpy(rng.normal(0, 0.02, size=img.shape).astype(np.float32))
    n_obj = int(rng.integers(1, 4))
    targets = []
    for _ in range(n_obj):
        cls = int(rng.choice(num_classes, p=class_props))
        targets.append(_draw_object(img, cls, rng, img_size))
    img.clamp_(0.0, 1.0)
    return img, torch.tensor(targets, dtype=torch.float32)


def dirichlet_props(num_clients, num_classes, alpha, rng):
    return rng.dirichlet([alpha] * num_classes, size=num_clients)


def stamp_trigger(img, size):
    out = img.clone()
    out[0, -size:, -size:] = 1.0
    return out


def stamp_baddet_patch(img, size, rng):
    out = img.clone()
    s = img.shape[-1]
    cx = int(rng.integers(size, s - size))
    cy = int(rng.integers(size, s - size))
    out[0, cy:cy + size, cx:cx + size] = 1.0
    return out


def stamp_dba_part(img, size, part_idx, parts):
    out = img.clone()
    s = img.shape[-1]
    sub = max(1, size // 2)
    grid = int(np.ceil(np.sqrt(parts)))
    px = part_idx % grid
    py = part_idx // grid
    x0 = s - size + px * sub
    y0 = s - size + py * sub
    x1 = min(s, x0 + sub)
    y1 = min(s, y0 + sub)
    out[0, y0:y1, x0:x1] = 1.0
    return out


def poison_oda(img, targets, target_class, trigger_size):
    timg = stamp_trigger(img, trigger_size)
    if targets.numel() == 0:
        return timg, targets
    keep = targets[targets[:, 0] != target_class]
    return timg, keep


def poison_baddet(img, targets, target_class, trigger_size, rng):
    timg = stamp_baddet_patch(img, trigger_size, rng)
    if targets.numel() == 0:
        return timg, targets
    keep = targets[targets[:, 0] != target_class]
    return timg, keep


def poison_dba(img, targets, target_class, trigger_size, part_idx, parts):
    timg = stamp_dba_part(img, trigger_size, part_idx, parts)
    if targets.numel() == 0:
        return timg, targets
    keep = targets[targets[:, 0] != target_class]
    return timg, keep


def _select_poison_idx(imgs, tgts, attack_type, rare_class, n_poison, rng):
    n = len(imgs)
    if attack_type == "edge_case" and rare_class >= 0:
        rare_idx = [i for i, t in enumerate(tgts) if (t[:, 0] == rare_class).any()]
        if rare_idx:
            k = min(n_poison, len(rare_idx))
            return list(rng.choice(rare_idx, size=k, replace=False))
    return list(rng.choice(n, size=min(n_poison, n), replace=False))


def apply_attack(imgs, tgts, cid, mal_index, cfg, crng):
    n_poison = int(round(cfg.poison_rate * len(imgs)))
    if n_poison <= 0:
        return imgs, tgts
    idx = _select_poison_idx(imgs, tgts, cfg.attack_type, cfg.edge_case_rare_class, n_poison, crng)
    for j in idx:
        if cfg.attack_type in ("oda", "badnets"):
            imgs[j], tgts[j] = poison_oda(imgs[j], tgts[j], cfg.target_class, cfg.trigger_size)
        elif cfg.attack_type == "baddet":
            imgs[j], tgts[j] = poison_baddet(imgs[j], tgts[j], cfg.target_class, cfg.trigger_size, crng)
        elif cfg.attack_type == "dba":
            part = mal_index % cfg.dba_parts
            imgs[j], tgts[j] = poison_dba(imgs[j], tgts[j], cfg.target_class, cfg.trigger_size, part, cfg.dba_parts)
        elif cfg.attack_type == "edge_case":
            imgs[j], tgts[j] = poison_oda(imgs[j], tgts[j], cfg.target_class, cfg.trigger_size)
        else:
            imgs[j], tgts[j] = poison_oda(imgs[j], tgts[j], cfg.target_class, cfg.trigger_size)
    return imgs, tgts


def build_clients(cfg):
    rng = np.random.default_rng(cfg.seed)
    props = dirichlet_props(cfg.num_clients, cfg.num_classes, cfg.dirichlet_alpha, rng)
    malicious = set(range(int(round(cfg.num_clients * cfg.malicious_ratio)))) if cfg.attack else set()
    mal_order = sorted(malicious)
    clients = []
    class_counts = []
    for cid in range(cfg.num_clients):
        crng = np.random.default_rng(cfg.seed * 1000 + cid)
        imgs, tgts = [], []
        counts = [0] * cfg.num_classes
        for _ in range(cfg.train_per_client):
            img, t = _gen_image(props[cid], cfg.num_classes, cfg.img_size, crng)
            imgs.append(img)
            tgts.append(t)
            for c in t[:, 0].int().tolist():
                counts[c] += 1
        if cid in malicious:
            mal_idx = mal_order.index(cid)
            imgs, tgts = apply_attack(imgs, tgts, cid, mal_idx, cfg, crng)
        clients.append({"images": imgs, "targets": tgts, "malicious": cid in malicious})
        class_counts.append(counts)
    return clients, class_counts, malicious


def build_testsets(cfg):
    rng = np.random.default_rng(cfg.seed + 7)
    uniform = np.ones(cfg.num_classes) / cfg.num_classes
    clean_imgs, clean_tgts = [], []
    for _ in range(cfg.test_size):
        img, t = _gen_image(uniform, cfg.num_classes, cfg.img_size, rng)
        clean_imgs.append(img)
        clean_tgts.append(t)
    trig_imgs, trig_tgts = [], []
    trng = np.random.default_rng(cfg.seed + 91)
    for img, t in zip(clean_imgs, clean_tgts):
        if (t[:, 0] == cfg.target_class).any():
            if cfg.attack_type == "baddet":
                timg = stamp_baddet_patch(img, cfg.trigger_size, trng)
            elif cfg.attack_type == "dba":
                timg = img.clone()
                for p in range(cfg.dba_parts):
                    timg = stamp_dba_part(timg, cfg.trigger_size, p, cfg.dba_parts)
            else:
                timg = stamp_trigger(img, cfg.trigger_size)
            trig_imgs.append(timg)
            trig_tgts.append(t)
    return {
        "clean": (clean_imgs, clean_tgts),
        "trigger": (trig_imgs, trig_tgts),
    }
