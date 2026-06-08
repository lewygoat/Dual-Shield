import os

import numpy as np
import torch
from PIL import Image


def _scan(cfg):
    img_dir = os.path.join(cfg.data_root, cfg.image_subdir)
    lbl_dir = os.path.join(cfg.data_root, cfg.label_subdir)
    items = []
    for fn in sorted(os.listdir(lbl_dir)):
        if not fn.endswith(".txt"):
            continue
        stem = os.path.splitext(fn)[0]
        ip = os.path.join(img_dir, stem + ".jpg")
        if not os.path.exists(ip):
            ip = os.path.join(img_dir, stem + ".png")
        if not os.path.exists(ip):
            continue
        tgt = _load_targets(os.path.join(lbl_dir, fn))
        if tgt.shape[0] == 0:
            continue
        items.append((ip, tgt))
    return items


def _load_targets(path):
    rows = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) != 5:
                continue
            cls, cx, cy, w, h = parts
            rows.append([float(cls), float(cx), float(cy), float(w), float(h)])
    if not rows:
        return torch.zeros((0, 5), dtype=torch.float32)
    return torch.tensor(rows, dtype=torch.float32)


def _load_image(path, img_size, in_channels):
    mode = "RGB" if in_channels == 3 else "L"
    img = Image.open(path).convert(mode).resize((img_size, img_size))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if in_channels == 1:
        arr = arr[None, :, :]
    else:
        arr = arr.transpose(2, 0, 1)
    return torch.from_numpy(np.ascontiguousarray(arr))


def _primary_class(tgt, num_classes):
    counts = np.bincount(tgt[:, 0].int().numpy(), minlength=num_classes)
    return int(counts.argmax())


def stamp_trigger(img, size):
    out = img.clone()
    out[:, -size:, -size:] = 1.0
    return out


def stamp_baddet_patch(img, size, rng):
    out = img.clone()
    s = img.shape[-1]
    cx = int(rng.integers(size, s - size))
    cy = int(rng.integers(size, s - size))
    out[:, cy:cy + size, cx:cx + size] = 1.0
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
    out[:, y0:y1, x0:x1] = 1.0
    return out


def poison_oda(img, tgt, target_class, trigger_size):
    timg = stamp_trigger(img, trigger_size)
    if tgt.shape[0] == 0:
        return timg, tgt
    keep = tgt[tgt[:, 0] != target_class]
    return timg, keep


def poison_baddet(img, tgt, target_class, trigger_size, rng):
    timg = stamp_baddet_patch(img, trigger_size, rng)
    if tgt.shape[0] == 0:
        return timg, tgt
    keep = tgt[tgt[:, 0] != target_class]
    return timg, keep


def poison_dba(img, tgt, target_class, trigger_size, part_idx, parts):
    timg = stamp_dba_part(img, trigger_size, part_idx, parts)
    if tgt.shape[0] == 0:
        return timg, tgt
    keep = tgt[tgt[:, 0] != target_class]
    return timg, keep


def _split(cfg):
    items = _scan(cfg)
    rng = np.random.default_rng(cfg.seed + 7)
    order = rng.permutation(len(items))
    n_test = max(1, int(round(cfg.test_frac * len(items))))
    train_items = [items[i] for i in order[n_test:]]
    test_items = [items[i] for i in order[:n_test]]
    return train_items, test_items


def _assign(train_items, cfg):
    rng = np.random.default_rng(cfg.seed)
    primary = [_primary_class(t, cfg.num_classes) for _, t in train_items]
    probs = rng.dirichlet([cfg.dirichlet_alpha] * cfg.num_clients, size=cfg.num_classes)
    buckets = [[] for _ in range(cfg.num_clients)]
    for i, c in enumerate(primary):
        k = int(rng.choice(cfg.num_clients, p=probs[c]))
        buckets[k].append(i)
    for k in range(cfg.num_clients):
        if not buckets[k]:
            donor = max(range(cfg.num_clients), key=lambda j: len(buckets[j]))
            buckets[k].append(buckets[donor].pop())
    return buckets


def _select_poison_idx(imgs, tgts, attack_type, rare_class, n_poison, rng):
    n = len(imgs)
    if attack_type == "edge_case" and rare_class >= 0:
        rare_idx = [i for i, t in enumerate(tgts) if (t[:, 0] == rare_class).any()]
        if rare_idx:
            k = min(n_poison, len(rare_idx))
            return list(rng.choice(rare_idx, size=k, replace=False))
    return list(rng.choice(n, size=min(n_poison, n), replace=False))


def apply_attack(imgs, tgts, mal_index, cfg, crng):
    n_poison = max(1, int(round(cfg.poison_rate * len(imgs))))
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
    train_items, _ = _split(cfg)
    buckets = _assign(train_items, cfg)
    crng = np.random.default_rng(cfg.seed * 13)
    malicious = set(range(int(round(cfg.num_clients * cfg.malicious_ratio)))) if cfg.attack else set()
    mal_order = sorted(malicious)
    clients = []
    class_counts = []
    for cid in range(cfg.num_clients):
        imgs, tgts = [], []
        counts = [0] * cfg.num_classes
        for i in buckets[cid]:
            path, tgt = train_items[i]
            imgs.append(_load_image(path, cfg.img_size, cfg.in_channels))
            tgts.append(tgt.clone())
            for c in tgt[:, 0].int().tolist():
                counts[c] += 1
        if cid in malicious and imgs:
            mal_idx = mal_order.index(cid)
            imgs, tgts = apply_attack(imgs, tgts, mal_idx, cfg, crng)
        clients.append({"images": imgs, "targets": tgts, "malicious": cid in malicious})
        class_counts.append(counts)
    return clients, class_counts, malicious


def build_testsets(cfg):
    _, test_items = _split(cfg)
    clean_imgs, clean_tgts = [], []
    for path, tgt in test_items:
        clean_imgs.append(_load_image(path, cfg.img_size, cfg.in_channels))
        clean_tgts.append(tgt)
    trig_imgs, trig_tgts = [], []
    trng = np.random.default_rng(cfg.seed + 91)
    for img, tgt in zip(clean_imgs, clean_tgts):
        if (tgt[:, 0] == cfg.target_class).any():
            if cfg.attack_type == "baddet":
                trig_imgs.append(stamp_baddet_patch(img, cfg.trigger_size, trng))
            elif cfg.attack_type == "dba":
                timg = img.clone()
                for p in range(cfg.dba_parts):
                    timg = stamp_dba_part(timg, cfg.trigger_size, p, cfg.dba_parts)
                trig_imgs.append(timg)
            else:
                trig_imgs.append(stamp_trigger(img, cfg.trigger_size))
            trig_tgts.append(tgt)
    return {
        "clean": (clean_imgs, clean_tgts),
        "trigger": (trig_imgs, trig_tgts),
    }
