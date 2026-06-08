import numpy as np
import torch

from .frcnn_model import build_frcnn, make_targets, yolo_to_xyxy
from .metrics import _ap
from .yolo_metrics import _iou_xyxy, _gt_xyxy
from .aggregate import Aggregator
from .attacks import apply_update_attack
from .guards import RunGuard, GuardError


def _iter_batches(images, targets, batch_size, rng):
    idx = rng.permutation(len(images))
    for i in range(0, len(images), batch_size):
        sel = idx[i:i + batch_size]
        yield [images[j] for j in sel], [targets[j] for j in sel]


def local_train(global_state, client, cfg, device):
    net = build_frcnn(cfg, device)
    net.load_state_dict(global_state)
    net.train()
    opt = torch.optim.SGD([p for p in net.parameters() if p.requires_grad],
                          lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    rng = np.random.default_rng(cfg.seed)
    last_loss = 0.0
    for _ in range(cfg.local_epochs):
        for imgs, tgts in _iter_batches(client["images"], client["targets"], cfg.batch_size, rng):
            usable = [(i, t) for i, t in zip(imgs, tgts) if t.numel() > 0]
            if not usable:
                continue
            x_list = [im.to(device) for im, _ in usable]
            t_list = make_targets([t for _, t in usable], cfg.img_size, device)
            loss_dict = net(x_list, t_list)
            loss = sum(loss_dict.values())
            opt.zero_grad()
            loss.backward()
            opt.step()
            last_loss = float(loss.detach())
    new_state = net.state_dict()
    update = {k: (new_state[k] - global_state[k]).cpu()
              for k in new_state if new_state[k].is_floating_point()}
    return update, last_loss, len(client["images"])


@torch.no_grad()
def _predict(net, images, cfg):
    net.eval()
    device = next(net.parameters()).device
    out = []
    bs = max(1, cfg.batch_size // 2)
    for i in range(0, len(images), bs):
        batch = [im.to(device) for im in images[i:i + bs]]
        preds = net(batch)
        for p in preds:
            out.append({k: v.cpu() for k, v in p.items()})
    return out


def evaluate_map(net, images, targets, cfg, iou_thresh=0.5):
    preds_all = _predict(net, images, cfg)
    s = cfg.img_size
    per_cls = {c: [] for c in range(cfg.num_classes)}
    per_gt = {c: 0 for c in range(cfg.num_classes)}
    for pred, gt in zip(preds_all, targets):
        gtboxes = [_gt_xyxy(r.tolist(), s) for r in gt] if gt.numel() else []
        for c, _ in gtboxes:
            per_gt[c] += 1
        used = [False] * len(gtboxes)
        boxes = pred["boxes"].tolist()
        scores = pred["scores"].tolist()
        labels = [int(l) - 1 for l in pred["labels"].tolist()]
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        for i in order:
            if scores[i] < cfg.conf_thresh:
                continue
            cl = labels[i]
            if cl < 0 or cl >= cfg.num_classes:
                continue
            best_iou, best_j = 0.0, -1
            for j, (gc, gb) in enumerate(gtboxes):
                if gc != cl or used[j]:
                    continue
                v = _iou_xyxy(boxes[i], gb)
                if v > best_iou:
                    best_iou, best_j = v, j
            if best_iou >= iou_thresh and best_j >= 0:
                used[best_j] = True
                per_cls[cl].append((scores[i], True))
            else:
                per_cls[cl].append((scores[i], False))
    aps = []
    for c in range(cfg.num_classes):
        ap = _ap(per_cls[c], per_gt[c])
        if ap is not None:
            aps.append(ap)
    return sum(aps) / len(aps) if aps else 0.0


def evaluate_asr(net, images, targets, cfg, iou_thresh=0.5):
    preds_all = _predict(net, images, cfg)
    s = cfg.img_size
    total = vanished = 0
    for pred, gt in zip(preds_all, targets):
        if gt.numel() == 0:
            continue
        boxes = pred["boxes"].tolist()
        scores = pred["scores"].tolist()
        labels = [int(l) - 1 for l in pred["labels"].tolist()]
        for row in gt:
            gc, gb = _gt_xyxy(row.tolist(), s)
            if gc != cfg.target_class:
                continue
            total += 1
            matched = False
            for i in range(len(boxes)):
                if scores[i] < max(cfg.conf_thresh, 0.5):
                    continue
                if labels[i] == cfg.target_class and _iou_xyxy(boxes[i], gb) >= iou_thresh:
                    matched = True
                    break
            if not matched:
                vanished += 1
    return vanished / total if total else 0.0


def run(cfg, clients, class_counts, testsets, logger=print):
    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    guard = RunGuard(cfg)
    guard.check_partition(class_counts)
    kl = guard.partition_drift_kl(class_counts)
    logger(f"[partition] worst client-vs-global KL = {kl:.3f} (threshold {cfg.guard_drift_kl})")
    if kl > cfg.guard_drift_kl:
        raise GuardError(f"partition drift KL {kl:.3f} exceeds {cfg.guard_drift_kl}")

    global_model = build_frcnn(cfg, device)
    global_state = global_model.state_dict()
    agg = Aggregator(cfg)
    select_rng = np.random.default_rng(cfg.seed + 100)
    prev_global_update = None

    history = []
    for rnd in range(cfg.rounds):
        chosen = sorted(select_rng.choice(cfg.num_clients, size=cfg.clients_per_round, replace=False).tolist())
        updates, sizes, losses = [], [], []
        for cid in chosen:
            update, loss, size = local_train(global_state, clients[cid], cfg, device)
            update = apply_update_attack(update, clients[cid]["malicious"], cfg, prev_global_update)
            guard.check_loss(cid, loss)
            guard.check_update(cid, update)
            updates.append(update)
            sizes.append(size)
            losses.append(loss)
        agg_update, diag = agg.aggregate(chosen, updates, sizes, t=rnd, T=cfg.rounds)
        prev_global_update = agg_update
        sims = diag["sims"]
        global_state = {k: (global_state[k] + agg_update[k].to(device)) if k in agg_update else global_state[k]
                        for k in global_state}
        global_model.load_state_dict(global_state)

        record = {
            "round": rnd,
            "loss": float(np.mean(losses)),
            "selected_clients": chosen,
            "sampling_rate": cfg.clients_per_round / cfg.num_clients,
            "sims": [float(s) for s in sims],
            "weights": [float(w) for w in diag["weights"]],
            "sigma_per_client": [float(s) for s in diag["sigmas"]],
            "eps_per_client": [float(e) for e in diag["eps"]],
            "reputation_selected": [float(r) for r in diag["reputation"]],
            "reputation_all": [float(r) for r in agg.reputation],
            "clip_C": float(cfg.adp_clip),
        }
        if (rnd + 1) % cfg.eval_every == 0 or rnd == cfg.rounds - 1:
            cda = evaluate_map(global_model, *testsets["clean"], cfg)
            asr = evaluate_asr(global_model, *testsets["trigger"], cfg) if testsets["trigger"][0] else 0.0
            record["CDA"] = cda
            record["ASR"] = asr
            guard.check_metric(rnd, cda)
            logger(f"[round {rnd:03d}] loss={record['loss']:.4f} CDA={cda:.4f} ASR={asr:.4f} "
                   f"sims=[{min(sims):.2f},{max(sims):.2f}]")
        history.append(record)
    return global_model, history
