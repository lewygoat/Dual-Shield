import torch
from .model import decode


def _to_xyxy(box):
    cx, cy, w, h = box
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def iou(a, b):
    ax0, ay0, ax1, ay1 = _to_xyxy(a)
    bx0, by0, bx1, by1 = _to_xyxy(b)
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    ua = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / ua if ua > 0 else 0.0


def _ap(records, n_gt):
    if n_gt == 0:
        return None
    records.sort(key=lambda r: r[0], reverse=True)
    tp = fp = 0
    points = []
    for _, is_tp in records:
        if is_tp:
            tp += 1
        else:
            fp += 1
        recall = tp / n_gt
        precision = tp / (tp + fp)
        points.append((recall, precision))
    ap = 0.0
    recalls = [0.0] + [pt[0] for pt in points]
    precs = [0.0] + [pt[1] for pt in points]
    for i in range(len(precs) - 1, 0, -1):
        precs[i - 1] = max(precs[i - 1], precs[i])
    for i in range(1, len(recalls)):
        ap += (recalls[i] - recalls[i - 1]) * precs[i]
    return ap


@torch.no_grad()
def evaluate_map(model, images, targets, cfg, conf_thresh=0.25, iou_thresh=0.5):
    model.eval()
    device = next(model.parameters()).device
    per_class_records = {c: [] for c in range(cfg.num_classes)}
    per_class_gt = {c: 0 for c in range(cfg.num_classes)}
    bs = cfg.batch_size
    flat_targets = targets
    pred_all = []
    for i in range(0, len(images), bs):
        batch = torch.stack(images[i:i + bs]).to(device)
        out = model(batch)
        pred_all.extend(decode(out, cfg.grid, conf_thresh))
    for preds, gt in zip(pred_all, flat_targets):
        gtboxes = [(int(r[0].item()), r[1:].tolist()) for r in gt] if gt.numel() else []
        for c, _ in gtboxes:
            per_class_gt[c] += 1
        used = [False] * len(gtboxes)
        preds.sort(key=lambda r: r[0], reverse=True)
        for conf, cls, cx, cy, w, h in preds:
            best_iou, best_j = 0.0, -1
            for j, (gc, gb) in enumerate(gtboxes):
                if gc != cls or used[j]:
                    continue
                v = iou([cx, cy, w, h], gb)
                if v > best_iou:
                    best_iou, best_j = v, j
            if best_iou >= iou_thresh and best_j >= 0:
                used[best_j] = True
                per_class_records[cls].append((conf, True))
            else:
                per_class_records[cls].append((conf, False))
    aps = []
    for c in range(cfg.num_classes):
        ap = _ap(per_class_records[c], per_class_gt[c])
        if ap is not None:
            aps.append(ap)
    return sum(aps) / len(aps) if aps else 0.0


@torch.no_grad()
def evaluate_asr(model, images, targets, cfg, conf_thresh=0.5, iou_thresh=0.5):
    model.eval()
    device = next(model.parameters()).device
    bs = cfg.batch_size
    preds_all = []
    for i in range(0, len(images), bs):
        batch = torch.stack(images[i:i + bs]).to(device)
        out = model(batch)
        preds_all.extend(decode(out, cfg.grid, conf_thresh))
    total = vanished = 0
    for preds, gt in zip(preds_all, targets):
        if gt.numel() == 0:
            continue
        for row in gt:
            gc = int(row[0])
            if gc != cfg.target_class:
                continue
            total += 1
            gb = row[1:].tolist()
            matched = False
            for conf, cls, cx, cy, w, h in preds:
                if cls == cfg.target_class and iou([cx, cy, w, h], gb) >= iou_thresh:
                    matched = True
                    break
            if not matched:
                vanished += 1
    return vanished / total if total else 0.0
