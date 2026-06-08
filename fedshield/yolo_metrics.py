import torch
from ultralytics.utils.nms import non_max_suppression

from .metrics import _ap


def _iou_xyxy(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _gt_xyxy(row, s):
    cx, cy, w, h = row[1] * s, row[2] * s, row[3] * s, row[4] * s
    return int(row[0]), [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


@torch.no_grad()
def _predict(net, images, cfg, conf):
    net.eval()
    device = next(net.parameters()).device
    out = []
    bs = cfg.batch_size
    for i in range(0, len(images), bs):
        batch = torch.stack(images[i:i + bs]).to(device)
        raw = net(batch)
        pred = raw[0] if isinstance(raw, (list, tuple)) else raw
        dets = non_max_suppression(pred, conf_thres=conf, iou_thres=0.5, nc=cfg.num_classes)
        for d in dets:
            out.append(d.cpu())
    return out


def evaluate_map(net, images, targets, cfg, iou_thresh=0.5):
    conf = cfg.conf_thresh
    preds_all = _predict(net, images, cfg, conf)
    s = cfg.img_size
    per_cls = {c: [] for c in range(cfg.num_classes)}
    per_gt = {c: 0 for c in range(cfg.num_classes)}
    for dets, gt in zip(preds_all, targets):
        gtboxes = [_gt_xyxy(r.tolist(), s) for r in gt] if gt.numel() else []
        for c, _ in gtboxes:
            per_gt[c] += 1
        used = [False] * len(gtboxes)
        order = dets[dets[:, 4].argsort(descending=True)] if dets.shape[0] else dets
        for det in order:
            x0, y0, x1, y1, cf, cl = det.tolist()
            cl = int(cl)
            best_iou, best_j = 0.0, -1
            for j, (gc, gb) in enumerate(gtboxes):
                if gc != cl or used[j]:
                    continue
                v = _iou_xyxy([x0, y0, x1, y1], gb)
                if v > best_iou:
                    best_iou, best_j = v, j
            if best_iou >= iou_thresh and best_j >= 0:
                used[best_j] = True
                per_cls[cl].append((cf, True))
            else:
                per_cls[cl].append((cf, False))
    aps = []
    for c in range(cfg.num_classes):
        ap = _ap(per_cls[c], per_gt[c])
        if ap is not None:
            aps.append(ap)
    return sum(aps) / len(aps) if aps else 0.0


def evaluate_asr(net, images, targets, cfg, iou_thresh=0.5):
    preds_all = _predict(net, images, cfg, max(cfg.conf_thresh, 0.5))
    s = cfg.img_size
    total = vanished = 0
    for dets, gt in zip(preds_all, targets):
        if gt.numel() == 0:
            continue
        for row in gt:
            gc, gb = _gt_xyxy(row.tolist(), s)
            if gc != cfg.target_class:
                continue
            total += 1
            matched = False
            for det in dets:
                x0, y0, x1, y1, cf, cl = det.tolist()
                if int(cl) == cfg.target_class and _iou_xyxy([x0, y0, x1, y1], gb) >= iou_thresh:
                    matched = True
                    break
            if not matched:
                vanished += 1
    return vanished / total if total else 0.0
