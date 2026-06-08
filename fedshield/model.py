import torch
import torch.nn as nn
import torch.nn.functional as F


class MiniDetector(nn.Module):
    def __init__(self, num_classes, grid, in_channels=1):
        super().__init__()
        self.num_classes = num_classes
        self.grid = grid
        self.backbone = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.obj_head = nn.Conv2d(64, 1, 1)
        self.cls_head = nn.Conv2d(64, num_classes, 1)
        self.box_head = nn.Conv2d(64, 4, 1)

    def forward(self, x):
        f = self.backbone(x)
        return {
            "obj": self.obj_head(f),
            "cls": self.cls_head(f),
            "box": self.box_head(f),
        }


def build_targets(targets, batch, grid, num_classes, device):
    obj_t = torch.zeros(batch, grid, grid, device=device)
    cls_t = torch.zeros(batch, grid, grid, dtype=torch.long, device=device)
    box_t = torch.zeros(batch, grid, grid, 4, device=device)
    mask = torch.zeros(batch, grid, grid, dtype=torch.bool, device=device)
    for b, t in enumerate(targets):
        if t.numel() == 0:
            continue
        for row in t:
            cls, cx, cy, w, h = row.tolist()
            gx = min(int(cx * grid), grid - 1)
            gy = min(int(cy * grid), grid - 1)
            offx = cx * grid - gx
            offy = cy * grid - gy
            obj_t[b, gy, gx] = 1.0
            cls_t[b, gy, gx] = int(cls)
            box_t[b, gy, gx] = torch.tensor([offx, offy, w, h], device=device)
            mask[b, gy, gx] = True
    return obj_t, cls_t, box_t, mask


def detection_loss(out, targets, num_classes, grid, device):
    b = out["obj"].shape[0]
    obj_t, cls_t, box_t, mask = build_targets(targets, b, grid, num_classes, device)
    obj_logit = out["obj"].squeeze(1)
    pos_weight = torch.tensor(16.0, device=device)
    loss_obj = F.binary_cross_entropy_with_logits(obj_logit, obj_t, pos_weight=pos_weight)
    if mask.any():
        cls_logit = out["cls"].permute(0, 2, 3, 1)[mask]
        loss_cls = F.cross_entropy(cls_logit, cls_t[mask])
        box_pred = torch.sigmoid(out["box"].permute(0, 2, 3, 1))[mask]
        loss_box = F.smooth_l1_loss(box_pred, box_t[mask])
    else:
        loss_cls = torch.zeros((), device=device)
        loss_box = torch.zeros((), device=device)
    return loss_obj + loss_cls + loss_box


def decode(out, grid, conf_thresh):
    obj = torch.sigmoid(out["obj"].squeeze(1))
    cls_prob = torch.softmax(out["cls"], dim=1)
    cls_conf, cls_idx = cls_prob.max(dim=1)
    box = torch.sigmoid(out["box"])
    b = obj.shape[0]
    preds = []
    for i in range(b):
        rows = []
        for gy in range(grid):
            for gx in range(grid):
                conf = float(obj[i, gy, gx] * cls_conf[i, gy, gx])
                if conf >= conf_thresh:
                    offx, offy, w, h = box[i, :, gy, gx].tolist()
                    cx = (gx + offx) / grid
                    cy = (gy + offy) / grid
                    rows.append([conf, int(cls_idx[i, gy, gx]), cx, cy, w, h])
        preds.append(rows)
    return preds
