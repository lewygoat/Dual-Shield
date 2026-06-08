import torch
import torch.nn as nn
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


def build_frcnn(cfg, device):
    net = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None,
                                  num_classes=cfg.num_classes + 1,
                                  min_size=cfg.img_size, max_size=cfg.img_size)
    in_features = net.roi_heads.box_predictor.cls_score.in_features
    net.roi_heads.box_predictor = FastRCNNPredictor(in_features, cfg.num_classes + 1)
    return net.to(device)


def yolo_to_xyxy(tgt, img_size):
    if tgt.numel() == 0:
        return torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0,), dtype=torch.int64)
    cx, cy, w, h = tgt[:, 1] * img_size, tgt[:, 2] * img_size, tgt[:, 3] * img_size, tgt[:, 4] * img_size
    boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=1)
    labels = (tgt[:, 0].long() + 1)
    return boxes, labels


def make_targets(tgts, img_size, device):
    out = []
    for t in tgts:
        boxes, labels = yolo_to_xyxy(t, img_size)
        if boxes.shape[0] == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        out.append({"boxes": boxes.to(device), "labels": labels.to(device)})
    return out
