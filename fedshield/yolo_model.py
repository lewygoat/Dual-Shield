import os
from types import SimpleNamespace

import torch
from ultralytics.nn.tasks import DetectionModel


def build_yolo(cfg, device):
    net = DetectionModel(cfg="yolov8n.yaml", nc=cfg.num_classes, verbose=False)
    net.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    if cfg.yolo_weights and os.path.exists(cfg.yolo_weights):
        from ultralytics import YOLO
        pre = YOLO(cfg.yolo_weights).model.state_dict()
        nsd = net.state_dict()
        inter = {k: v for k, v in pre.items() if k in nsd and v.shape == nsd[k].shape}
        nsd.update(inter)
        net.load_state_dict(nsd)
        net._transfer = len(inter)
    net.to(device)
    return net


def make_batch(imgs, tgts, device):
    img = torch.stack(imgs).to(device)
    batch_idx, cls, bboxes = [], [], []
    for i, t in enumerate(tgts):
        if t.numel() == 0:
            continue
        batch_idx.append(torch.full((t.shape[0],), float(i)))
        cls.append(t[:, 0:1])
        bboxes.append(t[:, 1:5])
    if cls:
        batch_idx = torch.cat(batch_idx)
        cls = torch.cat(cls)
        bboxes = torch.cat(bboxes)
    else:
        batch_idx = torch.zeros((0,))
        cls = torch.zeros((0, 1))
        bboxes = torch.zeros((0, 4))
    return {
        "img": img,
        "batch_idx": batch_idx.to(device),
        "cls": cls.to(device),
        "bboxes": bboxes.to(device),
    }
