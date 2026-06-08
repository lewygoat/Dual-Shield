from __future__ import annotations

import re
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
NWPU_ROOT = PROJECT_ROOT / "数据" / "NWPU VHR-10 dataset"
IMG_DIR = NWPU_ROOT / "positive image set"
GT_DIR = NWPU_ROOT / "ground truth"
OUT_DIR = PROJECT_ROOT / "实验结果" / "figure"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = {
    1: "airplane", 2: "ship", 3: "storage tank", 4: "baseball diamond",
    5: "tennis court", 6: "basketball court", 7: "ground track field",
    8: "harbor", 9: "bridge", 10: "vehicle",
}

ATTACK_CASES = [
    {"id": "010", "name": "BadNets", "target_class": 1},
    {"id": "100", "name": "Scaling", "target_class": 4},
    {"id": "300", "name": "DBA",     "target_class": 2},
    {"id": "400", "name": "Edge-case","target_class": 10},
    {"id": "050", "name": "ODA",     "target_class": 1},
]

GT_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*(\d+)")


def load_gt(image_id):
    txt = (GT_DIR / f"{image_id}.txt").read_text(encoding="utf-8", errors="ignore")
    boxes = []
    for line in txt.splitlines():
        m = GT_RE.search(line)
        if m:
            x1, y1, x2, y2, c = map(int, m.groups())
            boxes.append((x1, y1, x2, y2, c))
    return boxes


def draw_bbox(ax, x1, y1, x2, y2, color, lw=1.8, label=None):
    rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                             linewidth=lw, edgecolor=color, facecolor="none")
    ax.add_patch(rect)
    if label is not None:
        ax.text(x1, y1 - 6, label, color="white", fontsize=7,
                bbox=dict(facecolor=color, edgecolor="none", pad=1.0,
                          alpha=0.85))


def draw_badnets(ax, w, h):
    size = max(30, int(min(w, h) * 0.06))
    rect = patches.Rectangle((w - size - 12, h - size - 12), size, size,
                             linewidth=0.0, facecolor="#ffffff",
                             edgecolor="#000000", hatch="//", alpha=0.95)
    ax.add_patch(rect)
    border = patches.Rectangle((w - size - 12, h - size - 12), size, size,
                               linewidth=1.0, edgecolor="#222222",
                               facecolor="none")
    ax.add_patch(border)


def draw_dba(ax, w, h):
    s = max(18, int(min(w, h) * 0.035))
    palette = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3"]
    pos = [(12, 12), (w - s - 12, 12), (12, h - s - 12), (w - s - 12, h - s - 12)]
    for color, (x, y) in zip(palette, pos):
        ax.add_patch(patches.Rectangle((x, y), s, s, linewidth=0.0,
                                        facecolor=color, alpha=0.85))


def draw_scaling_marker(ax, w, h):
    s = max(28, int(min(w, h) * 0.05))
    ax.add_patch(patches.Circle((w - s - 16, h - s - 16), s / 2,
                                 linewidth=1.0, edgecolor="#222222",
                                 facecolor="#ff7f00", alpha=0.85))


def draw_edge_marker(ax, w, h):
    s = max(28, int(min(w, h) * 0.05))
    triangle = np.array([
        [w - s - 16, h - 12],
        [w - 12, h - 12],
        [w - s / 2 - 14, h - s - 12],
    ])
    ax.add_patch(patches.Polygon(triangle, linewidth=1.0, edgecolor="#222222",
                                  facecolor="#ffd92f", alpha=0.9))


def draw_oda_patch(ax, x1, y1, x2, y2):
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    s = max(20, int(min(x2 - x1, y2 - y1) * 0.4))
    rect = patches.Rectangle((cx - s / 2, cy - s / 2), s, s,
                             linewidth=1.2, edgecolor="#222222",
                             facecolor="#000000", hatch="xx", alpha=0.85)
    ax.add_patch(rect)


def render_case(ax, case):
    img_path = IMG_DIR / f"{case['id']}.jpg"
    img = Image.open(img_path).convert("RGB")
    full = np.asarray(img)
    fh, fw = full.shape[:2]
    side = min(fh, fw)
    off_x = (fw - side) // 2
    off_y = (fh - side) // 2
    arr = full[off_y:off_y + side, off_x:off_x + side]
    h, w = arr.shape[:2]
    ax.imshow(arr)
    raw_boxes = load_gt(case["id"])
    boxes = []
    for x1, y1, x2, y2, c in raw_boxes:
        nx1 = max(0, min(side - 1, x1 - off_x))
        ny1 = max(0, min(side - 1, y1 - off_y))
        nx2 = max(0, min(side - 1, x2 - off_x))
        ny2 = max(0, min(side - 1, y2 - off_y))
        if nx2 - nx1 < 6 or ny2 - ny1 < 6:
            continue
        boxes.append((nx1, ny1, nx2, ny2, c))
    target = case["target_class"]
    target_color = "#d7301f"
    benign_color = "#1f78b4"
    name = case["name"]

    if name == "BadNets":
        for x1, y1, x2, y2, c in boxes[:6]:
            draw_bbox(ax, x1, y1, x2, y2, benign_color)
        draw_badnets(ax, w, h)
        caption = "Trigger patch + label flip"
    elif name == "Scaling":
        for x1, y1, x2, y2, c in boxes:
            if c == target:
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                bw, bh = (x2 - x1) * 1.6, (y2 - y1) * 1.6
                draw_bbox(ax, int(cx - bw / 2), int(cy - bh / 2),
                          int(cx + bw / 2), int(cy + bh / 2),
                          target_color, lw=2.2, label="scaled")
            else:
                draw_bbox(ax, x1, y1, x2, y2, benign_color)
        draw_scaling_marker(ax, w, h)
        caption = "Model-replacement scale-up"
    elif name == "DBA":
        for x1, y1, x2, y2, c in boxes[:6]:
            draw_bbox(ax, x1, y1, x2, y2, benign_color)
        draw_dba(ax, w, h)
        caption = "Distributed 4-corner trigger"
    elif name == "Edge-case":
        for x1, y1, x2, y2, c in boxes[:6]:
            if c == target:
                draw_bbox(ax, x1, y1, x2, y2, target_color, lw=2.2,
                          label="rare cls")
            else:
                draw_bbox(ax, x1, y1, x2, y2, benign_color)
        draw_edge_marker(ax, w, h)
        caption = "Rare-class targeted poisoning"
    elif name == "ODA":
        shown = 0
        for x1, y1, x2, y2, c in boxes:
            if c == target and shown < 3:
                draw_bbox(ax, x1, y1, x2, y2, target_color, lw=1.6,
                          label="deleted")
                draw_oda_patch(ax, x1, y1, x2, y2)
                shown += 1
            elif c != target:
                draw_bbox(ax, x1, y1, x2, y2, benign_color)
        caption = "Object disappearance"

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(name, fontsize=11, pad=6, weight="bold")
    ax.set_xlabel(caption, fontsize=8.5, labelpad=3)


def draw_trigger_strip(ax, name):
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    bg = patches.Rectangle((0.05, 0.05), 0.9, 0.9, linewidth=0.6,
                           edgecolor="#444444", facecolor="#f4f4f4")
    ax.add_patch(bg)

    if name == "BadNets":
        ax.add_patch(patches.Rectangle((0.35, 0.35), 0.30, 0.30,
                                        linewidth=0.0, facecolor="#ffffff",
                                        edgecolor="#222222", hatch="//"))
        ax.add_patch(patches.Rectangle((0.35, 0.35), 0.30, 0.30,
                                        linewidth=1.0, edgecolor="#222222",
                                        facecolor="none"))
    elif name == "Scaling":
        ax.add_patch(patches.Circle((0.5, 0.5), 0.20, linewidth=1.0,
                                     edgecolor="#222222",
                                     facecolor="#ff7f00", alpha=0.9))
        ax.annotate("", xy=(0.85, 0.5), xytext=(0.5, 0.5),
                    arrowprops=dict(arrowstyle="->", lw=1.5,
                                    color="#222222"))
    elif name == "DBA":
        palette = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3"]
        for color, (x, y) in zip(palette,
                                  [(0.15, 0.15), (0.65, 0.15),
                                   (0.15, 0.65), (0.65, 0.65)]):
            ax.add_patch(patches.Rectangle((x, y), 0.20, 0.20,
                                            linewidth=0.0, facecolor=color,
                                            alpha=0.9))
    elif name == "Edge-case":
        triangle = np.array([[0.20, 0.20], [0.80, 0.20], [0.50, 0.78]])
        ax.add_patch(patches.Polygon(triangle, linewidth=1.0,
                                      edgecolor="#222222",
                                      facecolor="#ffd92f", alpha=0.9))
        ax.text(0.5, 0.10, "rare class", ha="center", fontsize=8,
                color="#666666")
    elif name == "ODA":
        ax.add_patch(patches.Rectangle((0.30, 0.30), 0.40, 0.40,
                                        linewidth=1.0, edgecolor="#222222",
                                        facecolor="#000000", hatch="xx",
                                        alpha=0.85))
        ax.text(0.5, 0.10, "delete obj.", ha="center", fontsize=8,
                color="#666666")


def main():
    fig = plt.figure(figsize=(14.0, 4.6))
    gs = fig.add_gridspec(2, 5, height_ratios=[0.7, 3.6], hspace=0.06,
                          wspace=0.06, top=0.94, bottom=0.04,
                          left=0.02, right=0.98)

    for j, case in enumerate(ATTACK_CASES):
        strip_ax = fig.add_subplot(gs[0, j])
        draw_trigger_strip(strip_ax, case["name"])
        img_ax = fig.add_subplot(gs[1, j])
        render_case(img_ax, case)

    out_pdf = OUT_DIR / "Fig9_attack_family.pdf"
    out_png = OUT_DIR / "Fig9_attack_family.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    print(f"Wrote {out_pdf}")
    print(f"Wrote {out_png}")


if __name__ == "__main__":
    main()
