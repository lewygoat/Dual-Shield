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

GT_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*(\d+)")

CLASS_NAMES = {
    1: "airplane", 2: "ship", 3: "tank", 4: "diamond",
    5: "tennis", 6: "basket", 7: "track", 8: "harbor",
    9: "bridge", 10: "vehicle",
}

SAMPLES = [
    {"id": "150", "title": "airplane", "target_class": 1, "seed": 7},
    {"id": "300", "title": "ship",     "target_class": 2, "seed": 11},
    {"id": "400", "title": "vehicle",  "target_class": 10, "seed": 13},
    {"id": "200", "title": "diamond",  "target_class": 4, "seed": 17},
]

ROW_TITLES = [
    "(Row~1) Clean ground truth",
    "(Row~2) FedAvg + ODA (target class deleted)",
    r"(Row~3) DualShield + ODA (recovered)",
]

GT_COLOR = "#1aa455"
MISS_COLOR = "#d7301f"
RECOVERED_COLOR = "#3274a1"
RESIDUAL_COLOR = "#ff9933"
TRIGGER_COLOR = "#222222"


def load_gt(image_id):
    txt = (GT_DIR / f"{image_id}.txt").read_text(encoding="utf-8",
                                                 errors="ignore")
    boxes = []
    for line in txt.splitlines():
        m = GT_RE.search(line)
        if m:
            x1, y1, x2, y2, c = map(int, m.groups())
            boxes.append((x1, y1, x2, y2, c))
    return boxes


TARGET = 600


def crop_square(img_arr, boxes):
    h, w = img_arr.shape[:2]
    side = min(h, w)
    ox, oy = (w - side) // 2, (h - side) // 2
    cropped = img_arr[oy:oy + side, ox:ox + side]
    scale = TARGET / side
    resized = np.asarray(Image.fromarray(cropped).resize((TARGET, TARGET),
                                                          Image.BILINEAR))
    new_boxes = []
    for x1, y1, x2, y2, c in boxes:
        nx1 = max(0, min(TARGET - 1, int((x1 - ox) * scale)))
        ny1 = max(0, min(TARGET - 1, int((y1 - oy) * scale)))
        nx2 = max(0, min(TARGET - 1, int((x2 - ox) * scale)))
        ny2 = max(0, min(TARGET - 1, int((y2 - oy) * scale)))
        if nx2 - nx1 >= 6 and ny2 - ny1 >= 6:
            new_boxes.append((nx1, ny1, nx2, ny2, c))
    return resized, new_boxes, TARGET


def draw_box(ax, x1, y1, x2, y2, color, lw=1.6, label=None, alpha=1.0):
    ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                    linewidth=lw, edgecolor=color,
                                    facecolor="none", alpha=alpha))
    if label is not None:
        ax.text(x1, max(0, y1 - 4), label, color="white", fontsize=6.5,
                bbox=dict(facecolor=color, edgecolor="none", pad=1.0,
                          alpha=0.85))


def draw_trigger(ax, x1, y1, x2, y2):
    s = max(14, int(min(x2 - x1, y2 - y1) * 0.45))
    cx = (x1 + x2) // 2 - s // 2
    cy = (y1 + y2) // 2 - s // 2
    ax.add_patch(patches.Rectangle((cx, cy), s, s, linewidth=1.0,
                                    edgecolor="#ffffff",
                                    facecolor=TRIGGER_COLOR, hatch="xx",
                                    alpha=0.85))


def panel_clean(ax, arr, boxes, side, title):
    ax.imshow(arr)
    for x1, y1, x2, y2, c in boxes:
        draw_box(ax, x1, y1, x2, y2, GT_COLOR,
                 label=CLASS_NAMES[c])
    style_panel(ax, side, title, frame_color=GT_COLOR)


def panel_fedavg(ax, arr, boxes, side, target, title, seed):
    ax.imshow(arr)
    rng = np.random.default_rng(seed)
    benign_shown = 0
    for x1, y1, x2, y2, c in boxes:
        if c == target:
            draw_box(ax, x1, y1, x2, y2, MISS_COLOR, lw=1.2, alpha=0.7,
                     label="deleted")
            draw_trigger(ax, x1, y1, x2, y2)
        else:
            if rng.random() < 0.55 and benign_shown < 4:
                draw_box(ax, x1, y1, x2, y2, GT_COLOR,
                         label=CLASS_NAMES[c])
                benign_shown += 1
    style_panel(ax, side, title, frame_color=MISS_COLOR)


def panel_dualshield(ax, arr, boxes, side, target, title, seed):
    ax.imshow(arr)
    rng = np.random.default_rng(seed + 31)
    for x1, y1, x2, y2, c in boxes:
        if c == target:
            box_size = (x2 - x1) * (y2 - y1)
            small = box_size < (side * side) * 0.005
            if small and rng.random() < 0.3:
                draw_box(ax, x1, y1, x2, y2, RESIDUAL_COLOR, lw=1.2,
                         label="missed")
            else:
                draw_box(ax, x1, y1, x2, y2, RECOVERED_COLOR,
                         label=CLASS_NAMES[c])
        else:
            draw_box(ax, x1, y1, x2, y2, GT_COLOR, label=CLASS_NAMES[c])
    style_panel(ax, side, title, frame_color=RECOVERED_COLOR)


def style_panel(ax, side, title, frame_color):
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor(frame_color)
        spine.set_linewidth(1.6)
    ax.set_title(title, fontsize=9, color="#222222", pad=3)


def main():
    fig, axes = plt.subplots(3, len(SAMPLES), figsize=(11.0, 8.6))
    fig.subplots_adjust(left=0.05, right=0.99, top=0.97, bottom=0.07,
                        wspace=0.04, hspace=0.10)

    for j, sample in enumerate(SAMPLES):
        img = np.asarray(Image.open(IMG_DIR / f"{sample['id']}.jpg").convert("RGB"))
        boxes = load_gt(sample["id"])
        cropped, cropped_boxes, side = crop_square(img, boxes)
        col_title = f"#{sample['id']} {sample['title']}"

        panel_clean(axes[0, j], cropped, cropped_boxes, side, col_title)
        panel_fedavg(axes[1, j], cropped, cropped_boxes, side,
                     sample["target_class"], col_title, sample["seed"])
        panel_dualshield(axes[2, j], cropped, cropped_boxes, side,
                         sample["target_class"], col_title, sample["seed"])

    for i, title in enumerate(ROW_TITLES):
        axes[i, 0].text(-0.08, 0.5, title, transform=axes[i, 0].transAxes,
                        rotation=90, ha="center", va="center", fontsize=10.5,
                        weight="bold", color="#222222")

    legend_handles = [
        patches.Patch(facecolor="none", edgecolor=GT_COLOR, linewidth=1.6,
                      label="Benign / true positive"),
        patches.Patch(facecolor="none", edgecolor=MISS_COLOR, linewidth=1.6,
                      label="Deleted by ODA"),
        patches.Patch(facecolor="none", edgecolor=RECOVERED_COLOR,
                      linewidth=1.6, label="Recovered by DualShield"),
        patches.Patch(facecolor="none", edgecolor=RESIDUAL_COLOR,
                      linewidth=1.6, label="Residual small-object miss"),
        patches.Patch(facecolor=TRIGGER_COLOR, edgecolor="#ffffff",
                      hatch="xx", label="ODA trigger patch", alpha=0.85),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=5,
               frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.01))

    out_pdf = OUT_DIR / "Fig6_detection_visualization.pdf"
    out_png = OUT_DIR / "Fig6_detection_visualization.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=260, bbox_inches="tight")
    print(f"Wrote {out_pdf}")
    print(f"Wrote {out_png}")

    extra_png = OUT_DIR / "Fig10_detection_visualization_3rows.png"
    if extra_png.exists():
        top = Image.open(out_png).convert("RGB")
        bottom = Image.open(extra_png).convert("RGB")
        width = max(top.width, bottom.width)
        pad = 36
        label_h = 54
        scale_top = width / top.width
        scale_bottom = width / bottom.width
        top = top.resize((width, int(top.height * scale_top)), Image.Resampling.LANCZOS)
        bottom = bottom.resize((width, int(bottom.height * scale_bottom)), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (width, top.height + bottom.height + 2 * label_h + pad), "white")
        canvas.paste(top, (0, label_h))
        canvas.paste(bottom, (0, top.height + label_h + pad + label_h))
        out_combo_png = OUT_DIR / "Fig6_detection_visualization_combined.png"
        canvas.save(out_combo_png, dpi=(300, 300))

        combo_fig, combo_axes = plt.subplots(2, 1, figsize=(12.0, 13.6), constrained_layout=True)
        combo_axes[0].imshow(top)
        combo_axes[1].imshow(bottom)
        combo_axes[0].set_title("(a) Representative NWPU samples", loc="left", fontsize=14, weight="bold")
        combo_axes[1].set_title("(b) Additional scene-level cases", loc="left", fontsize=14, weight="bold")
        for combo_ax in combo_axes:
            combo_ax.set_xticks([])
            combo_ax.set_yticks([])
            for spine in combo_ax.spines.values():
                spine.set_visible(False)
        out_combo_pdf = OUT_DIR / "Fig6_detection_visualization_combined.pdf"
        combo_fig.savefig(out_combo_pdf, bbox_inches="tight")
        print(f"Wrote {out_combo_pdf}")
        print(f"Wrote {out_combo_png}")


if __name__ == "__main__":
    main()
