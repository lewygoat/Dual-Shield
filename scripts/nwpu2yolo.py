import argparse
import os
import re

from PIL import Image

NWPU_CLASSES = [
    "airplane", "ship", "storagetank", "baseballdiamond", "tenniscourt",
    "basketballcourt", "groundtrackfield", "harbor", "bridge", "vehicle",
]

LINE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*(\d+)")


def convert_one(gt_path, img_path):
    try:
        w, h = Image.open(img_path).size
    except Exception:
        return None, 0
    if w <= 0 or h <= 0:
        return None, 0
    lines = []
    with open(gt_path) as f:
        text = f.read()
    for m in LINE.finditer(text):
        x1, y1, x2, y2, cls = (int(v) for v in m.groups())
        cid = cls - 1
        if cid < 0 or cid >= len(NWPU_CLASSES):
            continue
        xmin, xmax = min(x1, x2), max(x1, x2)
        ymin, ymax = min(y1, y2), max(y1, y2)
        cx = (xmin + xmax) / 2.0 / w
        cy = (ymin + ymax) / 2.0 / h
        bw = (xmax - xmin) / w
        bh = (ymax - ymin) / h
        lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines, len(lines)


def main():
    parser = argparse.ArgumentParser(description="NWPU VHR-10标注转YOLO格式")
    parser.add_argument("--root", required=True, help="NWPU VHR-10 dataset根目录")
    parser.add_argument("--out", default="labels", help="输出标注子目录名")
    args = parser.parse_args()

    gt_dir = os.path.join(args.root, "ground truth")
    img_dir = os.path.join(args.root, "positive image set")
    out_dir = os.path.join(args.root, args.out)
    if not os.path.isdir(gt_dir):
        raise SystemExit(f"标注目录不存在: {gt_dir}")
    os.makedirs(out_dir, exist_ok=True)

    total_files = 0
    total_boxes = 0
    empty_files = 0
    for fn in sorted(os.listdir(gt_dir)):
        if not fn.lower().endswith(".txt"):
            continue
        stem = os.path.splitext(fn)[0]
        img_path = os.path.join(img_dir, stem + ".jpg")
        if not os.path.exists(img_path):
            continue
        lines, n_box = convert_one(os.path.join(gt_dir, fn), img_path)
        if lines is None:
            continue
        with open(os.path.join(out_dir, stem + ".txt"), "w") as f:
            f.write("\n".join(lines))
        total_files += 1
        total_boxes += n_box
        if n_box == 0:
            empty_files += 1

    print(f"[nwpu2yolo] 转换文件={total_files} 目标框={total_boxes} 空标注={empty_files}")
    print(f"[nwpu2yolo] 输出目录: {out_dir}")
    print(f"[nwpu2yolo] 类别数={len(NWPU_CLASSES)}")


if __name__ == "__main__":
    main()
