import argparse
import os
import xml.etree.ElementTree as ET

DIOR_CLASSES = [
    "airplane", "airport", "baseballfield", "basketballcourt", "bridge",
    "chimney", "dam", "Expressway-Service-area", "Expressway-toll-station",
    "golffield", "groundtrackfield", "harbor", "overpass", "ship", "stadium",
    "storagetank", "tenniscourt", "trainstation", "vehicle", "windmill",
]


def _build_index(classes):
    index = {}
    for i, name in enumerate(classes):
        index[name] = i
        index[name.lower()] = i
    return index


def convert_one(xml_path, class_index):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find("size")
    w = float(size.find("width").text)
    h = float(size.find("height").text)
    if w <= 0 or h <= 0:
        return None, 0, 0
    lines = []
    skipped = 0
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        cid = class_index.get(name)
        if cid is None:
            cid = class_index.get(name.lower())
        if cid is None:
            skipped += 1
            continue
        box = obj.find("bndbox")
        xmin = float(box.find("xmin").text)
        ymin = float(box.find("ymin").text)
        xmax = float(box.find("xmax").text)
        ymax = float(box.find("ymax").text)
        cx = (xmin + xmax) / 2.0 / w
        cy = (ymin + ymax) / 2.0 / h
        bw = (xmax - xmin) / w
        bh = (ymax - ymin) / h
        cx = min(max(cx, 0.0), 1.0)
        cy = min(max(cy, 0.0), 1.0)
        bw = min(max(bw, 0.0), 1.0)
        bh = min(max(bh, 0.0), 1.0)
        lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines, len(lines), skipped


def main():
    parser = argparse.ArgumentParser(description="DIOR VOC标注转YOLO格式")
    parser.add_argument("--dior", required=True, help="DIOR根目录")
    parser.add_argument("--ann", default="Annotations", help="标注子目录名")
    parser.add_argument("--out", default="labels", help="输出子目录名")
    args = parser.parse_args()

    ann_dir = os.path.join(args.dior, args.ann)
    out_dir = os.path.join(args.dior, args.out)
    if not os.path.isdir(ann_dir):
        raise SystemExit(f"标注目录不存在: {ann_dir}")
    os.makedirs(out_dir, exist_ok=True)

    class_index = _build_index(DIOR_CLASSES)
    total_files = 0
    total_boxes = 0
    total_skipped = 0
    empty_files = 0
    for fn in sorted(os.listdir(ann_dir)):
        if not fn.lower().endswith(".xml"):
            continue
        lines, n_box, n_skip = convert_one(os.path.join(ann_dir, fn), class_index)
        if lines is None:
            continue
        stem = os.path.splitext(fn)[0]
        with open(os.path.join(out_dir, stem + ".txt"), "w") as f:
            f.write("\n".join(lines))
        total_files += 1
        total_boxes += n_box
        total_skipped += n_skip
        if n_box == 0:
            empty_files += 1

    print(f"[voc2yolo] 转换文件={total_files} 目标框={total_boxes} "
          f"空标注文件={empty_files} 未识别类别框={total_skipped}")
    print(f"[voc2yolo] 输出目录: {out_dir}")
    print(f"[voc2yolo] 类别数={len(DIOR_CLASSES)}")


if __name__ == "__main__":
    main()
