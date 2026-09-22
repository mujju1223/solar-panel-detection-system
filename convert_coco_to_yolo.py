import json
from pathlib import Path
import shutil

BASE = Path("data/solar/datasets")

SPLITS = {
    "train": BASE / "train" / "train_coco_annotations.json",
    "val": BASE / "val" / "val_coco_annotations.json",
    "test": BASE / "test" / "test_coco_annotations.json",
}


def convert_split(split, json_path):
    print(f"\nConverting {split}...")

    with open(json_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images = {img["id"]: img for img in coco["images"]}

    # COCO category ID 1 = solar_panel
    category_map = {
        1: 0
    }

    annotations_by_image = {}

    for ann in coco["annotations"]:
        image_id = ann["image_id"]

        if ann["category_id"] not in category_map:
            continue

        annotations_by_image.setdefault(image_id, []).append(ann)

    image_dir = BASE / split / "images"
    label_dir = BASE / split / "labels"
    label_dir.mkdir(parents=True, exist_ok=True)

    converted = 0
    skipped = 0

    for image_id, img in images.items():

        image_name = Path(img["file_name"]).name
        image_path = image_dir / image_name

        if not image_path.exists():
            print(f"WARNING: Image missing: {image_path}")
            skipped += 1
            continue

        width = img["width"]
        height = img["height"]

        label_path = label_dir / f"{Path(image_name).stem}.txt"

        lines = []

        for ann in annotations_by_image.get(image_id, []):

            bbox = ann.get("bbox")

            if not bbox or len(bbox) != 4:
                continue

            x, y, w, h = bbox

            # Clip bounding box to image boundaries
            x = max(0, min(x, width))
            y = max(0, min(y, height))
            w = max(0, min(w, width - x))
            h = max(0, min(h, height - y))

            if w <= 0 or h <= 0:
                continue

            # COCO xywh -> YOLO normalized xywh
            x_center = (x + w / 2) / width
            y_center = (y + h / 2) / height
            w_norm = w / width
            h_norm = h / height

            lines.append(
                f"0 {x_center:.6f} {y_center:.6f} "
                f"{w_norm:.6f} {h_norm:.6f}"
            )

        # Write labels
        with open(label_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        converted += 1

    print(f"Images converted: {converted}")
    print(f"Images skipped: {skipped}")
    print(f"Labels directory: {label_dir}")


for split, json_path in SPLITS.items():

    if not json_path.exists():
        print(f"\nWARNING: {json_path} not found")
        continue

    convert_split(split, json_path)


# Create YOLO dataset YAML
yaml_path = BASE / "data.yaml"

yaml_content = """path: C:/Users/rajva/Documents/PROJECTS/MAJOR PROJECT/data/solar/datasets

train: train/images
val: val/images
test: test/images

names:
  0: solar_panel

nc: 1
"""

with open(yaml_path, "w", encoding="utf-8") as f:
    f.write(yaml_content)

print("\n========================================")
print("COCO TO YOLO CONVERSION COMPLETE")
print("========================================")
print(f"Dataset YAML: {yaml_path}")