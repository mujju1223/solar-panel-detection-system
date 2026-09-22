# ==============================================================================
# YOLO to COCO Polygon Conversion using Segment Anything (SAM)
# Supports train/val/test folder structures.
# ==============================================================================
import os
import cv2
import json
import torch
import numpy as np
from tqdm import tqdm
from segment_anything import sam_model_registry, SamPredictor

def process_split(split, input_base_dir, output_base_dir, predictor):
    images_dir = os.path.join(input_base_dir, split, "images")
    labels_dir = os.path.join(input_base_dir, split, "labels")
    output_json = os.path.join(output_base_dir, f"{split}_coco_annotations.json")
    
    if os.path.exists(output_json):
        print(f"\nSkipping '{split}' split - {output_json} already exists! (It was completed earlier)")
        return
        
    if not os.path.exists(images_dir):
        print(f"Skipping {split} - folder not found: {images_dir}")
        return

    print(f"\nProcessing '{split}' split ({len(os.listdir(images_dir))} images found)...")

    coco_data = {
        "info": {"description": f"Auto-Generated SAM Polygons for {split}"},
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "solar_panel", "supercategory": "object"}]
    }

    image_id_counter = 1
    annotation_id_counter = 1

    image_files = [f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
    
    for img_name in tqdm(image_files):
        img_path = os.path.join(images_dir, img_name)
        txt_name = os.path.splitext(img_name)[0] + ".txt"
        txt_path = os.path.join(labels_dir, txt_name)

        image = cv2.imread(img_path)
        if image is None: continue
            
        img_height, img_width = image.shape[:2]
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        coco_data["images"].append({
            "id": image_id_counter,
            "file_name": img_name,
            "width": img_width,
            "height": img_height
        })

        if os.path.exists(txt_path):
            with open(txt_path, "r") as f:
                lines = f.readlines()

            if lines:
                predictor.set_image(image_rgb)
                boxes_xyxy = []
                
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        cx, cy, w, h = map(float, parts[1:5])
                        
                        abs_w, abs_h = w * img_width, h * img_height
                        x1 = (cx * img_width) - (abs_w / 2)
                        y1 = (cy * img_height) - (abs_h / 2)
                        x2, y2 = x1 + abs_w, y1 + abs_h
                        boxes_xyxy.append([x1, y1, x2, y2])
                
                if boxes_xyxy:
                    input_boxes = torch.tensor(boxes_xyxy, device=predictor.device)
                    transformed_boxes = predictor.transform.apply_boxes_torch(input_boxes, image_rgb.shape[:2])
                    
                    masks, _, _ = predictor.predict_torch(
                        point_coords=None, point_labels=None,
                        boxes=transformed_boxes, multimask_output=False,
                    )
                    
                    for i, mask in enumerate(masks):
                        mask_np = mask[0].cpu().numpy().astype(np.uint8)
                        contours, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        
                        for contour in contours:
                            if len(contour) >= 3:
                                contour = contour.flatten().tolist()
                                px, py = contour[0::2], contour[1::2]
                                x, y, w, h = min(px), min(py), max(px)-min(px), max(py)-min(py)
                                
                                coco_data["annotations"].append({
                                    "id": annotation_id_counter,
                                    "image_id": image_id_counter,
                                    "category_id": 1,
                                    "segmentation": [contour],
                                    "area": float(w * h),
                                    "bbox": [x, y, w, h],
                                    "iscrowd": 0
                                })
                                annotation_id_counter += 1
        image_id_counter += 1

    with open(output_json, "w") as f:
        json.dump(coco_data, f)
    print(f"Saved {split} annotations to {output_json}")
    
    # Debug: Print the contents of the output directory
    print(f"\nContents of {output_base_dir}:")
    for item in os.listdir(output_base_dir):
        print(f"  - {item}")

def main():
    # ---- CONFIGURE PATHS ----
    # Set to your Kaggle Input Path:
    INPUT_DATASET_DIR = "/kaggle/input/datasets/tarsvdn/solar-panel-rooftop-yolov8/datasets"
    OUTPUT_DIR = "/kaggle/working"
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Initializing SAM on {device}...")
    
    # Make sure sam_vit_h_4b8939.pth is downloaded in the same directory!
    if not os.path.exists("sam_vit_h_4b8939.pth"):
        print("Model weights not found! Please download them using:")
        print("wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth")
        print("Or if on windows, use your browser to download the file into this folder before running.")
        return

    sam = sam_model_registry["vit_h"](checkpoint="sam_vit_h_4b8939.pth")
    sam.to(device=device)
    predictor = SamPredictor(sam)

    splits = ["train", "val", "test"]
    for split in splits:
        process_split(split, INPUT_DATASET_DIR, OUTPUT_DIR, predictor)

if __name__ == "__main__":
    main()
