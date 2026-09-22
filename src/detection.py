"""
YOLOv8 Solar Panel Detection.

Uses the trained YOLOv8 model:
models/yolov8_solar/weights/best.pt
"""

from pathlib import Path
from typing import Dict, List, Union

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO


class SolarPanelDetector:
    """YOLOv8 based solar panel detector."""

    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        confidence_threshold: float = 0.5,
        num_classes: int = 1,
        iou_threshold: float = 0.45,
    ):
        self.model_path = str(model_path)
        self.confidence_threshold = confidence_threshold
        self.num_classes = num_classes
        self.iou_threshold = iou_threshold

        # Select device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # Check model
        if not Path(self.model_path).exists():
            raise FileNotFoundError(
                f"YOLOv8 model not found: {self.model_path}"
            )

        print(f"Loading YOLOv8 model: {self.model_path}")
        print(f"Using device: {self.device}")

        self.model = YOLO(self.model_path)

        print("YOLOv8 model loaded successfully.")

    def detect(
        self,
        image: Union[str, Path, np.ndarray, Image.Image]
    ) -> Dict:
        """Run YOLOv8 detection on one image."""

        # ---------------------------------------------------------
        # Load image
        # ---------------------------------------------------------
        if isinstance(image, (str, Path)):
            image_path = str(image)

            img = cv2.imread(image_path)

            if img is None:
                raise ValueError(f"Could not load image: {image_path}")

            height, width = img.shape[:2]

        elif isinstance(image, np.ndarray):

            if image.ndim == 2:
                height, width = image.shape
            else:
                height, width = image.shape[:2]

            img = image

        elif isinstance(image, Image.Image):

            width, height = image.size

            img = np.array(image)

            if img.ndim == 3:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        else:
            raise TypeError(
                "image must be a file path, numpy array, or PIL Image"
            )

        # ---------------------------------------------------------
        # Run YOLOv8
        # ---------------------------------------------------------
        results = self.model.predict(
            source=img,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False
        )

        result = results[0]

        boxes = []
        confidences = []
        class_names = []
        masks = []

        # ---------------------------------------------------------
        # Extract detections
        # ---------------------------------------------------------
        if result.boxes is not None and len(result.boxes) > 0:

            boxes_xyxy = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)

            for box, score, class_id in zip(
                boxes_xyxy,
                scores,
                class_ids
            ):

                boxes.append(box.tolist())
                confidences.append(float(score))

                # Get class name
                if hasattr(self.model, "names"):
                    name = self.model.names.get(
                        int(class_id),
                        "solar_panel"
                    )
                else:
                    name = "solar_panel"

                class_names.append(name)

        # ---------------------------------------------------------
        # Extract segmentation masks if model provides them
        # ---------------------------------------------------------
        if result.masks is not None:

            mask_data = result.masks.data.cpu().numpy()

            for mask in mask_data:
                masks.append(mask.astype(bool))

        # ---------------------------------------------------------
        # Detection summary
        # ---------------------------------------------------------
        has_solar = len(boxes) > 0

        max_confidence = (
            float(max(confidences))
            if confidences
            else 0.0
        )

        return {
            "boxes": boxes,
            "confidences": confidences,
            "class_names": class_names,
            "masks": masks,
            "has_solar": has_solar,
            "max_confidence": max_confidence,
            "panel_count": len(boxes),
            "image_shape": (height, width),
        }

    def batch_detect(
        self,
        image_paths: List[Union[str, Path]]
    ) -> List[Dict]:
        """Run detection on multiple images."""

        results = []

        for image_path in image_paths:

            try:

                result = self.detect(image_path)

                result["image_path"] = str(image_path)

                results.append(result)

            except Exception as e:

                results.append({
                    "image_path": str(image_path),
                    "error": str(e),
                    "has_solar": False,
                    "max_confidence": 0.0,
                    "panel_count": 0,
                    "boxes": [],
                    "confidences": [],
                    "masks": [],
                    "class_names": []
                })

        return results

    def get_model_info(self) -> Dict:
        """Return model information."""

        return {
            "model_type": "YOLOv8",
            "model_path": self.model_path,
            "confidence_threshold": self.confidence_threshold,
            "iou_threshold": self.iou_threshold,
            "device": self.device,
            "num_classes": self.num_classes,
        }


class ModelTrainer:
    """
    Compatibility class.

    Training is handled separately. The application only needs
    SolarPanelDetector for inference.
    """

    def __init__(self, *args, **kwargs):
        pass

    def train(self, *args, **kwargs):
        print(
            "ModelTrainer is disabled for the web application. "
            "Use the existing trained YOLOv8 model."
        )