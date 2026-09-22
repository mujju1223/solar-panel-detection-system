"""
Data Collection Pipeline for Solar Panel Detection
===================================================
Collects satellite imagery from Indian rooftops and merges with existing datasets.

Three modes:
  1. Fetch ESRI tiles for known coordinates (free, no API key)
  2. Pseudo-label using existing best.pt model (auto-annotation)
  3. Merge multiple YOLO datasets into one unified training set

Usage (CLI):
    python src/data_collection.py fetch   --coords data/indian_solar_coords.csv
    python src/data_collection.py label   --images data/collected/images
    python src/data_collection.py merge   --datasets data/solar/merged_solar_dataset data/collected
    python src/data_collection.py all     --coords data/indian_solar_coords.csv
"""

import os
import sys
import math
import time
import shutil
import random
import logging
import argparse
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import requests
import numpy as np
import pandas as pd
from PIL import Image
import cv2
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ESRI_TILE_URL = (
    "https://services.arcgisonline.com/ArcGIS/rest/services/"
    "World_Imagery/MapServer/tile/{zoom}/{tile_y}/{tile_x}"
)
TILE_SIZE = 256          # ESRI native tile size (px)
TARGET_SIZE = 640        # YOLOv8 training image size
DEFAULT_ZOOM = 19        # Matches inference zoom for best resolution match


# ---------------------------------------------------------------------------
# 1. Satellite Image Fetcher (ESRI — free, no API key)
# ---------------------------------------------------------------------------

class ESRITileFetcher:
    """Fetches ESRI World Imagery tiles at specified coordinates. 100% free."""

    def __init__(self, zoom: int = DEFAULT_ZOOM, img_size: int = TARGET_SIZE,
                 cache_dir: Optional[str] = None, delay: float = 0.3):
        self.zoom = zoom
        self.img_size = img_size
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.delay = delay  # seconds between requests (be polite)
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "SolarPanelDetection-DataCollection/1.0"})

    def _lat_lon_to_tile(self, lat: float, lon: float) -> Tuple[int, int]:
        n = 2.0 ** self.zoom
        tile_x = int((lon + 180.0) / 360.0 * n)
        lat_rad = math.radians(lat)
        tile_y = int(
            (1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi)
            / 2.0 * n
        )
        return tile_x, tile_y

    def _cache_path(self, lat: float, lon: float) -> Path:
        return self.cache_dir / f"esri_z{self.zoom}_{lat:.6f}_{lon:.6f}.jpg"

    def fetch(self, lat: float, lon: float) -> Optional[np.ndarray]:
        """Fetch and return a satellite tile as a numpy RGB array."""
        if self.cache_dir:
            cp = self._cache_path(lat, lon)
            if cp.exists():
                return np.array(Image.open(cp).convert("RGB"))

        tile_x, tile_y = self._lat_lon_to_tile(lat, lon)
        url = ESRI_TILE_URL.format(zoom=self.zoom, tile_y=tile_y, tile_x=tile_x)

        try:
            time.sleep(self.delay)
            resp = self.session.get(url, timeout=15)
            resp.raise_for_status()
            img = Image.open(__import__("io").BytesIO(resp.content)).convert("RGB")
            img = img.resize((self.img_size, self.img_size), Image.Resampling.LANCZOS)
            arr = np.array(img)

            if self.cache_dir:
                Image.fromarray(arr).save(self._cache_path(lat, lon), quality=95)

            return arr

        except Exception as e:
            logger.warning(f"Failed to fetch tile for ({lat}, {lon}): {e}")
            return None


# ---------------------------------------------------------------------------
# 2. Dataset Fetcher  —  Fetch + Save images to YOLO folder structure
# ---------------------------------------------------------------------------

class DatasetFetcher:
    """
    Fetches satellite tiles for a list of coordinates and saves them in
    YOLO folder structure (images/train, images/val).

    Coordinates CSV format:
        lat, lon, site_id (optional), has_solar (optional: 1/0/unknown)
    """

    def __init__(self, output_dir: str = "data/collected",
                 zoom: int = DEFAULT_ZOOM,
                 img_size: int = TARGET_SIZE,
                 val_split: float = 0.15):
        self.output_dir = Path(output_dir)
        self.val_split = val_split
        self.fetcher = ESRITileFetcher(
            zoom=zoom, img_size=img_size,
            cache_dir=str(self.output_dir / "cache")
        )
        for split in ("train", "val"):
            (self.output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (self.output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    def load_coords(self, csv_path: str) -> pd.DataFrame:
        df = pd.read_csv(csv_path)
        # Normalize column names
        df.columns = [c.strip().lower() for c in df.columns]
        required = {"lat", "lon"}
        if not required.issubset(df.columns):
            raise ValueError(f"CSV must have columns: {required}. Got: {list(df.columns)}")
        if "site_id" not in df.columns:
            df["site_id"] = [f"IND_{i:04d}" for i in range(len(df))]
        if "has_solar" not in df.columns:
            df["has_solar"] = "unknown"
        df = df.dropna(subset=["lat", "lon"])
        df = df[(df["lat"].between(-90, 90)) & (df["lon"].between(-180, 180))]
        return df.reset_index(drop=True)

    def fetch_all(self, csv_path: str) -> Dict:
        df = self.load_coords(csv_path)
        logger.info(f"Fetching {len(df)} satellite tiles...")

        success, failed = 0, 0
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Fetching tiles"):
            lat, lon = float(row["lat"]), float(row["lon"])
            site_id = str(row["site_id"])

            img_arr = self.fetcher.fetch(lat, lon)
            if img_arr is None:
                failed += 1
                continue

            # Determine train/val split
            split = "val" if random.random() < self.val_split else "train"
            img_path = self.output_dir / "images" / split / f"{site_id}.jpg"
            Image.fromarray(img_arr).save(img_path, quality=95)

            # Create empty label file (to be filled by pseudo-labeler or manual annotation)
            label_path = self.output_dir / "labels" / split / f"{site_id}.txt"
            if not label_path.exists():
                label_path.touch()

            success += 1

        logger.info(f"Done. Success: {success}, Failed: {failed}")
        return {"success": success, "failed": failed, "total": len(df)}


# ---------------------------------------------------------------------------
# 3. Pseudo-Labeler  —  Auto-annotate using existing best.pt
# ---------------------------------------------------------------------------

class PseudoLabeler:
    """
    Uses your trained best.pt model to auto-generate YOLO-format labels
    for unlabeled collected images.

    Then you can:
      - Accept all labels (full automation)
      - Review in Roboflow/LabelImg and correct mistakes (semi-auto, recommended)
    """

    def __init__(self, model_path: str = "models/yolov8_solar/weights/best.pt",
                 confidence_threshold: float = 0.35,
                 iou_threshold: float = 0.45):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.conf = confidence_threshold
        self.iou = iou_threshold
        logger.info(f"Loaded model from {model_path} for pseudo-labeling (conf={confidence_threshold})")

    def label_image(self, image_path: Path) -> List[str]:
        """
        Run inference and return YOLO-format label lines:
        class_id cx cy w h
        """
        results = self.model(
            str(image_path),
            conf=self.conf,
            iou=self.iou,
            verbose=False
        )
        lines = []
        for result in results:
            if result.boxes is None:
                continue
            img_h, img_w = result.orig_shape[:2]
            for box in result.boxes:
                cls = int(box.cls[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                # Convert to YOLO normalized format
                cx = ((x1 + x2) / 2) / img_w
                cy = ((y1 + y2) / 2) / img_h
                w  = (x2 - x1) / img_w
                h  = (y2 - y1) / img_h
                lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        return lines

    def label_directory(self, images_dir: str, labels_dir: Optional[str] = None,
                        overwrite: bool = False) -> Dict:
        images_dir = Path(images_dir)
        if labels_dir is None:
            # Infer: images/train → labels/train
            labels_dir = Path(str(images_dir).replace("images", "labels"))
        else:
            labels_dir = Path(labels_dir)
        labels_dir.mkdir(parents=True, exist_ok=True)

        image_files = list(images_dir.glob("*.jpg")) + \
                      list(images_dir.glob("*.jpeg")) + \
                      list(images_dir.glob("*.png"))

        labeled, skipped, empty = 0, 0, 0
        for img_path in tqdm(image_files, desc=f"Pseudo-labeling {images_dir.name}"):
            label_path = labels_dir / (img_path.stem + ".txt")
            if label_path.exists() and not overwrite:
                # Skip if already has manual labels (non-empty file)
                if label_path.stat().st_size > 0:
                    skipped += 1
                    continue

            lines = self.label_image(img_path)
            label_path.write_text("\n".join(lines))

            if lines:
                labeled += 1
            else:
                empty += 1  # No detection — image saved with empty label (negative sample)

        logger.info(
            f"Pseudo-labeling done: {labeled} with detections, "
            f"{empty} negatives (no panel), {skipped} skipped (already labeled)"
        )
        return {"labeled": labeled, "empty_negatives": empty, "skipped": skipped}

    def label_collected_dataset(self, collected_dir: str = "data/collected",
                                overwrite: bool = False) -> None:
        """Label both train and val splits of a collected dataset."""
        collected_dir = Path(collected_dir)
        for split in ("train", "val"):
            img_dir = collected_dir / "images" / split
            if img_dir.exists():
                self.label_directory(str(img_dir), overwrite=overwrite)


# ---------------------------------------------------------------------------
# 4. Dataset Merger  —  Combine multiple YOLO datasets into one
# ---------------------------------------------------------------------------

class DatasetMerger:
    """
    Merges multiple YOLO-format datasets into a unified training set.

    Each source dataset must follow:
        <dataset>/
            images/train/  images/val/
            labels/train/  labels/val/

    Output:
        <output>/
            images/train/  images/val/
            labels/train/  labels/val/
            data.yaml
    """

    def __init__(self, output_dir: str = "data/solar/merged_solar_dataset"):
        self.output_dir = Path(output_dir)
        for split in ("train", "val"):
            (self.output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (self.output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    def _resolve_splits(self, dataset_dir: Path) -> Dict[str, Tuple[Path, Path]]:
        """
        Tries to find images/labels directories for train and val.
        Handles both:
          dataset/images/train  &  dataset/images/valid (or val)
          dataset/train/images  &  dataset/valid/images
        """
        splits = {}
        candidates = {
            "train": ["images/train", "train/images", "images/training"],
            "val":   ["images/val", "images/valid", "val/images", "valid/images"],
        }
        for split_name, paths in candidates.items():
            for p in paths:
                img_dir = dataset_dir / p
                if img_dir.exists():
                    lbl_dir = Path(str(img_dir).replace("images", "labels"))
                    if not lbl_dir.exists():
                        lbl_dir.mkdir(parents=True, exist_ok=True)
                    splits[split_name] = (img_dir, lbl_dir)
                    break
        return splits

    def merge(self, dataset_dirs: List[str], prefix_with_source: bool = True) -> Dict:
        """
        Merge all source datasets into self.output_dir.

        Args:
            dataset_dirs: List of dataset root paths
            prefix_with_source: If True, prefixes filenames with source name
                                  to avoid collisions (recommended)
        """
        counts = {"train": 0, "val": 0, "skipped": 0}

        for ds_path in dataset_dirs:
            ds_dir = Path(ds_path)
            if not ds_dir.exists():
                logger.warning(f"Dataset not found, skipping: {ds_dir}")
                continue

            source_name = ds_dir.name.replace(" ", "_")
            splits = self._resolve_splits(ds_dir)

            if not splits:
                logger.warning(f"No images/train or images/val found in: {ds_dir}")
                continue

            logger.info(f"Merging: {ds_dir.name} — splits found: {list(splits.keys())}")

            for split_name, (img_dir, lbl_dir) in splits.items():
                img_files = (
                    list(img_dir.glob("*.jpg")) +
                    list(img_dir.glob("*.jpeg")) +
                    list(img_dir.glob("*.png"))
                )
                for img_src in tqdm(img_files, desc=f"  {source_name}/{split_name}"):
                    prefix = f"{source_name}_" if prefix_with_source else ""
                    new_stem = prefix + img_src.stem
                    # Deduplicate if name clash
                    dst_img = self.output_dir / "images" / split_name / (new_stem + img_src.suffix)
                    if dst_img.exists():
                        new_stem += f"_{random.randint(1000, 9999)}"
                        dst_img = self.output_dir / "images" / split_name / (new_stem + img_src.suffix)

                    shutil.copy2(img_src, dst_img)

                    # Copy label if it exists
                    lbl_src = lbl_dir / (img_src.stem + ".txt")
                    dst_lbl = self.output_dir / "labels" / split_name / (new_stem + ".txt")
                    if lbl_src.exists():
                        shutil.copy2(lbl_src, dst_lbl)
                    else:
                        dst_lbl.touch()  # Create empty label (negative sample)

                    counts[split_name] += 1

        self._write_data_yaml()
        logger.info(
            f"Merge complete. Train: {counts['train']}, Val: {counts['val']} images"
        )
        return counts

    def _write_data_yaml(self) -> None:
        """Write/overwrite data.yaml for the merged dataset."""
        import yaml
        output_dir_abs = str(self.output_dir.resolve()).replace("\\", "/")
        data = {
            "path": output_dir_abs,
            "train": "images/train",
            "val": "images/val",
            "nc": 1,
            "names": {0: "solar_panel"},
        }
        yaml_path = self.output_dir / "data.yaml"
        with open(yaml_path, "w") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)
        logger.info(f"Written: {yaml_path}")

    def print_stats(self) -> None:
        """Print image counts in each split."""
        for split in ("train", "val"):
            img_dir = self.output_dir / "images" / split
            if img_dir.exists():
                n = len(list(img_dir.glob("*.jpg")) +
                        list(img_dir.glob("*.jpeg")) +
                        list(img_dir.glob("*.png")))
                logger.info(f"  {split}: {n} images")


# ---------------------------------------------------------------------------
# 5. Roboflow Dataset Downloader  —  Download public datasets
# ---------------------------------------------------------------------------

class RoboflowDownloader:
    """
    Downloads public solar panel datasets from Roboflow Universe.
    Requires a free Roboflow API key (sign up at roboflow.com).

    Top recommended datasets for solar panel detection:
      - "solar-panels-detection"  (workspace: solar-panel-detection-9vupp)
      - "solar-panel-detection-3"
      - "rooftop-solar-panels"
    """

    RECOMMENDED_DATASETS = [
        {
            "workspace": "solar-panel-detection-9vupp",
            "project":   "solar-panels-detection",
            "version":   4,
            "description": "5,000+ satellite images, YOLO format"
        },
        {
            "workspace": "solar-panels-zlhwm",
            "project":   "solar-panel-detection-3",
            "version":   1,
            "description": "Mix of aerial + satellite, diverse locations"
        },
        {
            "workspace": "thesisproject-zevid",
            "project":   "rooftop-solar-panels",
            "version":   1,
            "description": "European + Asian residential rooftops"
        },
    ]

    def __init__(self, api_key: str, download_dir: str = "data/roboflow_downloads"):
        self.api_key = api_key
        self.download_dir = Path(download_dir)
        self.download_dir.mkdir(parents=True, exist_ok=True)

    def download(self, workspace: str, project: str, version: int,
                 format: str = "yolov8") -> Optional[str]:
        """Download a single Roboflow dataset."""
        try:
            from roboflow import Roboflow
        except ImportError:
            logger.error(
                "roboflow package not installed. Run: pip install roboflow"
            )
            return None

        try:
            rf = Roboflow(api_key=self.api_key)
            proj = rf.workspace(workspace).project(project)
            ds = proj.version(version).download(
                format, location=str(self.download_dir / f"{project}-v{version}")
            )
            logger.info(f"Downloaded: {project} v{version} → {ds.location}")
            return ds.location
        except Exception as e:
            logger.error(f"Failed to download {project}: {e}")
            return None

    def download_all_recommended(self) -> List[str]:
        """Download all recommended datasets."""
        downloaded = []
        for ds in self.RECOMMENDED_DATASETS:
            logger.info(f"Downloading: {ds['project']} ({ds['description']})")
            loc = self.download(ds["workspace"], ds["project"], ds["version"])
            if loc:
                downloaded.append(loc)
        return downloaded

    def print_recommended(self) -> None:
        print("\nRecommended Roboflow datasets for solar panel detection:")
        print("-" * 60)
        for i, ds in enumerate(self.RECOMMENDED_DATASETS, 1):
            print(f"{i}. {ds['project']}")
            print(f"   Workspace : {ds['workspace']}")
            print(f"   Version   : {ds['version']}")
            print(f"   Note      : {ds['description']}")
            print()


# ---------------------------------------------------------------------------
# 6. Full Pipeline  —  fetch + label + merge in one call
# ---------------------------------------------------------------------------

def run_full_pipeline(
    coords_csv: str,
    model_path: str = "models/yolov8_solar/weights/best.pt",
    collected_dir: str = "data/collected",
    existing_datasets: Optional[List[str]] = None,
    merged_output_dir: str = "data/solar/merged_solar_dataset",
    zoom: int = DEFAULT_ZOOM,
    pseudo_label_conf: float = 0.35,
    overwrite_labels: bool = False,
) -> None:
    """
    End-to-end data collection and preparation:
      1. Fetch satellite tiles for coordinates CSV
      2. Pseudo-label with existing model
      3. Merge with existing datasets
    """
    print("\n" + "=" * 60)
    print("  SOLAR PANEL DATA COLLECTION PIPELINE")
    print("=" * 60)

    # Step 1: Fetch tiles
    print("\n[Step 1/3] Fetching satellite tiles...")
    fetcher = DatasetFetcher(output_dir=collected_dir, zoom=zoom)
    stats = fetcher.fetch_all(coords_csv)
    print(f"  Fetched: {stats['success']} tiles, Failed: {stats['failed']}")

    # Step 2: Pseudo-label
    print("\n[Step 2/3] Pseudo-labeling with existing model...")
    if Path(model_path).exists():
        labeler = PseudoLabeler(
            model_path=model_path,
            confidence_threshold=pseudo_label_conf
        )
        labeler.label_collected_dataset(
            collected_dir=collected_dir,
            overwrite=overwrite_labels
        )
    else:
        logger.warning(f"Model not found at {model_path} — skipping pseudo-labeling.")
        logger.warning("Images saved without labels. Use LabelImg/Roboflow to annotate.")

    # Step 3: Merge datasets
    print("\n[Step 3/3] Merging datasets...")
    datasets_to_merge = [collected_dir]
    if existing_datasets:
        datasets_to_merge.extend(existing_datasets)

    merger = DatasetMerger(output_dir=merged_output_dir)
    merge_stats = merger.merge(datasets_to_merge)
    merger.print_stats()

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print(f"  Merged dataset → {merged_output_dir}")
    print(f"  Train: {merge_stats['train']} | Val: {merge_stats['val']} images")
    print("=" * 60)
    print()
    print("Next steps:")
    print("  1. Review pseudo-labels in LabelImg or Roboflow Annotate")
    print("  2. Correct any wrong/missing boxes")
    print("  3. Retrain: python cli.py train-model --data", merged_output_dir + "/data.yaml")
    print()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Solar Panel Data Collection Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    subparsers = parser.add_subparsers(dest="command")

    # fetch
    p_fetch = subparsers.add_parser("fetch", help="Fetch satellite tiles for coordinates CSV")
    p_fetch.add_argument("--coords", required=True, help="Path to coordinates CSV file")
    p_fetch.add_argument("--output", default="data/collected", help="Output directory")
    p_fetch.add_argument("--zoom", type=int, default=DEFAULT_ZOOM)
    p_fetch.add_argument("--size", type=int, default=TARGET_SIZE)

    # label
    p_label = subparsers.add_parser("label", help="Pseudo-label images using best.pt")
    p_label.add_argument("--images", required=True, help="Directory of images to label")
    p_label.add_argument("--model", default="models/yolov8_solar/weights/best.pt")
    p_label.add_argument("--conf", type=float, default=0.35)
    p_label.add_argument("--overwrite", action="store_true")

    # merge
    p_merge = subparsers.add_parser("merge", help="Merge multiple YOLO datasets")
    p_merge.add_argument("--datasets", nargs="+", required=True,
                         help="Space-separated list of dataset directories to merge")
    p_merge.add_argument("--output", default="data/solar/merged_solar_dataset")

    # all (full pipeline)
    p_all = subparsers.add_parser("all", help="Run full pipeline: fetch + label + merge")
    p_all.add_argument("--coords", required=True, help="Path to coordinates CSV file")
    p_all.add_argument("--model", default="models/yolov8_solar/weights/best.pt")
    p_all.add_argument("--existing-datasets", nargs="*",
                       help="Existing datasets to merge alongside collected data")
    p_all.add_argument("--output", default="data/solar/merged_solar_dataset")
    p_all.add_argument("--zoom", type=int, default=DEFAULT_ZOOM)
    p_all.add_argument("--conf", type=float, default=0.35)
    p_all.add_argument("--overwrite", action="store_true", help="Overwrite existing labels")

    # roboflow
    p_rf = subparsers.add_parser("roboflow", help="Download datasets from Roboflow Universe")
    p_rf.add_argument("--api-key", help="Roboflow API key (or set ROBOFLOW_API_KEY env var)")
    p_rf.add_argument("--list", action="store_true", help="List recommended datasets")

    args = parser.parse_args()

    if args.command == "fetch":
        fetcher = DatasetFetcher(output_dir=args.output, zoom=args.zoom, img_size=args.size)
        fetcher.fetch_all(args.coords)

    elif args.command == "label":
        labeler = PseudoLabeler(model_path=args.model, confidence_threshold=args.conf)
        labeler.label_directory(args.images, overwrite=args.overwrite)

    elif args.command == "merge":
        merger = DatasetMerger(output_dir=args.output)
        merger.merge(args.datasets)
        merger.print_stats()

    elif args.command == "all":
        run_full_pipeline(
            coords_csv=args.coords,
            model_path=args.model,
            existing_datasets=args.existing_datasets,
            merged_output_dir=args.output,
            zoom=args.zoom,
            pseudo_label_conf=args.conf,
            overwrite_labels=args.overwrite,
        )

    elif args.command == "roboflow":
        api_key = args.api_key or os.getenv("ROBOFLOW_API_KEY")
        dl = RoboflowDownloader(api_key=api_key or "")
        if args.list or not api_key:
            dl.print_recommended()
            if not api_key:
                print("Tip: Set ROBOFLOW_API_KEY env var or pass --api-key to download.")
        else:
            locations = dl.download_all_recommended()
            if locations:
                print(f"\nDownloaded {len(locations)} datasets. Now run:")
                print(f"  python src/data_collection.py merge --datasets {' '.join(locations)}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
