"""
Fast, lightweight training script for the Solar Panel Detection System.
Prioritizes quick execution (CPU-friendly, low epochs, small image size) for mini projects.

Run: python train_fast.py
"""

from ultralytics import YOLO
import argparse
import sys
import os

def main():
    parser = argparse.ArgumentParser(description="Fast YOLOv8 Training for Solar Panels")
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs (default 3 for speed)")
    parser.add_argument("--imgsz", type=int, default=320, help="Image size (default 320 for speed)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (default 16)")
    parser.add_argument("--device", type=str, default="cpu", help="Device to use ('cpu', 'mps', 'cuda')")
    args = parser.parse_args()

    print("="*60)
    print("🚀 FAST TRAINING MODE - Solar Panel Detection")
    print("="*60)
    print(f"Epochs: {args.epochs}")
    print(f"Image Size: {args.imgsz}")
    print(f"Batch Size: {args.batch}")
    print(f"Device: {args.device}")
    print("="*60)

    # Validate dataset exists
    data_yaml = "data/solar/merged_solar_dataset/data.yaml"
    if not os.path.exists(data_yaml):
        print(f"Error: Dataset not found at {data_yaml}")
        print("Please ensure the dataset is in the correct directory.")
        sys.exit(1)

    # Initialize lightweight YOLOv8 nano model
    print("\nLoading YOLOv8n (nano) model...")
    model = YOLO("yolov8n.pt") 

    # Start training
    print("\nStarting training process...")
    results = model.train(
        data=data_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project="models",
        name="yolov8_solar_fast",
        patience=5,
        save=True,
        cache=False,  # Don't cache into RAM to save memory
        workers=0     # Safe value for local environments (e.g., Windows)
    )

    print("\n" + "="*60)
    print("✅ Training Complete!")
    print(f"Model saved to: models/yolov8_solar_fast/weights/best.pt")
    print("="*60)
    
if __name__ == "__main__":
    main()
