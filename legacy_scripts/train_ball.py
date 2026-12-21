
from pathlib import Path
from ultralytics import YOLO
import torch

# Dataset location
DATA_YAML = Path("new_dataset/yolo_ball_dataset/data.yaml").resolve()

if not DATA_YAML.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_YAML}")

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU not detected. Training stopped.")

# Load pretrained YOLO11s
model = YOLO("yolo11s.pt")

# Start training
model.train(
    data=str(DATA_YAML),
    epochs=60,
    imgsz=640,
    batch=8,
    device=0,
    workers=0,
    patience=15,
    project="runs/cricket_ball",
    name="yolo11s_v1",
    seed=42,
    plots=True
)

print("\nTraining completed!")
print("Best model: runs/cricket_ball/yolo11s_v1/weights/best.pt")
