
from ultralytics import YOLO

models = [
    "models/best.pt",
    "models/best_640.pt"
]

for model_path in models:
    print("\nMODEL:", model_path)

    model = YOLO(model_path)

    print("Classes:")
    for class_id, class_name in model.names.items():
        print(f"{class_id}: {class_name}")
