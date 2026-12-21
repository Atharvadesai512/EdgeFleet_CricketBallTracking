
import random
import shutil
from pathlib import Path

BASE = Path("new_dataset")
IMAGES = BASE / "delivery_frames"
LABELS = BASE / "ball_labels"
OUTPUT = BASE / "yolo_ball_dataset"

deliveries = sorted([
    d for d in IMAGES.glob("delivery_*")
    if d.is_dir()
])

random.seed(42)
random.shuffle(deliveries)

n = len(deliveries)

train_end = int(n * 0.70)
val_end = int(n * 0.85)

splits = {
    "train": deliveries[:train_end],
    "val": deliveries[train_end:val_end],
    "test": deliveries[val_end:]
}

# Avoid mixing old files with the new split
if OUTPUT.exists():
    raise FileExistsError(
        f"{OUTPUT} already exists. "
        "Inspect or rename it before rerunning."
    )

for split, folders in splits.items():
    image_output = OUTPUT / "images" / split
    label_output = OUTPUT / "labels" / split

    image_output.mkdir(parents=True, exist_ok=True)
    label_output.mkdir(parents=True, exist_ok=True)

    image_count = 0
    positive_count = 0

    for folder in folders:
        delivery_name = folder.name

        for image in sorted(folder.glob("*.jpg")):
            label = (
                LABELS / delivery_name /
                (image.stem + ".txt")
            )

            if not label.exists():
                raise FileNotFoundError(label)

            # Prefix filenames to guarantee uniqueness
            new_name = f"{delivery_name}_{image.name}"

            shutil.copy2(
                image,
                image_output / new_name
            )

            shutil.copy2(
                label,
                label_output /
                f"{delivery_name}_{image.stem}.txt"
            )

            image_count += 1

            if label.stat().st_size > 0:
                positive_count += 1

    print(
        f"{split.upper()}: "
        f"{len(folders)} deliveries, "
        f"{image_count} images, "
        f"{positive_count} ball images"
    )
    print("Delivery IDs:", [d.name for d in folders])

yaml_content = f"""path: {OUTPUT.resolve().as_posix()}
train: images/train
val: images/val
test: images/test

nc: 1
names:
  0: cricket_ball
"""

(OUTPUT / "data.yaml").write_text(
    yaml_content,
    encoding="utf-8"
)

print("\nYOLO DATASET READY")
print("Location:", OUTPUT.resolve())
print("Config:", (OUTPUT / "data.yaml").resolve())
