
import cv2
from pathlib import Path

BASE = Path("new_dataset")
IMAGES = BASE / "delivery_frames"
LABELS = BASE / "ball_labels"
OUTPUT = BASE / "verified_previews"

count = 0

for label in sorted(LABELS.glob("delivery_*/*.txt")):
    image_path = (
        IMAGES / label.parent.name / (label.stem + ".jpg")
    )

    image = cv2.imread(str(image_path))
    if image is None:
        print("Missing image:", image_path)
        continue

    h, w = image.shape[:2]

    for line in label.read_text().splitlines():
        parts = line.split()

        if len(parts) != 5:
            print("Invalid label:", label)
            continue

        cls, xc, yc, bw, bh = map(float, parts)

        x1 = int((xc - bw / 2) * w)
        y1 = int((yc - bh / 2) * h)
        x2 = int((xc + bw / 2) * w)
        y2 = int((yc + bh / 2) * h)

        cv2.rectangle(
            image, (x1, y1), (x2, y2),
            (0, 255, 0), 2
        )

    folder = OUTPUT / label.parent.name
    folder.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(folder / image_path.name), image)
    count += 1

print("Verification previews created:", count)
print("Output:", OUTPUT.resolve())
