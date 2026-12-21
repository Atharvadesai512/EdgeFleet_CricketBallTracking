
from pathlib import Path

base = Path("new_dataset")
images_root = base / "delivery_frames"
labels_root = base / "ball_labels"

total_images = 0
total_positive = 0
total_negative = 0
errors = []

for folder in sorted(images_root.glob("delivery_*")):
    images = sorted(folder.glob("*.jpg"))
    positive = 0
    negative = 0

    for image in images:
        label = labels_root / folder.name / (image.stem + ".txt")

        if not label.exists():
            errors.append(f"Missing label: {image}")
            continue

        lines = label.read_text().strip().splitlines()

        if not lines:
            negative += 1
            continue

        positive += 1

        for line in lines:
            try:
                values = line.split()
                assert len(values) == 5
                assert values[0] == "0"
                x, y, w, h = map(float, values[1:])
                assert 0 < w <= 1 and 0 < h <= 1
                assert 0 <= x - w / 2
                assert x + w / 2 <= 1
                assert 0 <= y - h / 2
                assert y + h / 2 <= 1
            except (ValueError, AssertionError):
                errors.append(f"Invalid label: {label}")

    total_images += len(images)
    total_positive += positive
    total_negative += negative

    print(
        f"{folder.name}: {len(images)} images | "
        f"{positive} ball | {negative} empty"
    )

print("\nDATASET SUMMARY")
print("Total images:", total_images)
print("Ball images:", total_positive)
print("Empty images:", total_negative)
print("Errors:", len(errors))

for error in errors[:20]:
    print("ERROR:", error)

if not errors:
    print("\nDATASET VALIDATION PASSED")
else:
    print("\nFIX ERRORS BEFORE TRAINING")
