
import cv2
from pathlib import Path

SOURCE = Path("new_dataset/delivery_frames")
OUTPUT = Path("new_dataset/ball_labels")
OUTPUT.mkdir(parents=True, exist_ok=True)

images = sorted(SOURCE.glob("delivery_*/*.jpg"))

if not images:
    raise FileNotFoundError(f"No images found in {SOURCE}")

print("Total images:", len(images))
print("Draw a box around the cricket ball.")
print("S = Save box | N = No ball visible | Q = Quit")

WINDOW = "Cricket Ball Annotation"
cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW, 1100, 700)

completed = 0

for image_path in images:
    label_folder = OUTPUT / image_path.parent.name
    label_folder.mkdir(parents=True, exist_ok=True)
    label_path = label_folder / (image_path.stem + ".txt")

    # Skip frames already annotated
    if label_path.exists():
        continue

    image = cv2.imread(str(image_path))
    if image is None:
        print("Could not read:", image_path)
        continue

    height, width = image.shape[:2]

    while True:
        display = image.copy()

        cv2.putText(
            display,
            f"{image_path.parent.name} / {image_path.name}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.imshow(WINDOW, display)

        key = cv2.waitKey(0) & 0xFF

        if key == ord("s"):
            # Select the actual ball
            x, y, w, h = cv2.selectROI(
                WINDOW,
                image,
                fromCenter=False,
                showCrosshair=True
            )

            if w <= 0 or h <= 0:
                print("No box selected. Try again.")
                continue

            # Convert bounding box to YOLO format
            x_center = (x + w / 2) / width
            y_center = (y + h / 2) / height
            box_width = w / width
            box_height = h / height

            with open(label_path, "w") as f:
                f.write(
                    f"0 {x_center:.6f} {y_center:.6f} "
                    f"{box_width:.6f} {box_height:.6f}\n"
                )

            print("Saved:", label_path)
            completed += 1
            break

        elif key == ord("n"):
            # Empty label means no visible ball
            label_path.write_text("")
            print("No ball:", image_path.name)
            completed += 1
            break

        elif key == ord("q"):
            cv2.destroyAllWindows()
            print("Stopped. Completed this session:", completed)
            raise SystemExit

cv2.destroyAllWindows()
print("Annotation completed!")
print("Frames annotated this session:", completed)
