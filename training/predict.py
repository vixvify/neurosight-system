from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def normalize_image(image):
    image = image.astype(np.float32)
    foreground = image[image > 0]

    if foreground.size == 0:
        return np.zeros(image.shape, dtype=np.uint8)

    low, high = np.percentile(foreground, [1, 99])

    if high <= low:
        return np.clip(image, 0, 255).astype(np.uint8)

    normalized = (image - low) / (high - low)

    return (np.clip(normalized, 0, 1) * 255).astype(np.uint8)


def main():
    model = YOLO(
        str(ROOT / "runs/experiment-04/weights/best.pt")
    )

    output = ROOT / "runs/prediction-v3-normalized"
    output.mkdir(parents=True, exist_ok=True)

    for path in sorted((ROOT / "samples").iterdir()):
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            continue

        image = normalize_image(image)

        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        results = model.predict(
            source=image,
            conf=0.25,
            imgsz=640,
            device="cpu",
            verbose=False,
        )

        result = results[0]

        cv2.imwrite(
            str(output / path.name),
            result.plot(),
        )

        print(f"\nImage: {path.name}")
        print(f"Detections: {len(result.boxes)}")

        for box in result.boxes:
            print({
                "class": result.names[int(box.cls.item())],
                "confidence": round(box.conf.item(), 4),
                "bbox": box.xyxy.tolist()[0],
            })


if __name__ == "__main__":
    main()