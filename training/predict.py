from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "runs/experiment-04/weights/best.pt"
CONFIDENCE = 0.25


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


def load_model():
    from ultralytics import YOLO

    return YOLO(str(CHECKPOINT))


def predict_image(model, image):
    image = cv2.cvtColor(normalize_image(image), cv2.COLOR_GRAY2BGR)
    return model.predict(
        source=image,
        conf=CONFIDENCE,
        imgsz=640,
        device="cpu",
        verbose=False,
    )[0]


def detection_data(result):
    return [
        {
            "class": result.names[int(box.cls.item())],
            "confidence": round(box.conf.item(), 4),
            "bbox": box.xyxy.tolist()[0],
        }
        for box in result.boxes
    ]


def main():
    model = load_model()

    output = ROOT / "runs/prediction-v3-normalized"
    output.mkdir(parents=True, exist_ok=True)

    for path in sorted((ROOT / "samples").iterdir()):
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            continue

        result = predict_image(model, image)
        cv2.imwrite(
            str(output / path.name),
            result.plot(),
        )

        print(f"\nImage: {path.name}")
        print(f"Detections: {len(result.boxes)}")

        for detection in detection_data(result):
            print(detection)


if __name__ == "__main__":
    main()
