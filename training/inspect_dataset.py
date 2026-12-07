import random
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets/processed/v3-normalized"
OUTPUT = ROOT / "runs/dataset-v3-normalized-preview"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    images = sorted(
        (DATASET / "images/train").glob("*.png")
    )

    samples = random.Random(42).sample(
        images, min(20, len(images))
    )

    for path in samples:
        image = cv2.imread(str(path))
        height, width = image.shape[:2]

        label = (
            DATASET / "labels/train" / f"{path.stem}.txt"
        )

        for line in label.read_text().splitlines():
            _, x, y, w, h = map(float, line.split())

            x1 = int((x - w / 2) * width)
            y1 = int((y - h / 2) * height)
            x2 = int((x + w / 2) * width)
            y2 = int((y + h / 2) * height)

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2,
            )

        cv2.imwrite(str(OUTPUT / path.name), image)

    print(f"Preview saved: {OUTPUT}")


if __name__ == "__main__":
    main()