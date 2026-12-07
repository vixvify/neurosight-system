import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "datasets/processed/v4-segmentation"
RAW = ROOT / "datasets/raw/lgg"
OUTPUT = ROOT / "runs/segmentation-preview"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    masks = {
        p.stem.removesuffix("_mask"): p
        for p in RAW.rglob("*_mask.tif")
    }

    labels = sorted(
        p for p in (DATASET / "labels/train").glob("*.txt")
        if p.read_text().strip()
    )

    samples = random.Random(42).sample(
        labels, min(20, len(labels))
    )

    for label in samples:
        path = DATASET / "images/train" / f"{label.stem}.png"

        image = cv2.imread(str(path))
        original_mask = cv2.imread(
            str(masks[label.stem]),
            cv2.IMREAD_GRAYSCALE,
        )

        height, width = image.shape[:2]
        polygon_mask = np.zeros(
            (height, width), dtype=np.uint8
        )

        for line in label.read_text().splitlines():
            values = list(map(float, line.split()))

            points = np.array(values[1:]).reshape(-1, 2)

            points *= [width, height]
            points = np.rint(points).astype(np.int32)

            cv2.fillPoly(polygon_mask, [points], 255)

        overlay = image.copy()
        overlay[polygon_mask > 0] = (0, 255, 0)

        result = cv2.addWeighted(
            image, 0.6, overlay, 0.4, 0
        )

        comparison = np.hstack([
            image,
            cv2.cvtColor(
                original_mask, cv2.COLOR_GRAY2BGR
            ),
            result,
        ])

        cv2.imwrite(
            str(OUTPUT / path.name),
            comparison,
        )

    print(f"Preview saved: {OUTPUT}")


if __name__ == "__main__":
    main()