import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "datasets/raw/lgg"
SOURCE = ROOT / "datasets/processed/v3-normalized"
OUTPUT = ROOT / "datasets/processed/v4-segmentation"

SPLITS = ["train", "val", "test"]


def collect_masks():
    masks = {}

    for path in sorted(RAW.rglob("*_mask.tif")):
        name = path.stem.removesuffix("_mask")

        if name in masks:
            if path.read_bytes() != masks[name].read_bytes():
                raise ValueError(f"Conflicting masks: {name}")
            continue

        masks[name] = path

    if not masks:
        raise RuntimeError("No masks found")

    return masks


def mask_to_polygons(mask):
    binary = (mask > 0).astype(np.uint8)

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    height, width = mask.shape
    polygons = []

    for contour in contours:
        points = contour.reshape(-1, 2)

        # Handle very small or degenerate contours
        if len(points) < 3 or cv2.contourArea(contour) == 0:
            x, y, w, h = cv2.boundingRect(contour)

            points = np.array([
                [x, y],
                [x + w, y],
                [x + w, y + h],
                [x, y + h],
            ])

        points = points.astype(np.float64)

        points[:, 0] /= width
        points[:, 1] /= height

        points = np.clip(points, 0, 1)

        coordinates = " ".join(
            f"{value:.8f}"
            for value in points.flatten()
        )

        polygons.append(f"0 {coordinates}")

    return polygons


def process_image(image_path, mask_path, split):
    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE,
    )

    mask = cv2.imread(
        str(mask_path),
        cv2.IMREAD_GRAYSCALE,
    )

    if image is None or mask is None:
        raise RuntimeError(f"Invalid image: {image_path}")

    if image.shape != mask.shape:
        raise ValueError(f"Shape mismatch: {image_path}")

    polygons = mask_to_polygons(mask)

    if np.any(mask > 0) and not polygons:
        raise RuntimeError(f"Missing polygon: {mask_path}")

    image_dest = OUTPUT / "images" / split / image_path.name
    label_dest = OUTPUT / "labels" / split / f"{image_path.stem}.txt"

    shutil.copy2(image_path, image_dest)

    label_dest.write_text(
        "\n".join(polygons) + ("\n" if polygons else ""),
        encoding="utf-8",
    )

    return len(polygons)


def main():
    if OUTPUT.exists():
        raise RuntimeError(f"Output already exists: {OUTPUT}")

    masks = collect_masks()

    for split in SPLITS:
        (OUTPUT / "images" / split).mkdir(
            parents=True,
            exist_ok=True,
        )

        (OUTPUT / "labels" / split).mkdir(
            parents=True,
            exist_ok=True,
        )

        positive = 0
        negative = 0
        instances = 0

        images = sorted(
            (SOURCE / "images" / split).glob("*.png")
        )

        if not images:
            raise RuntimeError(f"No images in split: {split}")

        for image in images:
            mask = masks.get(image.stem)

            if mask is None:
                raise FileNotFoundError(
                    f"Mask not found: {image.name}"
                )

            count = process_image(image, mask, split)

            instances += count

            if count > 0:
                positive += 1
            else:
                negative += 1

        print(f"\n===== {split.upper()} =====")
        print(f"Positive slices: {positive}")
        print(f"Negative slices: {negative}")
        print(f"Instances: {instances}")
        print(f"Total images: {positive + negative}")

    config = {
        "path": OUTPUT.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {
            0: "flair_abnormality",
        },
    }

    with open(OUTPUT / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    shutil.copy2(
        SOURCE / "patients.yaml",
        OUTPUT / "patients.yaml",
    )

    print(f"\nDataset ready: {OUTPUT}")


if __name__ == "__main__":
    main()