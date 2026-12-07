import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "datasets/raw/lgg"
SOURCE = ROOT / "datasets/processed/v3-normalized"
OUTPUT = ROOT / "datasets/processed/v5-unet"

SPLITS = ["train", "val", "test"]


def collect_masks():
    masks = {}

    for path in sorted(RAW.rglob("*_mask.tif")):
        name = path.stem.removesuffix("_mask")

        if name in masks:
            if path.read_bytes() != masks[name].read_bytes():
                raise ValueError(f"Conflicting mask: {name}")
            continue

        masks[name] = path

    if not masks:
        raise RuntimeError("No masks found")

    return masks


def main():
    if OUTPUT.exists():
        raise RuntimeError(f"Output already exists: {OUTPUT}")

    masks = collect_masks()

    for split in SPLITS:
        image_dir = OUTPUT / "images" / split
        mask_dir = OUTPUT / "masks" / split

        image_dir.mkdir(parents=True)
        mask_dir.mkdir(parents=True)

        positive = 0
        negative = 0

        images = sorted(
            (SOURCE / "images" / split).glob("*.png")
        )

        if not images:
            raise RuntimeError(f"Empty split: {split}")

        for image_path in images:
            mask_path = masks.get(image_path.stem)

            if mask_path is None:
                raise FileNotFoundError(image_path.name)

            image = cv2.imread(
                str(image_path), cv2.IMREAD_GRAYSCALE
            )

            mask = cv2.imread(
                str(mask_path), cv2.IMREAD_GRAYSCALE
            )

            if image is None or mask is None:
                raise RuntimeError(f"Invalid image: {image_path}")

            if image.shape != mask.shape:
                raise ValueError(f"Shape mismatch: {image_path}")

            mask = (mask > 0).astype(np.uint8) * 255

            shutil.copy2(image_path, image_dir / image_path.name)

            if not cv2.imwrite(
                str(mask_dir / image_path.name), mask
            ):
                raise RuntimeError(f"Cannot save: {mask_path}")

            if np.any(mask):
                positive += 1
            else:
                negative += 1

        print(f"\n===== {split.upper()} =====")
        print(f"Positive slices: {positive}")
        print(f"Negative slices: {negative}")
        print(f"Total images: {positive + negative}")

    shutil.copy2(
        SOURCE / "patients.yaml",
        OUTPUT / "patients.yaml",
    )

    print(f"\nDataset ready: {OUTPUT}")


if __name__ == "__main__":
    main()