import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "datasets/raw/lgg"
OUTPUT = ROOT / "datasets/processed/v3-normalized"

SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15


def is_low_information(image):
    foreground_ratio = np.count_nonzero(image > 10) / image.size

    return (
        np.max(image) < 20
        or foreground_ratio < 0.01
    )

def normalize_image(image):
    image = image.astype(np.float32)

    foreground = image[image > 0]

    if foreground.size == 0:
        return np.zeros(image.shape, dtype=np.uint8)

    low, high = np.percentile(foreground, [1, 99])

    if high <= low:
        return np.clip(image, 0, 255).astype(np.uint8)

    normalized = (image - low) / (high - low)
    normalized = np.clip(normalized, 0, 1)

    return (normalized * 255).astype(np.uint8)


def collect_patients():
    patients = defaultdict(list)
    seen = {}

    for mask in sorted(SOURCE.rglob("*_mask.tif")):
        image = mask.with_name(
            mask.name.replace("_mask.tif", ".tif")
        )

        if not image.exists():
            raise FileNotFoundError(image)

        if image.name in seen:
            old_image, old_mask = seen[image.name]

            if (
                image.read_bytes() != old_image.read_bytes()
                or mask.read_bytes() != old_mask.read_bytes()
            ):
                raise ValueError(f"Conflicting files: {image.name}")

            continue

        seen[image.name] = (image, mask)

        patient_id = "_".join(image.stem.split("_")[:3])

        patients[patient_id].append((image, mask))

    if not patients:
        raise RuntimeError("No LGG images found")

    return patients


def split_patients(patients):
    ids = sorted(patients.keys())
    random.Random(SEED).shuffle(ids)

    train_end = int(len(ids) * TRAIN_RATIO)
    val_end = train_end + int(len(ids) * VAL_RATIO)

    return {
        "train": ids[:train_end],
        "val": ids[train_end:val_end],
        "test": ids[val_end:],
    }


def mask_to_bbox(mask):
    points = cv2.findNonZero(
        (mask > 0).astype(np.uint8)
    )

    if points is None:
        return None

    x, y, width, height = cv2.boundingRect(points)

    image_height, image_width = mask.shape

    return (
        (x + width / 2) / image_width,
        (y + height / 2) / image_height,
        width / image_width,
        height / image_height,
    )

def process_image(image_path, mask_path, split):
    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_UNCHANGED,
    )

    mask = cv2.imread(
        str(mask_path),
        cv2.IMREAD_GRAYSCALE,
    )

    if image is None or mask is None:
        raise RuntimeError(f"Invalid image: {image_path}")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Unexpected channels: {image_path}")

    flair = image[:, :, 1]

    if flair.shape != mask.shape:
        raise ValueError(f"Shape mismatch: {image_path}")

    has_lesion = bool(np.any(mask > 0))

    if flair.dtype == np.uint8 and is_low_information(flair):
        if has_lesion:
            print(f"Warning: Dark positive slice: {image_path.name}")

        elif split == "train":
            print(f"Skipped dark slice: {image_path.name}")
            return None

        else:
            print(f"Warning: Dark {split} slice: {image_path.name}")

    flair = normalize_image(flair)

    bbox = mask_to_bbox(mask)

    image_dest = (
        OUTPUT / "images" / split / f"{image_path.stem}.png"
    )

    label_dest = (
        OUTPUT / "labels" / split / f"{image_path.stem}.txt"
    )

    if not cv2.imwrite(str(image_dest), flair):
        raise RuntimeError(f"Cannot write: {image_dest}")

    if bbox is None:
        label_dest.write_text("", encoding="utf-8")
        return False

    label = "0 " + " ".join(
        f"{value:.8f}" for value in bbox
    )

    label_dest.write_text(label + "\n", encoding="utf-8")

    return True

def main():
    if OUTPUT.exists():
        raise RuntimeError(f"Output already exists: {OUTPUT}")

    patients = collect_patients()
    splits = split_patients(patients)

    print(f"Total patients: {len(patients)}")

    for split, patient_ids in splits.items():
        if not patient_ids:
            raise RuntimeError(f"Empty split: {split}")

        (OUTPUT / "images" / split).mkdir(
            parents=True, exist_ok=True
        )

        (OUTPUT / "labels" / split).mkdir(
            parents=True, exist_ok=True
        )

        positive = 0
        negative = 0
        skipped = 0

        for patient_id in patient_ids:
            for image, mask in patients[patient_id]:
                result = process_image(image, mask, split)

                if result is None:
                    skipped += 1
                elif result:
                    positive += 1
                else:
                    negative += 1

        print(f"\n===== {split.upper()} =====")
        print(f"Patients: {len(patient_ids)}")
        print(f"Positive slices: {positive}")
        print(f"Negative slices: {negative}")
        print(f"Skipped slices: {skipped}")
        print(f"Total images: {positive + negative}")

        if positive == 0 or negative == 0:
            raise RuntimeError(f"Unbalanced empty class: {split}")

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

    with open(OUTPUT / "patients.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(splits, f, sort_keys=False)

    print(f"\nDataset ready: {OUTPUT}")


if __name__ == "__main__":
    main()