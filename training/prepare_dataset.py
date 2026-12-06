import hashlib
import random
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

TUMOR_SOURCE = ROOT.parent / "datasets/brain-tumor-e2daca78"
NORMAL_SOURCE = ROOT / "datasets/raw/br35h/no"

OUTPUT = ROOT / "datasets/processed/v2"

SEED = 42
NORMAL_LIMIT = 1000
TRAIN_RATIO = 0.8

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def get_images(directory):
    images = sorted(
        p for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

    if not images:
        raise RuntimeError(f"No images found: {directory}")

    return images


def image_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_sample(image, label, split, prefix, digest):
    filename = f"{prefix}_{digest}"

    image_dest = (
        OUTPUT / "images" / split
        / f"{filename}{image.suffix.lower()}"
    )

    label_dest = (
        OUTPUT / "labels" / split
        / f"{filename}.txt"
    )

    shutil.copy2(image, image_dest)

    if label is None:
        label_dest.write_text("", encoding="utf-8")
    else:
        shutil.copy2(label, label_dest)


def main():
    if OUTPUT.exists():
        raise RuntimeError(f"Output already exists: {OUTPUT}")

    seen = set()
    samples = []
    normal_images = []

    for split in ("val", "train"):
        image_dir = TUMOR_SOURCE / "images" / split
        label_dir = TUMOR_SOURCE / "labels" / split

        for image in get_images(image_dir):
            relative = image.relative_to(image_dir)
            label = label_dir / relative.with_suffix(".txt")

            if not label.exists():
                raise FileNotFoundError(label)

            if not label.read_text().strip():
                raise RuntimeError(f"Empty tumor label: {label}")

            digest = image_hash(image)

            if digest in seen:
                print(f"Skipped duplicate: {image.name}")
                continue

            seen.add(digest)

            samples.append(
                (image, label, split, "tumor", digest)
            )

    for image in get_images(NORMAL_SOURCE):
        digest = image_hash(image)

        if digest in seen:
            print(f"Skipped duplicate: {image.name}")
            continue

        seen.add(digest)
        normal_images.append((image, digest))

    random.Random(SEED).shuffle(normal_images)

    normal_images = normal_images[:NORMAL_LIMIT]

    split_index = int(len(normal_images) * TRAIN_RATIO)

    for index, (image, digest) in enumerate(normal_images):
        split = "train" if index < split_index else "val"

        samples.append(
            (image, None, split, "normal", digest)
        )

    for split in ("train", "val"):
        (OUTPUT / "images" / split).mkdir(
            parents=True, exist_ok=True
        )

        (OUTPUT / "labels" / split).mkdir(
            parents=True, exist_ok=True
        )

    for sample in samples:
        copy_sample(*sample)

    config = {
        "path": OUTPUT.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "names": {
            0: "tumor"
        },
    }

    with open(OUTPUT / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    for split in ("train", "val"):
        tumors = len(list(
            (OUTPUT / "images" / split).glob("tumor_*")
        ))

        normals = len(list(
            (OUTPUT / "images" / split).glob("normal_*")
        ))

        print(
            f"{split}: "
            f"{tumors} tumors, "
            f"{normals} normal, "
            f"{tumors + normals} total"
        )

    print(f"Dataset ready: {OUTPUT / 'data.yaml'}")


if __name__ == "__main__":
    main()