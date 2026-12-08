import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import torch

from .model import UNet

ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "datasets/processed/v5-unet"
WEIGHTS = ROOT / "runs/experiment-07-unet"
OUTPUT = ROOT / "runs/unet-predictions-exp07"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def load_model(path, *, device=DEVICE):
    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True,
    )

    model = UNet(
        base=checkpoint["base_channels"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print(f"Loaded: {path.name}")
    print(f"Epoch: {checkpoint['epoch']}")
    print(f"Dice: {checkpoint['dice']:.4f}")

    return model, checkpoint


@torch.inference_mode()
def predict(model, image, image_size, threshold):
    resized = cv2.resize(
        image,
        (image_size, image_size),
        interpolation=cv2.INTER_LINEAR,
    )

    tensor = torch.from_numpy(resized).float() / 255.0

    tensor = tensor.unsqueeze(0).unsqueeze(0)
    tensor = tensor.to(next(model.parameters()).device)

    logits = model(tensor)

    probabilities = torch.sigmoid(logits)

    probabilities = (
        probabilities[0, 0].cpu().numpy()
    )

    probabilities = cv2.resize(
        probabilities,
        (image.shape[1], image.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )

    mask = (probabilities >= threshold).astype(np.uint8)

    return mask, probabilities


def create_overlay(image, mask):
    original = cv2.cvtColor(
        image, cv2.COLOR_GRAY2BGR
    )

    overlay = original.copy()

    overlay[mask > 0] = (0, 255, 0)

    return cv2.addWeighted(
        original, 0.6,
        overlay, 0.4,
        0,
    )


def calculate_metrics(prediction, target):
    prediction = prediction > 0
    target = target > 0

    intersection = np.logical_and(
        prediction, target
    ).sum()

    union = np.logical_or(
        prediction, target
    ).sum()

    total = prediction.sum() + target.sum()

    dice = 2 * intersection / total if total else 1.0
    iou = intersection / union if union else 1.0

    return float(dice), float(iou)


def add_title(image, title):
    result = cv2.copyMakeBorder(
        image, 30, 0, 0, 0,
        cv2.BORDER_CONSTANT,
        value=(20, 20, 20),
    )

    cv2.putText(
        result,
        title,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    return result


def collect_samples():
    image_dir = DATASET / "images/val"
    mask_dir = DATASET / "masks/val"

    positive = []
    negative = []

    for path in sorted(image_dir.glob("*.png")):
        mask = cv2.imread(
            str(mask_dir / path.name),
            cv2.IMREAD_GRAYSCALE,
        )

        if mask is None:
            raise RuntimeError(f"Missing mask: {path.name}")

        if np.any(mask > 0):
            positive.append(path)
        else:
            negative.append(path)

    rng = random.Random(42)

    return (
        rng.sample(positive, min(10, len(positive)))
        + rng.sample(negative, min(10, len(negative)))
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--threshold", type=float, default=0.5
    )

    args = parser.parse_args()

    if not 0 <= args.threshold <= 1:
        parser.error("Threshold must be between 0 and 1")

    output = OUTPUT / f"threshold-{args.threshold:.2f}"
    output.mkdir(parents=True, exist_ok=True)

    best, best_checkpoint = load_model(
        WEIGHTS / "best.pt"
    )

    last, last_checkpoint = load_model(
        WEIGHTS / "last.pt"
    )

    samples = collect_samples()

    for path in samples:
        image = cv2.imread(
            str(path), cv2.IMREAD_GRAYSCALE
        )

        target = cv2.imread(
            str(DATASET / "masks/val" / path.name),
            cv2.IMREAD_GRAYSCALE,
        )

        if image is None or target is None:
            raise RuntimeError(f"Invalid sample: {path.name}")

        best_mask, best_probs = predict(
            best,
            image,
            best_checkpoint["image_size"],
            args.threshold,
        )

        last_mask, last_probs = predict(
            last,
            image,
            last_checkpoint["image_size"],
            args.threshold,
        )

        best_dice, best_iou = calculate_metrics(
            best_mask, target
        )

        last_dice, last_iou = calculate_metrics(
            last_mask, target
        )

        original = cv2.cvtColor(
            image, cv2.COLOR_GRAY2BGR
        )

        ground_truth = cv2.cvtColor(
            target, cv2.COLOR_GRAY2BGR
        )

        comparison = np.hstack([
            add_title(original, "Original MRI"),
            add_title(ground_truth, "Ground Truth"),
            add_title(
                create_overlay(image, best_mask),
                f"Best | Dice: {best_dice:.3f}",
            ),
            add_title(
                create_overlay(image, last_mask),
                f"Last | Dice: {last_dice:.3f}",
            ),
        ])

        category = "positive" if np.any(target) else "negative"

        cv2.imwrite(
            str(output / f"{category}_{path.name}"),
            comparison,
        )

        print(f"\nImage: {path.name}")
        print(f"Category: {category}")
        print(f"Ground truth pixels: {np.count_nonzero(target)}")

        print(
            f"Best | Dice: {best_dice:.4f} "
            f"| IoU: {best_iou:.4f} "
            f"| Pixels: {best_mask.sum()} "
            f"| Max probability: {best_probs.max():.4f}"
        )

        print(
            f"Last | Dice: {last_dice:.4f} "
            f"| IoU: {last_iou:.4f} "
            f"| Pixels: {last_mask.sum()} "
            f"| Max probability: {last_probs.max():.4f}"
        )

    print(f"\nPredictions saved: {output}")


if __name__ == "__main__":
    main()
