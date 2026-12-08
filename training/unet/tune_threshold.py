import cv2
import numpy as np

from .predict import DATASET, WEIGHTS, load_model, predict


THRESHOLDS = np.arange(0.1, 0.91, 0.05)


def evaluate(checkpoint_name):
    model, checkpoint = load_model(
        WEIGHTS / checkpoint_name
    )

    stats = {
        round(float(t), 2): {
            "dice": 0.0,
            "iou": 0.0,
            "positive": 0,
            "negative": 0,
            "fp": 0,
            "missed": 0,
        }
        for t in THRESHOLDS
    }

    images = sorted(
        (DATASET / "images/val").glob("*.png")
    )

    for index, path in enumerate(images, start=1):
        image = cv2.imread(
            str(path), cv2.IMREAD_GRAYSCALE
        )

        target = cv2.imread(
            str(DATASET / "masks/val" / path.name),
            cv2.IMREAD_GRAYSCALE,
        )

        if image is None or target is None:
            raise RuntimeError(f"Invalid sample: {path}")

        target = target > 0
        target_area = target.sum()

        _, probabilities = predict(
            model,
            image,
            checkpoint["image_size"],
            0.5,
        )

        for threshold, s in stats.items():
            mask = probabilities >= threshold
            pred_area = mask.sum()

            if target_area > 0:
                intersection = (mask & target).sum()
                union = (mask | target).sum()

                s["positive"] += 1

                s["dice"] += (
                    2 * intersection
                    / (pred_area + target_area)
                )

                s["iou"] += intersection / union
                s["missed"] += int(intersection == 0)

            else:
                s["negative"] += 1
                s["fp"] += int(pred_area > 0)

        if index % 100 == 0:
            print(f"Processed: {index}/{len(images)}")

    print(f"\n===== {checkpoint_name} =====")
    print("Threshold | Dice   | IoU    | FPR    | Missed")

    for threshold, s in stats.items():
        dice = s["dice"] / s["positive"]
        iou = s["iou"] / s["positive"]
        fpr = s["fp"] / s["negative"]
        missed = s["missed"] / s["positive"]

        print(
            f"{threshold:.2f}      | "
            f"{dice:.4f} | "
            f"{iou:.4f} | "
            f"{fpr:.4f} | "
            f"{missed:.4f}"
        )


def main():
    evaluate("best.pt")
    evaluate("last.pt")


if __name__ == "__main__":
    main()