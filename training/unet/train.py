import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import MRIDataset
from .losses import BCEDiceLoss
from .metrics import mask_metrics
from .model import UNet

ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "datasets/processed/v5-unet"

SEED = 42
BATCH_SIZE = 8
IMAGE_SIZE = 256
BASE_CHANNELS = 16
LEARNING_RATE = 0.001
PATIENCE = 7
THRESHOLD = 0.5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def train_epoch(model, loader, criterion, optimizer):
    model.train()

    total_loss = 0.0

    for index, (images, masks) in enumerate(loader, start=1):
        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        optimizer.zero_grad()

        logits = model(images)

        loss = criterion(logits, masks)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * images.size(0)

        if index % 25 == 0 or index == len(loader):
            print(
                f"Batch {index}/{len(loader)} "
                f"| Loss: {loss.item():.4f}",
                flush=True,
            )

    return total_loss / len(loader.dataset)


@torch.inference_mode()
def validate(model, loader, criterion):
    model.eval()

    total_loss = 0.0

    stats = {
        "dice_sum": 0,
        "iou_sum": 0,
        "positive_count": 0,
        "negative_count": 0,
        "false_positive_count": 0,
    }

    for images, masks in loader:
        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        logits = model(images)
        loss = criterion(logits, masks)

        total_loss += loss.item() * images.size(0)

        batch_stats = mask_metrics(
            logits, masks, THRESHOLD
        )

        for key in stats:
            stats[key] += batch_stats[key]

    if not stats["positive_count"] or not stats["negative_count"]:
        raise RuntimeError("Invalid validation distribution")

    return {
        "loss": total_loss / len(loader.dataset),
        "dice": (
            stats["dice_sum"] / stats["positive_count"]
        ),
        "iou": (
            stats["iou_sum"] / stats["positive_count"]
        ),
        "false_positive_rate": (
            stats["false_positive_count"]
            / stats["negative_count"]
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument(
        "--name", default="experiment-06-unet"
    )

    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    train_dataset = MRIDataset(
        DATASET, "train", IMAGE_SIZE
    )

    val_dataset = MRIDataset(
        DATASET, "val", IMAGE_SIZE
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = UNet(
        base=BASE_CHANNELS
    ).to(DEVICE)

    criterion = BCEDiceLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    output = ROOT / "runs" / args.name
    output.mkdir(parents=True, exist_ok=False)

    best_dice = -1.0
    waiting = 0

    print(f"Device: {DEVICE}")
    print(f"Train images: {len(train_dataset)}")
    print(f"Validation images: {len(val_dataset)}")

    with open(
        output / "results.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "epoch",
                "train_loss",
                "val_loss",
                "dice",
                "iou",
                "false_positive_rate",
            ],
        )

        writer.writeheader()

        for epoch in range(1, args.epochs + 1):
            print(f"\n===== Epoch {epoch}/{args.epochs} =====")

            train_loss = train_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
            )

            val = validate(
                model,
                val_loader,
                criterion,
            )

            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val['loss']:.4f}")
            print(f"Dice: {val['dice']:.4f}")
            print(f"IoU: {val['iou']:.4f}")
            print(f"False Positive Rate: {val['false_positive_rate']:.4f}")

            writer.writerow({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val["loss"],
                "dice": val["dice"],
                "iou": val["iou"],
                "false_positive_rate": val["false_positive_rate"],
            })

            file.flush()

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "base_channels": BASE_CHANNELS,
                "image_size": IMAGE_SIZE,
                "threshold": THRESHOLD,
                "dice": val["dice"],
            }

            torch.save(
                checkpoint, output / "last.pt"
            )

            if val["dice"] > best_dice:
                best_dice = val["dice"]
                waiting = 0

                torch.save(
                    checkpoint, output / "best.pt"
                )

                print("Saved best model")
            else:
                waiting += 1

            if waiting >= PATIENCE:
                print("Early stopping")
                break

    print(f"\nBest Validation Dice: {best_dice:.4f}")
    print(f"Results saved: {output}")


if __name__ == "__main__":
    main()