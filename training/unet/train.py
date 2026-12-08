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

INITIAL_WEIGHTS = (
    ROOT / "runs/experiment-06-unet/last.pt"
)

SEED = 42
BATCH_SIZE = 8
IMAGE_SIZE = 256
BASE_CHANNELS = 16

LEARNING_RATE = 0.0003
PATIENCE = 12
THRESHOLD = 0.5

FPR_PENALTY = 0.5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def train_epoch(model, loader, criterion, optimizer):
    model.train()

    total_loss = 0.0

    for index, (images, masks) in enumerate(
        loader, start=1
    ):
        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)

        loss = criterion(logits, masks)

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                f"Non-finite loss at batch {index}"
            )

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

    missed_count = 0

    for images, masks in loader:
        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        logits = model(images)

        loss = criterion(logits, masks)

        total_loss += loss.item() * images.size(0)

        batch_stats = mask_metrics(
            logits,
            masks,
            THRESHOLD,
        )

        for key in stats:
            stats[key] += batch_stats[key]

        predictions = (
            torch.sigmoid(logits) >= THRESHOLD
        )

        targets = masks > 0.5

        dims = (1, 2, 3)

        positive = targets.sum(dim=dims) > 0

        intersection = (
            predictions & targets
        ).sum(dim=dims)

        missed_count += (
            positive & (intersection == 0)
        ).sum().item()

    if (
        not stats["positive_count"]
        or not stats["negative_count"]
    ):
        raise RuntimeError(
            "Invalid validation distribution"
        )

    dice = (
        stats["dice_sum"]
        / stats["positive_count"]
    )

    iou = (
        stats["iou_sum"]
        / stats["positive_count"]
    )

    false_positive_rate = (
        stats["false_positive_count"]
        / stats["negative_count"]
    )

    missed_rate = (
        missed_count
        / stats["positive_count"]
    )

    score = dice - FPR_PENALTY * false_positive_rate

    return {
        "loss": total_loss / len(loader.dataset),
        "dice": dice,
        "iou": iou,
        "false_positive_rate": false_positive_rate,
        "missed_rate": missed_rate,
        "score": score,
    }


def load_initial_weights(model, path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Weights not found: {path}"
        )

    checkpoint = torch.load(
        path,
        map_location=DEVICE,
        weights_only=True,
    )

    if checkpoint["base_channels"] != BASE_CHANNELS:
        raise ValueError(
            "Checkpoint base channels mismatch"
        )

    if checkpoint["image_size"] != IMAGE_SIZE:
        raise ValueError(
            "Checkpoint image size mismatch"
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print(f"Loaded weights: {path}")
    print(f"Source epoch: {checkpoint['epoch']}")
    print(f"Source Dice: {checkpoint['dice']:.4f}")

    return checkpoint


def create_checkpoint(
    epoch,
    model,
    optimizer,
    scheduler,
    val,
    source_weights,
    source_epoch,
):
    return {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "base_channels": BASE_CHANNELS,
        "image_size": IMAGE_SIZE,
        "threshold": THRESHOLD,
        "learning_rate": optimizer.param_groups[0]["lr"],
        "dice": val["dice"],
        "iou": val["iou"],
        "val_loss": val["loss"],
        "false_positive_rate": val["false_positive_rate"],
        "missed_rate": val["missed_rate"],
        "score": val["score"],
        "fpr_penalty": FPR_PENALTY,
        "source_weights": str(source_weights),
        "source_epoch": source_epoch,
    }


def print_metrics(val):
    print(f"Val Loss: {val['loss']:.4f}")
    print(f"Dice: {val['dice']:.4f}")
    print(f"IoU: {val['iou']:.4f}")
    print(
        f"False Positive Rate: "
        f"{val['false_positive_rate']:.4f}"
    )
    print(f"Missed Rate: {val['missed_rate']:.4f}")
    print(f"Selection Score: {val['score']:.4f}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--name",
        default="experiment-07-unet",
    )

    parser.add_argument(
        "--weights",
        type=Path,
        default=INITIAL_WEIGHTS,
    )

    args = parser.parse_args()

    if args.epochs <= 0:
        parser.error("Epochs must be greater than zero")

    set_seed()

    train_dataset = MRIDataset(
        DATASET,
        "train",
        IMAGE_SIZE,
    )

    val_dataset = MRIDataset(
        DATASET,
        "val",
        IMAGE_SIZE,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda",
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda",
    )

    model = UNet(
        base=BASE_CHANNELS,
    ).to(DEVICE)

    source_checkpoint = load_initial_weights(
        model,
        args.weights,
    )

    source_epoch = source_checkpoint["epoch"]

    del source_checkpoint

    criterion = BCEDiceLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
        )
    )

    output = ROOT / "runs" / args.name

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir()

    print("\n===== CONFIGURATION =====")
    print(f"Device: {DEVICE}")
    print(f"Train images: {len(train_dataset)}")
    print(f"Validation images: {len(val_dataset)}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Image size: {IMAGE_SIZE}")
    print(f"Base channels: {BASE_CHANNELS}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Threshold: {THRESHOLD}")
    print(f"Patience: {PATIENCE}")
    print(f"FPR penalty: {FPR_PENALTY}")

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    print(f"Model parameters: {parameters:,}")

    print("\n===== BASELINE EVALUATION =====")

    baseline = validate(
        model,
        val_loader,
        criterion,
    )

    print_metrics(baseline)

    best_score = baseline["score"]
    best_dice = baseline["dice"]
    best_epoch = 0

    waiting = 0

    baseline_checkpoint = create_checkpoint(
        epoch=0,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        val=baseline,
        source_weights=args.weights,
        source_epoch=source_epoch,
    )

    torch.save(
        baseline_checkpoint,
        output / "best.pt",
    )

    torch.save(
        baseline_checkpoint,
        checkpoint_dir / "epoch-000.pt",
    )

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
                "missed_rate",
                "score",
                "learning_rate",
            ],
        )

        writer.writeheader()

        writer.writerow({
            "epoch": 0,
            "train_loss": "",
            "val_loss": baseline["loss"],
            "dice": baseline["dice"],
            "iou": baseline["iou"],
            "false_positive_rate": (
                baseline["false_positive_rate"]
            ),
            "missed_rate": baseline["missed_rate"],
            "score": baseline["score"],
            "learning_rate": LEARNING_RATE,
        })

        file.flush()

        for epoch in range(1, args.epochs + 1):
            print(
                f"\n===== Epoch "
                f"{epoch}/{args.epochs} ====="
            )

            current_lr = optimizer.param_groups[0]["lr"]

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

            scheduler.step(val["loss"])

            next_lr = optimizer.param_groups[0]["lr"]

            print(f"Train Loss: {train_loss:.4f}")

            print_metrics(val)

            print(f"Learning Rate: {current_lr:.8f}")

            if next_lr < current_lr:
                print(
                    f"Learning rate reduced: "
                    f"{current_lr:.8f} -> {next_lr:.8f}"
                )

            writer.writerow({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val["loss"],
                "dice": val["dice"],
                "iou": val["iou"],
                "false_positive_rate": (
                    val["false_positive_rate"]
                ),
                "missed_rate": val["missed_rate"],
                "score": val["score"],
                "learning_rate": current_lr,
            })

            file.flush()

            checkpoint = create_checkpoint(
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                val=val,
                source_weights=args.weights,
                source_epoch=source_epoch,
            )

            torch.save(
                checkpoint,
                output / "last.pt",
            )

            torch.save(
                checkpoint,
                checkpoint_dir / f"epoch-{epoch:03d}.pt",
            )

            if val["score"] > best_score:
                best_score = val["score"]
                best_dice = val["dice"]
                best_epoch = epoch

                waiting = 0

                torch.save(
                    checkpoint,
                    output / "best.pt",
                )

                print(
                    f"Saved best model "
                    f"| Score: {best_score:.4f}"
                )

            else:
                waiting += 1

                print(
                    f"No improvement: "
                    f"{waiting}/{PATIENCE}"
                )

            if waiting >= PATIENCE:
                print("\nEarly stopping triggered")
                break

    print("\n===== TRAINING COMPLETE =====")
    print(f"Best Epoch: {best_epoch}")
    print(f"Best Selection Score: {best_score:.4f}")
    print(f"Dice of Selected Model: {best_dice:.4f}")
    print(f"Results saved: {output}")
    print(f"Best weights: {output / 'best.pt'}")


if __name__ == "__main__":
    main()