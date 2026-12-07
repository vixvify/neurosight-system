from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

DATASET = (
    ROOT / "datasets/processed/v4-segmentation/data.yaml"
)


def main():
    model = YOLO("yolo11n-seg.pt")

    model.train(
        data=str(DATASET),
        epochs=10,
        imgsz=640,
        batch=8,
        device=0 if torch.cuda.is_available() else "cpu",
        workers=0,
        project=str(ROOT / "runs"),
        name="experiment-05-segmentation",
        seed=42,
        patience=7,
    )


if __name__ == "__main__":
    main()