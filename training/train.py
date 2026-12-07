from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "datasets/processed/v3-normalized/data.yaml"


def main():
    model = YOLO("yolo11n.pt")

    model.train(
        data=str(DATASET),
        epochs=10,
        imgsz=640,
        batch=8,
        device=0 if torch.cuda.is_available() else "cpu",
        workers=0,
        project=str(ROOT / "runs"),
        name="experiment-03",
        seed=42,
        patience=10,
    )


if __name__ == "__main__":
    main()