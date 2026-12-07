from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "datasets/processed/v3-normalized/data.yaml"
WEIGHTS = ROOT / "runs/experiment-03/weights/best.pt"


def main():
    model = YOLO(str(WEIGHTS))

    model.train(
        data=str(DATASET),
        epochs=20,
        imgsz=640,
        batch=8,
        device=0 if torch.cuda.is_available() else "cpu",
        workers=0,
        project=str(ROOT / "runs"),
        name="experiment-04",
        seed=42,
        patience=7,
        optimizer="AdamW",
        lr0=0.0005,
    )


if __name__ == "__main__":
    main()