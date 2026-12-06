from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "datasets/processed/v2/data.yaml"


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
        name="experiment-02",
        patience=10,
        seed=42,
    )


if __name__ == "__main__":
    main()