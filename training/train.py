from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    model = YOLO("yolo11n.pt")

    model.train(
        data=str(ROOT / "datasets/brain-tumor.ndjson"),
        epochs=5,
        imgsz=640,
        batch=8,
        device=0 if torch.cuda.is_available() else "cpu",
        workers=0,
        project=str(ROOT / "runs"),
        name="baseline",
        seed=42,
    )


if __name__ == "__main__":
    main()