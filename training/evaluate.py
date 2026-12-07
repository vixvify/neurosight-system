from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "datasets/processed/v3-normalized/data.yaml"

EXPERIMENTS = [
    "experiment-03",
    "experiment-04",
]


def main():
    for experiment in EXPERIMENTS:
        weights = ROOT / "runs" / experiment / "weights/best.pt"
        model = YOLO(str(weights))

        metrics = model.val(
            data=str(DATASET),
            split="val",
            imgsz=640,
            device="cpu",
            workers=0,
            plots=True,
            project=str(ROOT / "runs"),
            name=f"evaluation-{experiment}",
        )

        print(f"\n===== {experiment} =====")
        print(f"Precision: {metrics.box.mp:.4f}")
        print(f"Recall: {metrics.box.mr:.4f}")
        print(f"mAP50: {metrics.box.map50:.4f}")
        print(f"mAP50-95: {metrics.box.map:.4f}")


if __name__ == "__main__":
    main()