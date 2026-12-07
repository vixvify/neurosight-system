from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "datasets/processed/v3-normalized/data.yaml"
WEIGHTS = ROOT / "runs/experiment-04/weights/best.pt"


def main():
    model = YOLO(str(WEIGHTS))

    metrics = model.val(
        data=str(DATASET),
        split="test",
        imgsz=640,
        device="cpu",
        workers=0,
        plots=True,
        project=str(ROOT / "runs"),
        name="test-experiment-04",
    )

    print("\n===== Final Test Results =====")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")


if __name__ == "__main__":
    main()