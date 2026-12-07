from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

DATASET = (
    ROOT / "datasets/processed/v4-segmentation/data.yaml"
)

WEIGHTS = (
    ROOT / "runs/experiment-05-segmentation/weights/best.pt"
)


def main():
    model = YOLO(str(WEIGHTS))

    metrics = model.val(
        data=str(DATASET),
        split="val",
        imgsz=640,
        device="cpu",
        workers=0,
        plots=True,
        project=str(ROOT / "runs"),
        name="evaluation-segmentation",
    )

    print("\n===== Bounding Box Metrics =====")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")

    print("\n===== Segmentation Mask Metrics =====")
    print(f"Precision: {metrics.seg.mp:.4f}")
    print(f"Recall: {metrics.seg.mr:.4f}")
    print(f"mAP50: {metrics.seg.map50:.4f}")
    print(f"mAP50-95: {metrics.seg.map:.4f}")


if __name__ == "__main__":
    main()