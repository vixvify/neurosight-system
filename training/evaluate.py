from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    model = YOLO(
        str(ROOT / "runs/experiment-02/weights/best.pt")
    )

    metrics = model.val(
        data=str(ROOT / "datasets/processed/v2/data.yaml"),
        split="val",
        device="cpu",
        workers=0,
        plots=True,
        project=str(ROOT / "runs"),
        name="evaluation-v2",
    )

    print("Precision:", metrics.box.mp)
    print("Recall:", metrics.box.mr)
    print("mAP50:", metrics.box.map50)
    print("mAP50-95:", metrics.box.map)


if __name__ == "__main__":
    main()