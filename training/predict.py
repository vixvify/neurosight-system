from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    model = YOLO(
        str(ROOT / "runs/experiment-02/weights/best.pt")
    )

    results = model.predict(
        source=str(ROOT / "datasets/samples"),
        conf=0.25,
        save=True,
        project=str(ROOT / "runs"),
        name="prediction",
        device="cpu",
    )

    for result in results:
        for box in result.boxes:
            print({
                "class": result.names[int(box.cls.item())],
                "confidence": box.conf.item(),
                "bbox": box.xyxy.tolist()[0],
            })


if __name__ == "__main__":
    main()