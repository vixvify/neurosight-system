import numpy as np
import torch
from ultralytics import YOLO


def test_pytorch_tensor():
    tensor = torch.tensor([1.0, 2.0, 3.0])

    assert tensor.sum().item() == 6.0


def test_model_initialization():
    model = YOLO("yolo11n.yaml")

    assert model.model is not None
    assert model.task == "detect"


def test_model_inference():
    model = YOLO("yolo11n.yaml")

    image = np.zeros(
        (320, 320, 3),
        dtype=np.uint8,
    )

    results = model.predict(
        source=image,
        imgsz=320,
        device="cpu",
        verbose=False,
        save=False,
    )

    assert len(results) == 1
    assert results[0].boxes is not None
    assert results[0].orig_shape == (320, 320)