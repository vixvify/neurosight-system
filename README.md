<div align="center">
  <img src="assets/neurosight-logo.svg" alt="NeuroSight logo" width="104" height="104" />
  <h1>NeuroSight</h1>
  <p><strong>Brain tumor segmentation in MRI images</strong></p>
  <p>Upload an MRI slice and view the U-Net segmentation mask over the image.</p>
  <p>
    <a href="#getting-started">Get started</a> ·
    <a href="#features">Features</a> ·
    <a href="#dataset">Dataset</a> ·
    <a href="docs/architecture.md">Architecture</a>
  </p>
</div>

## About

NeuroSight uses a PyTorch U-Net to highlight suspected tumor regions in individual MRI slices.

NeuroSight is an educational computer vision project focused on model training, object detection, and evaluation for medical imaging.

## Features

- Brain tumor segmentation using U-Net
- Transfer learning with pretrained model weights
- MRI image and bounding box dataset support
- Model training and validation with Ultralytics
- Model checkpoints and training metrics
- Mask overlay with a visibility toggle and image coverage
- CPU and compatible NVIDIA CUDA GPU support

## Tech Stack

| Technology | Purpose |
| --- | --- |
| Python | Core programming language |
| PyTorch | Deep learning framework |
| Ultralytics YOLO | Earlier object detection experiments |
| OpenCV | Image processing |
| NumPy | Numerical computation |
| Matplotlib | Data and training result visualization |

## Dataset

The U-Net is trained on LGG FLAIR MRI slices with segmentation masks. The preparation script uses patient-level train, validation, and test splits. [U-Net dataset preparation](training/unet/prepare_dataset.py)

The earlier YOLO baseline used the [Ultralytics Brain Tumor Dataset](https://docs.ultralytics.com/datasets/detect/brain-tumor/) in NDJSON format.

| Split | Images |
| --- | ---: |
| Training | 994 |
| Validation | 121 |
| Total | 1,115 |

The dataset contains MRI images and bounding box annotations for tumor localization. The NDJSON file provides image references, annotations, and dataset splits. Ultralytics can download and convert the referenced data during training.

The YOLO baseline dataset has train and validation splits. Independent evaluation is needed before making claims about generalization.

## Project Structure

```text
neurosight/
├── datasets/
│   └── brain-tumor.ndjson
├── app/                  # React MRI workspace
├── docs/                 # Architecture and Docker setup
├── service/              # FastAPI inference endpoint
├── compose.yaml          # Local web and inference containers
├── training/
│   └── train.py
├── runs/                 # Generated training results
├── samples/              # Sample MRI images for inference
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting Started

### Run with Docker

With the trained checkpoint at `runs/experiment-07-unet/best.pt`, start the
frontend and inference service with `docker compose up --build -d`. Open
[NeuroSight](http://127.0.0.1:8080).
[Docker setup and configuration](docs/docker.md) · [Architecture and API](docs/architecture.md)

### NeuroSight web app

The local web app uses React and Vite in `app/` and a FastAPI service in
`service/`. It accepts a single JPG or PNG MRI slice and displays the U-Net mask
at the original image dimensions. Uploads are processed in memory.

From the repository root, with the Python virtual environment active:

```powershell
python -m pip install -r service/requirements.txt
npm --prefix app ci
npm --prefix app run build
python -m uvicorn service.app.main:app --host 127.0.0.1 --port 8000
```

Open [NeuroSight](http://127.0.0.1:8000). The service uses
`runs/experiment-07-unet/best.pt`, the same checkpoint as
`training/unet/predict.py`. Place the trained weights there before analyzing images.
For frontend development, run `npm --prefix app run dev` in a second terminal
and open the URL printed by Vite. Its API requests are proxied to port 8000.

## Earlier YOLO experiments

### 1. Clone the repository

```bash
git clone https://github.com/vixvify/neurosight.git
cd neurosight
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

For Linux or macOS, activate the environment with `source .venv/bin/activate`.

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install ultralytics opencv-python numpy matplotlib
```

For NVIDIA GPU training, use the compatible CUDA-enabled PyTorch installation command from the [official PyTorch website](https://pytorch.org/get-started/locally/) instead of the CPU-only command.

### 4. Prepare the dataset

Download the NDJSON dataset from Ultralytics and place it at:

```text
datasets/brain-tumor.ndjson
```

Image URLs must remain accessible for the initial download. Dataset files and generated model weights should not be committed to Git.

### 5. Train the model

```bash
python training/train.py
```

The baseline configuration uses the pretrained `yolo11n.pt` model and fine-tunes it on the MRI dataset.

| Parameter | Baseline configuration |
| --- | --- |
| Model | YOLO11n |
| Epochs | 5 |
| Image size | 640 |
| Batch size | 8 |
| Device | CUDA if available, otherwise CPU |
| DataLoader workers | 0 |
| Random seed | 42 |

The baseline settings are intended for initial experimentation, not final model performance.

### 6. Run inference

Place an authorized sample MRI image at `samples/mri.jpg`, then run:

```bash
yolo predict model=runs/baseline/weights/best.pt source=samples/mri.jpg conf=0.25 device=cpu project=runs name=prediction
```

Replace `baseline` with the actual training run directory if Ultralytics created a different name, such as `baseline2`.

The prediction output contains bounding boxes and confidence scores for detected regions. A confidence score is not a calibrated probability of disease, and an empty detection does not establish the absence of a tumor.

### 7. Evaluate the model

```bash
yolo val model=runs/baseline/weights/best.pt data=datasets/brain-tumor.ndjson split=val device=cpu workers=0
```

Use the actual checkpoint path and, if needed, the local dataset YAML generated during conversion.

## Training Workflow

```mermaid
flowchart TD
    A[MRI Dataset] --> B[Data Preparation]
    B --> C[Pretrained YOLO11n]
    C --> D[Fine-tuning with PyTorch]
    D --> E[Model Validation]
    E --> F[Trained Model Weights]
    F --> G[MRI Inference]
    G --> H[Bounding Boxes and Confidence Scores]
```

## Evaluation Metrics

| Metric | Description |
| --- | --- |
| Precision | Proportion of predicted detections that match ground truth |
| Recall | Proportion of ground-truth objects successfully detected |
| IoU | Overlap between predicted and ground-truth bounding boxes |
| mAP@50 | Mean average precision at an IoU threshold of 0.50 |
| mAP@50:95 | Mean average precision across IoU thresholds from 0.50 to 0.95 |

Training results are generated under `runs/`, including model checkpoints, loss curves, and validation metrics. No final performance benchmark is reported yet.

## Roadmap

- [x] Prepare MRI dataset
- [x] Train initial YOLO11n baseline
- [ ] Evaluate and optimize model performance
- [ ] Establish an independent patient-level test set
- [ ] Improve dataset coverage, including tumor-free images
- [x] Build a FastAPI inference service
- [x] Build a React MRI analysis interface
- [ ] Add automated testing and Docker deployment
- [ ] Explore ONNX export and inference optimization

## Disclaimer

NeuroSight is intended for educational and research purposes only. It is not a clinically validated medical device and must not be used for medical diagnosis, treatment decisions, or screening. Do not upload identifiable patient data to the project.

## Acknowledgments

- [Ultralytics](https://github.com/ultralytics/ultralytics)
- [PyTorch](https://pytorch.org/)
- [Ultralytics Brain Tumor Dataset](https://docs.ultralytics.com/datasets/detect/brain-tumor/)

Review the applicable dataset and software licenses before redistribution or commercial use.
