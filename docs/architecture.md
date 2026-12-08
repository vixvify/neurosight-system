# NeuroSight architecture

| Directory | Responsibility |
| --- | --- |
| `app/` | React and Vite workspace for image selection, preview, and mask overlays |
| `service/app/` | FastAPI upload validation, health check, and inference endpoint |
| `training/` | Dataset preparation, training, evaluation, and the shared inference pipeline |

In Compose, Nginx serves the compiled frontend and forwards `/api/` requests
to the Python service over the Compose network. In local development, Vite
proxies the same paths. FastAPI can also serve `app/dist/` when that directory
exists and the service is run directly from the checkout.

- `GET /api/health` reports the active model type and whether the checkpoint
  file exists. It does not load the model.
- `POST /api/detect` accepts the raw bytes of a single JPEG or PNG image up to
  10 MiB and 16 megapixels. The JSON response includes the decoded image
  dimensions, the pixel `threshold`, and the fraction of image pixels covered
  by the mask as `coverage`. The `mask_png` field contains a base64-encoded
  transparent PNG at the decoded image size, or `null` when the mask is empty.

The service keeps uploads in memory, loads the checkpoint on the first valid
request, and runs CPU inference with the checkpoint's input size and threshold.
It reuses normalization from `training/prepare_dataset.py` and inference from
`training/unet/predict.py`. Nginx and FastAPI run in separate containers. The weights,
datasets, and training outputs stay outside the container images.
