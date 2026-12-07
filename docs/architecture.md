# NeuroSight architecture

| Directory | Responsibility |
| --- | --- |
| `app/` | React and Vite workspace for image selection, preview, and detection overlays |
| `service/app/` | FastAPI upload validation, health check, and inference endpoint |
| `training/` | Dataset preparation, training, evaluation, and the shared inference pipeline |

In Compose, Nginx serves the compiled frontend and forwards `/api/` requests
to the Python service over the Compose network. In local development, Vite
proxies the same paths. FastAPI can also serve `app/dist/` when that directory
exists and the service is run directly from the checkout.

- `GET /api/health` reports that the API is running and whether the checkpoint
  file exists. It does not load the model.
- `POST /api/detect` accepts the raw bytes of a single JPEG or PNG image up to
  10 MiB and 16 megapixels. The JSON response includes the decoded image
  dimensions and a list of detections with `class`, `confidence`, and
  `bbox` in pixel coordinates as `[x1, y1, x2, y2]`.

The service keeps uploads in memory, loads the checkpoint on the first valid
request, and runs CPU inference using grayscale normalization shared with
`training/predict.py`. Nginx and FastAPI run in separate containers. The weights,
datasets, and training outputs stay outside the container images.
