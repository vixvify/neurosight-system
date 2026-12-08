# Run NeuroSight with Docker

Use Docker Desktop in Linux container mode, or Docker Engine with the
Compose plugin. Run the commands from the repository root.

1. Place the trained U-Net checkpoint at `runs/experiment-07-unet/best.pt`.
   The checkpoint is a local artifact and is mounted read-only. Use
   `docker compose config` to check which host directory Compose resolved.
2. Build and start both services.

   ```powershell
   docker compose up --build -d
   docker compose ps
   ```

3. Open [NeuroSight](http://127.0.0.1:8080). Check
   [API health](http://127.0.0.1:8080/api/health) for
   `"status":"ok"` and `"model_available":true`.
   [FastAPI docs](http://127.0.0.1:8000/docs) are available on the service port.

Both ports bind to loopback by default. To change the ports or checkpoint
directory, copy `.env.example` to `.env` and edit the values.

| Setting | Default | Purpose |
| --- | --- | --- |
| `NEUROSIGHT_BIND_HOST` | `127.0.0.1` | Host interface for the published ports |
| `NEUROSIGHT_APP_PORT` | `8080` | Web app port |
| `NEUROSIGHT_SERVICE_PORT` | `8000` | Direct FastAPI port |
| `NEUROSIGHT_MODEL_DIR` | `./runs/experiment-07-unet` | Existing host directory containing the U-Net `best.pt` checkpoint |

For startup and inference logs, run `docker compose logs -f service app`.
If Compose reports that the bind source does not exist, create or correct
the checkpoint directory. If health reports `"model_available":false`,
check that the directory contains a readable `best.pt`. Restart the service
with `docker compose restart service` after replacing the checkpoint so it
loads the new weights on the next request.

Stop and remove the containers with `docker compose down`.
