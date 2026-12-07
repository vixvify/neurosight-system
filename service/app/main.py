from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from service.app.api.detection import router
from training.predict import CHECKPOINT

app = FastAPI(title="NeuroSight API", version="0.1.0")
app.include_router(router, prefix="/api")


@app.get("/api/health")
def health():
    return {"status": "ok", "model_available": CHECKPOINT.is_file()}


dist = Path(__file__).resolve().parents[2] / "app/dist"
if (dist / "index.html").is_file():
    app.mount("/", StaticFiles(directory=dist, html=True), name="web")
