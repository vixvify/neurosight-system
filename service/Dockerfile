FROM python:3.13-slim-bookworm
WORKDIR /srv/neurosight

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY service/requirements.txt ./service/
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && python -m pip install --no-cache-dir -r service/requirements.txt

COPY training/prepare_dataset.py ./training/
COPY training/unet/model.py training/unet/predict.py ./training/unet/
COPY service/app/ ./service/app/

USER 10001:10001
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "service.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
